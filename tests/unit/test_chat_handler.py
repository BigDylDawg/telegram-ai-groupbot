"""The chat handler's failure behaviour: what the user sees when things break."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Message, Update, User
from telegram.error import BadRequest

from gptbot.db import history
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.client import Completion
from gptbot.llm.errors import LLMQuotaExhausted, LLMUnavailable


def make_context(chain: Any, database: Database) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        # Buffered path: these exercise memory, not streaming.
        chat_handler.STREAM_KEY: False,
    }
    return context


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Capture reply_text calls.

    Patched on the class rather than the instance: TelegramObject blocks
    attribute assignment, and an AsyncMock is not a descriptor, so it does not
    bind self and the sent text lands in args[0].
    """
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


def make_update(text: str = "hello") -> Update:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=text,
    )
    return Update(update_id=1, message=message)


def completion(text: str) -> Completion:
    return Completion(
        text=text,
        model="p/primary",
        provider="Test",
        prompt_tokens=1,
        completion_tokens=1,
        reasoning_tokens=0,
        cached_tokens=0,
    )


async def test_a_buffered_reply_with_zeroed_usage_is_estimated(
    reply: AsyncMock, database: Database
) -> None:
    """Same rule as the streamed path: zero prompt tokens is no report, not a free reply."""
    from sqlalchemy import select

    from gptbot.db.models import UsageRecord

    zeroed = Completion(
        text="the answer",
        model="p/paid",
        provider="Test",
        prompt_tokens=0,
        completion_tokens=0,
        reasoning_tokens=0,
        cached_tokens=0,
        cost=0.0,
    )
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(return_value=zeroed)

    await chat_handler.respond(make_update(), make_context(chain, database))

    async with database.session() as db:
        record = (await db.execute(select(UsageRecord))).scalar_one()

    assert record.prompt_tokens > 0
    assert record.cost is None


async def test_reply_is_sent_on_success(reply: AsyncMock, database: Database) -> None:
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(return_value=completion("the answer"))

    await chat_handler.respond(make_update(), make_context(chain, database))

    reply.assert_awaited_once()
    assert reply.await_args.args[0].startswith("the answer")


class TestTheRoleLookupOverlaps:
    """The sender's role (a getChatMember call) is looked up beside _prepare."""

    async def test_it_runs_while_the_turn_is_prepared(
        self, reply: AsyncMock, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        real_prepare = chat_handler._prepare

        async def label(message: Message, bot_data: dict[str, Any]) -> str:
            events.append("label started")
            await asyncio.sleep(0)
            events.append("label done")
            return "T (id 7)"

        async def prepare(*args: Any, **kwargs: Any) -> Any:
            events.append("prepare started")
            for _ in range(3):
                await asyncio.sleep(0)
            turn = await real_prepare(*args, **kwargs)
            events.append("prepare done")
            return turn

        monkeypatch.setattr(chat_handler, "speaker_label", label)
        monkeypatch.setattr(chat_handler, "_prepare", prepare)
        chain = MagicMock()
        chain.for_chat.return_value = chain
        chain.without_walled.return_value = chain
        chain.with_background.return_value = chain
        chain.complete = AsyncMock(return_value=completion("the answer"))

        await chat_handler.respond(make_update(), make_context(chain, database))

        assert events.index("label done") < events.index("prepare done")
        reply.assert_awaited_once()

    async def test_a_turn_that_stops_early_cancels_it(
        self, reply: AsyncMock, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cancelled = asyncio.Event()

        async def label(message: Message, bot_data: dict[str, Any]) -> str:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return "never"

        async def prepare(*args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(0)

        monkeypatch.setattr(chat_handler, "speaker_label", label)
        monkeypatch.setattr(chat_handler, "_prepare", prepare)

        await chat_handler.respond(make_update(), make_context(MagicMock(), database))

        assert cancelled.is_set()


async def test_a_buffered_reply_that_ran_out_of_room_says_so(
    reply: AsyncMock, database: Database
) -> None:
    """Shown under the reply, never stored: the model would learn to write it."""
    cut = dataclasses.replace(completion("Half an ans"), finish_reason="length")
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(return_value=cut)

    await chat_handler.respond(make_update(), make_context(chain, database))

    assert chat_handler.RAN_OUT.strip() in reply.await_args.args[0]
    async with database.session() as db:
        rows = await history.recent(db, 7)
    assert rows[1].content == "Half an ans"


async def test_the_reply_is_tagged_with_what_answered(reply: AsyncMock, database: Database) -> None:
    """Which model answered is the one thing the chain picks and nobody sees."""
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(return_value=completion("the answer"))

    await chat_handler.respond(make_update(), make_context(chain, database))

    assert reply.await_args.args[0].endswith("via <code>p/primary</code>")


async def test_the_tag_is_not_stored_as_the_model_speaking(
    reply: AsyncMock, database: Database
) -> None:
    """It is the bot's footnote. Storing it would feed it back as context."""
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(return_value=completion("the answer"))

    await chat_handler.respond(make_update(), make_context(chain, database))

    async with database.session() as db:
        rows = await history.recent(db, 7)

    assert rows[1].content == "the answer"


async def test_model_output_is_escaped_before_sending(reply: AsyncMock, database: Database) -> None:
    """Unescaped angle brackets make Telegram reject the message with a 400."""
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(return_value=completion("use <b> & <i> tags"))

    await chat_handler.respond(make_update(), make_context(chain, database))

    sent = reply.await_args.args[0]
    assert "&lt;b&gt;" in sent
    assert "&amp;" in sent


async def test_long_reply_is_split_across_messages(reply: AsyncMock, database: Database) -> None:
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(return_value=completion("word " * 3000))

    await chat_handler.respond(make_update(), make_context(chain, database))

    assert reply.await_count > 1


async def test_html_rejected_by_telegram_falls_back_to_plain_text(
    monkeypatch: pytest.MonkeyPatch, database: Database
) -> None:
    """Safety net (C), non-streaming path.

    Telegram refusing the HTML ("can't parse entities") must not lose the
    reply: it goes out again as plain text, carrying the model's own
    markdown rather than the escaped HTML, and the rejection is logged.
    """
    import gptbot.core.reply as reply_module

    mock = AsyncMock(side_effect=[BadRequest("Can't parse entities: bad tag"), MagicMock()])
    monkeypatch.setattr(Message, "reply_text", mock)
    recorder = MagicMock()
    monkeypatch.setattr(reply_module, "log", recorder)

    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(return_value=completion("the *answer*"))

    await chat_handler.respond(make_update(), make_context(chain, database))

    assert mock.await_count == 2
    _first_args, first_kwargs = mock.await_args_list[0]
    assert first_kwargs["parse_mode"] is not None
    second_args, second_kwargs = mock.await_args_list[1]
    assert second_kwargs["parse_mode"] is None
    # The source markdown goes out, never the escaped, rejected HTML.
    assert "*answer*" in second_args[0]
    assert "<" not in second_args[0]
    recorder.warning.assert_called_once()
    assert recorder.warning.call_args[0][0] == "html_rejected"


async def test_exhausted_chain_gets_a_plain_apology(reply: AsyncMock, database: Database) -> None:
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(side_effect=LLMUnavailable("all failed"))

    await chat_handler.respond(make_update(), make_context(chain, database))

    sent = reply.await_args.args[0]
    assert sent == chat_handler.UNAVAILABLE
    assert "busy" in sent


@pytest.mark.parametrize(
    "error", [LLMUnavailable("every model failed on p/primary"), RuntimeError("boom at line 12")]
)
async def test_failures_never_leak_internals_to_the_chat(
    error: Exception, reply: AsyncMock, database: Database
) -> None:
    """Hard rule 2: no traceback, no provider URL, and no model ID in a chat."""
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(side_effect=error)

    await chat_handler.respond(make_update(), make_context(chain, database))

    sent = reply.await_args.args[0]
    for leak in ("p/primary", "Traceback", "openrouter.ai", "line 12"):
        assert leak not in sent


async def test_unexpected_error_gets_the_generic_apology(
    reply: AsyncMock, database: Database
) -> None:
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(side_effect=RuntimeError("boom"))

    await chat_handler.respond(make_update(), make_context(chain, database))

    assert reply.await_args.args[0] == chat_handler.FAILED


async def test_typing_action_is_sent_before_the_call(reply: AsyncMock, database: Database) -> None:
    chain = MagicMock()
    chain.for_chat.return_value = chain
    chain.without_walled.return_value = chain
    chain.with_background.return_value = chain
    chain.complete = AsyncMock(return_value=completion("hi"))
    context = make_context(chain, database)

    await chat_handler.respond(make_update(), context)

    context.bot.send_chat_action.assert_awaited_once()


class TestQuotaExhausted:
    """A wall gets a different sentence from a busy pool, and no stored turn."""

    async def test_the_user_is_told_when_to_come_back(
        self, reply: AsyncMock, database: Database
    ) -> None:
        chain = MagicMock()
        chain.for_chat.return_value = chain
        chain.without_walled.return_value = chain
        chain.with_background.return_value = chain
        chain.complete = AsyncMock(side_effect=LLMQuotaExhausted("capped", resets_in=4 * 3600))

        await chat_handler.respond(make_update(), make_context(chain, database))

        sent = reply.await_args.args[0]
        assert "4 hours" in sent
        # "try again shortly" would send them straight back into the wall.
        assert "shortly" not in sent

    async def test_an_unknown_reset_still_reads_sensibly(
        self, reply: AsyncMock, database: Database
    ) -> None:
        chain = MagicMock()
        chain.for_chat.return_value = chain
        chain.without_walled.return_value = chain
        chain.with_background.return_value = chain
        chain.complete = AsyncMock(side_effect=LLMQuotaExhausted("capped"))

        await chat_handler.respond(make_update(), make_context(chain, database))

        assert reply.await_args.args[0] == chat_handler.QUOTA_EXHAUSTED_UNKNOWN

    async def test_nothing_is_persisted(self, reply: AsyncMock, database: Database) -> None:
        """Never persist a turn the user did not see."""
        from gptbot.db import history

        chain = MagicMock()
        chain.for_chat.return_value = chain
        chain.without_walled.return_value = chain
        chain.with_background.return_value = chain
        chain.complete = AsyncMock(side_effect=LLMQuotaExhausted("capped", resets_in=3600))

        await chat_handler.respond(make_update(), make_context(chain, database))

        async with database.session() as db:
            assert await history.recent(db, chat_id=7) == []


def test_only_a_chime_is_capped_and_only_when_set() -> None:
    capped = {chat_handler.CHIME_HISTORY_KEY: 4000}

    assert chat_handler._chime_cap(capped, unprompted=True) == 4000
    assert chat_handler._chime_cap(capped, unprompted=False) is None
    assert chat_handler._chime_cap({chat_handler.CHIME_HISTORY_KEY: None}, unprompted=True) is None
    assert chat_handler._chime_cap({}, unprompted=True) is None
