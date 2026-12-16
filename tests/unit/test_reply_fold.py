"""Phase 27: a long group answer folds its tail behind a tap, through the handler.

The fold itself is tested in test_markdown.py and the final edit in
test_stream_renderer.py. These check the wiring: which chats fold, on which
paths, that the setting off changes nothing, and that history never sees it.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Message, MessageEntity, Update, User
from telegram.constants import ParseMode
from telegram.error import BadRequest

from gptbot import bot
from gptbot.config import Settings
from gptbot.core.formatting import model_tag, split_for_render
from gptbot.core.markdown import FOLD_OPEN, to_html
from gptbot.db import chatter as chatter_db
from gptbot.db import history, preferences
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.client import Completion
from gptbot.llm.errors import LLMRateLimited
from gptbot.llm.stream import ContentDelta, StreamFinished
from tests.unit.test_model_names import RecordingLog

GROUP = -100
OPENING = "Short answer: book the Friday train."
PARAGRAPH = "The Friday train is cheaper and the walk from the station is short. " * 8
LONG = f"{OPENING}\n\n{PARAGRAPH}\n\n{PARAGRAPH}".strip()


def completion(text: str = LONG) -> Completion:
    return Completion(
        text=text,
        model="p/primary",
        provider="Test",
        prompt_tokens=100,
        completion_tokens=10,
        reasoning_tokens=0,
        cached_tokens=0,
    )


class Chain:
    """Answers with `text`, buffered or streamed in a few fragments."""

    def __init__(self, text: str = LONG) -> None:
        self.text = text
        self.chain = ["p/primary"]
        self.primary = "p/primary"

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    def restricted_to(self, models: Any) -> Any:
        return self

    async def complete(self, messages: Any) -> Completion:
        return completion(self.text)

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        step = max(1, len(self.text) // 4)
        for start in range(0, len(self.text), step):
            yield ContentDelta(self.text[start : start + step])
        yield StreamFinished(model="p/primary", provider="Test", finish_reason="stop", usage={})


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    """Every reply_text as (text, parse_mode), returning a Message to edit."""
    captured: list[tuple[str, str | None]] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        captured.append((text, kwargs.get("parse_mode")))
        return Message(
            message_id=1000 + len(captured),
            date=dt.datetime.now(tz=dt.UTC),
            chat=self.chat,
            text=text,
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return captured


def make_context(
    database: Database, chain: Chain, *, fold: bool = True, stream: bool = False
) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.bot.edit_message_text = AsyncMock()
    context.bot.get_chat_member = AsyncMock(side_effect=RuntimeError("no lookup in tests"))
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: stream,
        chat_handler.FOLD_KEY: fold,
    }
    return context


def make_update(context: MagicMock, *, group: bool = True) -> Update:
    text = "@gptbot which train?" if group else "which train?"
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=GROUP, type=Chat.SUPERGROUP) if group else Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=text,
        entities=(MessageEntity(type=MessageEntity.MENTION, offset=0, length=7),) if group else (),
    )
    message.set_bot(context.bot)
    return Update(update_id=1, message=message)


class TestBuffered:
    async def test_a_long_group_answer_folds_into_one_message(
        self, database: Database, sent: list[tuple[str, str | None]]
    ) -> None:
        context = make_context(database, Chain())

        await chat_handler.respond(make_update(context), context)

        assert len(sent) == 1
        text, parse_mode = sent[0]
        assert parse_mode == ParseMode.HTML
        assert text.startswith(f"{OPENING}\n{FOLD_OPEN}")
        assert text.endswith("</blockquote>\nvia <code>p/primary</code>")

    async def test_off_by_default_changes_nothing(
        self, database: Database, sent: list[tuple[str, str | None]]
    ) -> None:
        """No setting is off: exactly the messages the split always sent."""
        context = make_context(database, Chain())
        del context.application.bot_data[chat_handler.FOLD_KEY]

        await chat_handler.respond(make_update(context), context)

        shown = LONG + model_tag("p/primary")
        assert [text for text, _ in sent] == [
            rendered for _, rendered in split_for_render(shown, to_html)
        ]

    async def test_a_direct_chat_never_folds(
        self, database: Database, sent: list[tuple[str, str | None]]
    ) -> None:
        context = make_context(database, Chain())

        await chat_handler.respond(make_update(context, group=False), context)

        assert sent
        assert not any(FOLD_OPEN in text for text, _ in sent)

    async def test_a_short_group_answer_is_not_folded(
        self, database: Database, sent: list[tuple[str, str | None]]
    ) -> None:
        context = make_context(database, Chain("Friday."))

        await chat_handler.respond(make_update(context), context)

        assert [text for text, _ in sent] == ["Friday.\n\nvia <code>p/primary</code>"]

    async def test_a_refused_fold_goes_out_whole_as_plain_text(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Never the opening alone: the plain fallback is the whole answer and its tag."""
        captured: list[tuple[str, str | None]] = []

        async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
            if kwargs.get("parse_mode") == ParseMode.HTML:
                raise BadRequest("Can't parse entities: unsupported start tag")
            captured.append((text, kwargs.get("parse_mode")))
            return Message(message_id=5, date=dt.datetime.now(tz=dt.UTC), chat=self.chat)

        monkeypatch.setattr(Message, "reply_text", reply_text)
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        context = make_context(database, Chain())

        await chat_handler.respond(make_update(context), context)

        assert captured == [(LONG + model_tag("p/primary"), None)]
        assert "reply_folded" not in [event for event, _ in recorder.calls]

    async def test_history_keeps_the_answer_without_the_fold(
        self, database: Database, sent: list[tuple[str, str | None]]
    ) -> None:
        context = make_context(database, Chain())

        await chat_handler.respond(make_update(context), context)

        async with database.session() as db:
            rows = await history.recent(db, GROUP)
        assert rows[-1].content == LONG


class CutOffChain(Chain):
    """The whole answer arrives, then the stream dies before its final frame."""

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        yield ContentDelta(self.text)
        raise LLMRateLimited("died before the stream terminated")


class TestStreamed:
    async def test_a_cut_off_stream_is_not_folded(
        self, database: Database, sent: list[tuple[str, str | None]]
    ) -> None:
        """Its note says it stopped early, and must not be hidden in the folded part."""
        context = make_context(database, CutOffChain(), stream=True)

        await chat_handler.respond(make_update(context), context)

        edits = [call.args[0] for call in context.bot.edit_message_text.await_args_list]
        assert edits, "the cut-off note is an edit"
        assert not any(FOLD_OPEN in text for text in edits + [text for text, _ in sent])
        assert edits[-1].endswith(to_html(chat_handler.TRUNCATED))

    async def test_a_long_streamed_group_answer_folds_on_the_final_edit(
        self, database: Database, sent: list[tuple[str, str | None]]
    ) -> None:
        context = make_context(database, Chain(), stream=True)

        await chat_handler.respond(make_update(context), context)

        assert len(sent) == 1, "a fold is one message"
        final = context.bot.edit_message_text.await_args_list[-1]
        assert final.args[0].startswith(f"{OPENING}\n{FOLD_OPEN}")
        assert final.args[0].endswith("</blockquote>\nvia <code>p/primary</code>")
        assert final.kwargs["parse_mode"] == ParseMode.HTML

    async def test_a_delivered_fold_is_logged(
        self,
        database: Database,
        sent: list[tuple[str, str | None]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        context = make_context(database, Chain(), stream=True)

        await chat_handler.respond(make_update(context), context)

        assert [fields for event, fields in recorder.calls if event == "reply_folded"] == [
            {"chat_id": GROUP, "streamed": True}
        ]

    async def test_a_refused_streamed_fold_is_not_logged_as_one(
        self,
        database: Database,
        sent: list[tuple[str, str | None]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Telegram refused its HTML, so the whole text went out plain: no fold."""
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        context = make_context(database, Chain(), stream=True)

        async def edit(*args: Any, **kwargs: Any) -> None:
            text = kwargs.get("text", args[0] if args else "")
            if kwargs.get("parse_mode") == ParseMode.HTML and FOLD_OPEN in text:
                raise BadRequest("Can't parse entities: unsupported start tag")

        context.bot.edit_message_text = AsyncMock(side_effect=edit)

        await chat_handler.respond(make_update(context), context)

        final = context.bot.edit_message_text.await_args_list[-1]
        assert final.kwargs.get("parse_mode") is None
        assert "reply_folded" not in [event for event, _ in recorder.calls]

    async def test_a_streamed_answer_with_the_setting_off_is_not_folded(
        self, database: Database, sent: list[tuple[str, str | None]]
    ) -> None:
        context = make_context(database, Chain(), stream=True, fold=False)

        await chat_handler.respond(make_update(context), context)

        edits = [call.args[0] for call in context.bot.edit_message_text.await_args_list]
        assert edits[-1] == to_html(LONG + model_tag("p/primary"))

    async def test_a_streamed_direct_answer_is_not_folded(
        self, database: Database, sent: list[tuple[str, str | None]]
    ) -> None:
        context = make_context(database, Chain(), stream=True)

        await chat_handler.respond(make_update(context, group=False), context)

        edits = [call.args[0] for call in context.bot.edit_message_text.await_args_list]
        assert not any(FOLD_OPEN in text for text in edits + [text for text, _ in sent])


class TestChime:
    async def seed(self, database: Database) -> Any:
        async with database.session() as db:
            await preferences.set_watch(db, GROUP, True)
            await chatter_db.add(
                db,
                chat_id=GROUP,
                user_id=9,
                speaker="Alex (id 9)",
                text="which train tonight?",
                telegram_message_id=41,
                created_at=dt.datetime.now(tz=dt.UTC),
            )
        async with database.session() as db:
            return (await chatter_db.recent(db, GROUP, limit=10))[0]

    def a_bot(self) -> MagicMock:
        chime_bot = MagicMock()
        chime_bot.username = "gptbot"
        chime_bot.first_name = "GPT"
        chime_bot.send_message = AsyncMock()
        chime_bot.send_chat_action = AsyncMock()
        return chime_bot

    def bot_data(self, database: Database, *, fold: bool) -> dict[str, Any]:
        return {
            chat_handler.DB_KEY: database,
            chat_handler.CHAIN_KEY: Chain(),
            chat_handler.BUDGET_KEY: 8000,
            chat_handler.BUDGET_USD_KEY: 60.0,
            chat_handler.ALLOWED_CHATS_KEY: frozenset({GROUP}),
            chat_handler.CHATTER_PURGE_KEY: True,
            chat_handler.FOLD_KEY: fold,
        }

    async def test_a_long_chime_folds_too(self, database: Database) -> None:
        target = await self.seed(database)
        chime_bot = self.a_bot()

        assert await chat_handler.chime_in(chime_bot, self.bot_data(database, fold=True), target)

        assert chime_bot.send_message.await_count == 1
        text = chime_bot.send_message.await_args.kwargs["text"]
        assert text.startswith(f"{OPENING}\n{FOLD_OPEN}")

    async def test_a_chime_with_the_setting_off_is_not_folded(self, database: Database) -> None:
        target = await self.seed(database)
        chime_bot = self.a_bot()

        assert await chat_handler.chime_in(chime_bot, self.bot_data(database, fold=False), target)

        texts = [call.kwargs["text"] for call in chime_bot.send_message.await_args_list]
        assert texts == [to_html(LONG + model_tag("p/primary"))]


class TestSetting:
    def test_it_is_off_unless_set(self) -> None:
        settings = Settings(
            telegram_bot_token="t",  # type: ignore[arg-type]
            openrouter_api_key="k",  # type: ignore[arg-type]
            _env_file=None,  # type: ignore[call-arg]
        )
        assert settings.reply_fold is False

    def test_it_reaches_the_handler_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch, settings: Settings
    ) -> None:
        assert bot.build(settings).bot_data[chat_handler.FOLD_KEY] is False
        monkeypatch.setenv("REPLY_FOLD", "true")
        rebuilt = Settings(
            telegram_bot_token="t",  # type: ignore[arg-type]
            openrouter_api_key="k",  # type: ignore[arg-type]
            allowed_user_ids={111},
            _env_file=None,  # type: ignore[call-arg]
        )
        assert rebuilt.reply_fold is True
        assert bot.build(rebuilt).bot_data[chat_handler.FOLD_KEY] is True
