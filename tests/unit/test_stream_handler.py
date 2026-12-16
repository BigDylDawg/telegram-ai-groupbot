"""Streaming through the handler: the wiring, not just the pieces."""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Message, Update, User

from gptbot.db import history
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.errors import LLMCutOff, LLMRateLimited, LLMUnavailable
from gptbot.llm.stream import ContentDelta, StreamFinished


class StreamingChain:
    """Yields fragments, then optionally fails.

    `fail_after` counts fragments delivered before the failure, so
    fail_after=len(fragments) means the whole answer arrived and then the
    stream died. That is a real case: the model finishes and the connection
    drops before the terminating frame.
    """

    def __init__(self, *fragments: str, fail_after: int | None = None) -> None:
        self.fragments = fragments
        self.fail_after = fail_after

    # The handler reads the configured chain to validate a stored pin, so a
    # double has to answer that too. led_by is not exercised here: these tests
    # never pin, and a double that silently reordered nothing would hide a bug
    # rather than expose one.
    @property
    def chain(self) -> list[str]:
        return ["p/primary"]

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        for index, fragment in enumerate(self.fragments):
            if self.fail_after is not None and index == self.fail_after:
                raise LLMRateLimited("died mid-stream")
            yield ContentDelta(fragment)

        if self.fail_after is not None:
            raise LLMRateLimited("died before the stream terminated")

        yield StreamFinished(model="p/primary", provider="Test", finish_reason="stop", usage={})


class FailingChain:
    @property
    def chain(self) -> list[str]:
        """The handler reads this to validate a stored pin."""
        return ["p/primary"]

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        raise LLMUnavailable("all down")
        yield  # pragma: no cover


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Capture reply_text, returning a Message so the renderer can edit it."""
    captured: list[str] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        captured.append(text)
        return Message(
            message_id=1000 + len(captured),
            date=dt.datetime.now(tz=dt.UTC),
            chat=self.chat,
            text=text,
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return captured


def make_context(chain: Any, database: Database) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.bot.edit_message_text = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: True,
    }
    return context


def make_update(bot: Any, text: str = "hello") -> Update:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=text,
    )
    message.set_bot(bot)
    return Update(update_id=1, message=message)


async def test_streamed_reply_reaches_the_chat(database: Database, sent: list[str]) -> None:
    chain = StreamingChain("Hello", " there", " friend")
    context = make_context(chain, database)

    await chat_handler.respond(make_update(context.bot), context)

    assert sent, "nothing was sent"
    assert "Hello" in sent[0]


class RecordingLog:
    """Stands in for the module's logger and keeps every call, at any level."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def __getattr__(self, level: str) -> Any:
        def record(event: str, **fields: Any) -> None:
            self.calls.append((level, event, fields))

        return record

    def fields(self, event: str) -> dict[str, Any]:
        return next(fields for _, name, fields in self.calls if name == event)


async def test_the_replied_line_names_the_provider(
    database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt cache lives with one provider, and this line is the only record of which.

    Measured 2026-09-22: half the turns sent within a minute of the previous
    one reused nothing, and without this there is no telling a request routed
    elsewhere from a cache that expired.
    """
    recorder = RecordingLog()
    monkeypatch.setattr(chat_handler, "log", recorder)
    context = make_context(StreamingChain("Hello"), database)

    await chat_handler.respond(make_update(context.bot), context)

    assert recorder.fields("replied")["provider"] == "Test"


async def test_full_answer_is_stored_in_history(database: Database, sent: list[str]) -> None:
    """History must hold the whole answer, not just the first fragment shown."""
    chain = StreamingChain("Hello", " there", " friend")
    context = make_context(chain, database)

    await chat_handler.respond(make_update(context.bot), context)

    async with database.session() as db:
        rows = await history.recent(db, 7)

    assert [r.role for r in rows] == ["user", "assistant"]
    assert rows[1].content == "Hello there friend"


async def test_a_streamed_reply_is_tagged_with_what_answered(
    database: Database, sent: list[str]
) -> None:
    """The tag can only go out once the stream names the model, so it is last."""
    chain = StreamingChain("Hello", " there", " friend")
    context = make_context(chain, database)

    await chat_handler.respond(make_update(context.bot), context)

    edits = [call.args[0] for call in context.bot.edit_message_text.await_args_list]
    assert (sent + edits)[-1].endswith("via <code>p/primary</code>")


async def test_a_truncated_stream_is_not_tagged(database: Database, sent: list[str]) -> None:
    """No terminating frame means no serving model, and a guess is worse than none."""
    chain = StreamingChain("Hello", " there", fail_after=2)
    context = make_context(chain, database)

    await chat_handler.respond(make_update(context.bot), context)

    everything = sent + [call.args[0] for call in context.bot.edit_message_text.await_args_list]
    assert not any("via <code>" in text for text in everything)


async def test_failure_before_any_output_gets_the_apology(
    database: Database, sent: list[str]
) -> None:
    context = make_context(FailingChain(), database)

    await chat_handler.respond(make_update(context.bot), context)

    assert sent == [chat_handler.UNAVAILABLE]


async def test_failure_before_output_stores_nothing(database: Database, sent: list[str]) -> None:
    context = make_context(FailingChain(), database)

    await chat_handler.respond(make_update(context.bot), context)

    async with database.session() as db:
        assert await history.recent(db, 7) == []


async def test_failure_after_output_keeps_the_partial_answer(
    database: Database, sent: list[str]
) -> None:
    """Discarding what the user already read would be worse than saying it stopped."""
    chain = StreamingChain("The answer begins", " and continues", fail_after=2)
    context = make_context(chain, database)

    await chat_handler.respond(make_update(context.bot), context)

    async with database.session() as db:
        rows = await history.recent(db, 7)

    assert "The answer begins and continues" in rows[1].content
    assert "cut short" in rows[1].content


async def test_partial_answer_is_not_replaced_by_an_apology(
    database: Database, sent: list[str]
) -> None:
    chain = StreamingChain("useful text", fail_after=1)
    context = make_context(chain, database)

    await chat_handler.respond(make_update(context.bot), context)

    assert chat_handler.UNAVAILABLE not in sent
    assert "useful text" in sent[0]


class UsageReportingChain:
    """A stream that terminates with a real usage frame."""

    @property
    def chain(self) -> list[str]:
        """The handler reads this to validate a stored pin."""
        return ["p/primary"]

    def __init__(self, usage: dict[str, Any]) -> None:
        self.usage = usage

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        yield ContentDelta("short answer")
        yield StreamFinished(
            model="p/primary", provider="Test", finish_reason="stop", usage=self.usage
        )


class TestReasoningTokensAreRecorded:
    """The billed cost of a reply is not what the reply looks like.

    Reasoning bills at the completion rate and is invisible in the rendered
    text, so a handler that estimates from `answer` cannot see it. Measured on
    gemini-3.7-flash at high effort, that gap was 8x.
    """

    async def test_measured_usage_beats_the_estimate(
        self, database: Database, sent: list[str]
    ) -> None:
        from gptbot.db import usage as usage_db

        chain = UsageReportingChain(
            {
                "prompt_tokens": 16007,
                "completion_tokens": 1083,
                "completion_tokens_details": {"reasoning_tokens": 920},
                "prompt_tokens_details": {"cached_tokens": 11824},
            }
        )
        context = make_context(chain, database)
        await chat_handler.respond(make_update(context.bot), context)

        async with database.session() as db:
            summary = await usage_db.summarise(db, 7)

        # Not estimate_tokens("short answer"), which is about 5.
        assert summary.completion_tokens == 1083
        assert summary.prompt_tokens == 16007
        # Stored, not just logged: the log is wiped by every deploy.
        assert summary.cached_tokens == 11824
        assert summary.cache_rate == pytest.approx(11824 / 16007)

    async def test_the_provider_and_cache_writes_are_stored(
        self, database: Database, sent: list[str]
    ) -> None:
        """A cache lives with one provider; the log saying which resets on every deploy."""
        from sqlalchemy import select

        from gptbot.db.models import UsageRecord

        chain = UsageReportingChain(
            {
                "prompt_tokens": 9000,
                "completion_tokens": 80,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 6000},
            }
        )
        context = make_context(chain, database)
        await chat_handler.respond(make_update(context.bot), context)

        async with database.session() as db:
            record = (await db.execute(select(UsageRecord))).scalar_one()
        assert record.provider == "Test"
        assert record.cache_write_tokens == 6000
        assert record.cached_tokens == 0

    async def test_a_stream_without_usage_still_falls_back_to_estimating(
        self, database: Database, sent: list[str]
    ) -> None:
        """No usage frame is not an error. The counts are just approximate."""
        from gptbot.db import usage as usage_db

        chain = UsageReportingChain({})
        context = make_context(chain, database)
        await chat_handler.respond(make_update(context.bot), context)

        async with database.session() as db:
            summary = await usage_db.summarise(db, 7)

        assert summary.completion_tokens > 0
        assert summary.completion_tokens < 100
        # An estimate has no cache figure, and a zero would read as a miss.
        assert summary.cache_rate is None

    async def test_the_warning_says_why_the_stream_ended(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A provider cut-off and a stream with no final frame look alike otherwise."""
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        context = make_context(UsageReportingChain({}), database)

        await chat_handler.respond(make_update(context.bot), context)

        fields = recorder.fields("usage_unreported")
        assert fields["finish_reason"] == "stop"
        assert fields["provider"] == "Test"

    async def test_a_zeroed_usage_frame_is_estimated_not_recorded_as_free(
        self, database: Database, sent: list[str]
    ) -> None:
        """A frame of zeros on a real reply is a missing report, not a free reply.

        Seen live on a paid model. Stored as measured, it read as a $0 reply
        and the monthly budget never saw it.
        """
        from sqlalchemy import select

        from gptbot.db.models import UsageRecord

        chain = UsageReportingChain({"prompt_tokens": 0, "completion_tokens": 0, "cost": 0})
        context = make_context(chain, database)
        await chat_handler.respond(make_update(context.bot), context)

        async with database.session() as db:
            record = (await db.execute(select(UsageRecord))).scalar_one()

        assert record.prompt_tokens > 0
        assert record.cost is None


async def test_the_replied_line_says_why_the_answer_stopped(
    database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Until 2026-11-23 a reply a provider ended in error read like any other."""
    recorder = RecordingLog()
    monkeypatch.setattr(chat_handler, "log", recorder)
    context = make_context(StreamingChain("Hello"), database)

    await chat_handler.respond(make_update(context.bot), context)

    assert recorder.fields("replied")["finish_reason"] == "stop"


class CutOffChain(StreamingChain):
    """A line, then the provider ends the generation in error."""

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        yield ContentDelta("Lemme check that")
        raise LLMCutOff("stream ended in a provider error", chars=16)


async def test_a_provider_cut_off_is_marked_and_stored_as_cut_short(
    database: Database, sent: list[str]
) -> None:
    """Until 2026-11-23 such a fragment was stored and shown as a whole answer."""
    context = make_context(CutOffChain(), database)

    await chat_handler.respond(make_update(context.bot), context)

    async with database.session() as db:
        rows = await history.recent(db, 7)
    assert rows[1].content == "Lemme check that" + chat_handler.TRUNCATED


class RanOutChain(StreamingChain):
    """An answer that stops on its output budget."""

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        yield ContentDelta("Half an ans")
        yield StreamFinished(model="p/primary", provider="Test", finish_reason="length", usage={})


async def test_a_reply_that_ran_out_of_room_says_so_and_stores_none_of_it(
    database: Database, sent: list[str]
) -> None:
    """Until 2026-12-02 a reply cut by its budget read as whole."""
    context = make_context(RanOutChain(), database)

    await chat_handler.respond(make_update(context.bot), context)

    shown = [*sent, *(call.args[0] for call in context.bot.edit_message_text.await_args_list)]
    assert "ran out of room" in shown[-1]
    async with database.session() as db:
        rows = await history.recent(db, 7)
    assert rows[1].content == "Half an ans"


async def test_a_whole_reply_carries_no_note(database: Database, sent: list[str]) -> None:
    context = make_context(StreamingChain("All of it."), database)

    await chat_handler.respond(make_update(context.bot), context)

    shown = [*sent, *(call.args[0] for call in context.bot.edit_message_text.await_args_list)]
    assert not any("cut short" in text for text in shown)
