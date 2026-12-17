"""Saying what a slow reply is doing (Phase 47, PROJECT_PLAN.md 5.34, PROGRESS_LINES)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import respx
from telegram.constants import ChatType
from telegram.error import BadRequest, RetryAfter, TimedOut

from gptbot import bot as bot_module
from gptbot.core.progress import MIN_LINE_INTERVAL, Pause, Progress, with_pauses
from gptbot.core.reply import MAX_FLOOD_WAIT, reply_status
from gptbot.core.streaming import StreamRenderer
from gptbot.db import history
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.errors import LLMRefused, LLMUnavailable
from gptbot.llm.search import SEARCH_TOOL
from gptbot.llm.stream import ContentDelta, StreamFinished, Working
from tests.unit import test_bot_wiring as wiring
from tests.unit import test_search_chain as searching
from tests.unit.test_claude_chain import ENDPOINT, FakeClaude, finished, make_chain, ok_stream
from tests.unit.test_claude_client import (
    HEAD,
    MESSAGES,
    Server,
    client_for,
    collect,
    fetched_page,
    message,
    text,
)
from tests.unit.test_code_files import ran
from tests.unit.test_stream_handler import StreamingChain, make_context, make_update, sent
from tests.unit.test_stream_renderer import FakeClock, Telegram

__all__ = ["sent"]  # A fixture, imported for its name.

SLOW = 0.02


class TestTheLine:
    def test_nothing_until_the_stream_is_quiet_and_a_tool_is_known(self) -> None:
        work = Progress(FakeClock())
        work.paused()
        assert work.due() is None  # Thinking, which is never shown.

        work = Progress(FakeClock())
        work.started("code")
        assert work.due() is None
        work.paused()
        assert work.due() == "Running code..."
        assert work.due() is None  # Already on screen.

    def test_a_burst_is_one_line_and_the_last_step_comes_at_the_next_pause(self) -> None:
        clock = FakeClock()
        work = Progress(clock)
        work.paused()
        lines = []
        for _ in range(3):
            work.started("search")
            lines.append(work.due())
        assert lines == ["Searching the web...", None, None]

        clock.advance(MIN_LINE_INTERVAL)
        assert work.due() == "Searching the web (step 3)..."
        work.started("read")
        clock.advance(MIN_LINE_INTERVAL)
        assert work.due() == "Reading the page..."

    def test_text_ends_it(self) -> None:
        """Or a model thinking after its text would be said to be running code."""
        work = Progress(FakeClock())
        work.started("code")
        work.paused()
        work.answered()
        work.paused()
        assert work.due() is None


class TestPauses:
    async def test_one_per_silence_and_nothing_lost(self) -> None:
        async def events() -> AsyncIterator[str]:
            yield "a"
            await asyncio.sleep(SLOW * 5)
            yield "b"
            yield "c"

        seen = [event async for event in with_pauses(events(), SLOW)]

        assert [event for event in seen if not isinstance(event, Pause)] == ["a", "b", "c"]
        assert [isinstance(event, Pause) for event in seen] == [False, True, False, False]

    async def test_steps_shorter_than_the_wait_still_pause(self) -> None:
        """Live, each step restarted the clock and the first line came at 11 seconds."""

        async def events() -> AsyncIterator[Working]:
            for _ in range(6):
                yield Working("code")
                await asyncio.sleep(SLOW * 2)

        seen = [event async for event in with_pauses(events(), SLOW * 5)]

        assert any(isinstance(event, Pause) for event in seen[:-1])

    async def test_a_failure_arrives_after_what_came_before_it(self) -> None:
        async def events() -> AsyncIterator[str]:
            yield "a"
            raise LLMUnavailable("gone")

        seen = []
        with pytest.raises(LLMUnavailable):
            async for event in with_pauses(events(), 1):
                # Slower than the stream: the failure is already waiting.
                await asyncio.sleep(SLOW)
                seen.append(event)
        assert seen == ["a"]

    async def test_closing_it_stops_the_stream(self) -> None:
        """Left running, a reply nobody is reading would go on being billed."""
        closed = []

        async def events() -> AsyncIterator[str]:
            try:
                yield "a"
                await asyncio.sleep(60)
            finally:
                closed.append(True)

        before = asyncio.all_tasks()
        paced = with_pauses(events(), 1)
        assert await anext(paced) == "a"
        await asyncio.sleep(0)
        await paced.aclose()

        assert closed == [True]
        assert asyncio.all_tasks() == before


class TestOnScreen:
    async def test_the_answer_takes_the_message_over(self) -> None:
        telegram = Telegram()
        renderer = StreamRenderer(telegram.send, telegram.edit, now=FakeClock())
        post = AsyncMock(return_value=77)

        assert await renderer.show_status("Running code...", post)
        assert await renderer.show_status("Running code (step 2)...", post)
        assert not renderer.started
        await renderer.feed("Done.")
        await renderer.finish()

        post.assert_awaited_once_with("<i>Running code...</i>")
        assert telegram.sent == []
        assert telegram.edited == [(77, "<i>Running code (step 2)...</i>"), (77, "Done.")]
        assert renderer.message_ids == (77,)
        assert renderer.drop_status() is None

    async def test_under_text_it_goes_when_the_answer_ends_there(self) -> None:
        telegram = Telegram()
        renderer = StreamRenderer(telegram.send, telegram.edit, now=FakeClock())
        await renderer.feed("Let me check.")
        post = AsyncMock()

        assert await renderer.show_status("Searching the web...", post)
        await renderer.finish()

        post.assert_not_awaited()
        assert telegram.edited == [
            (1, "Let me check.\n\n<i>Searching the web...</i>"),
            (1, "Let me check."),
        ]

    async def test_text_held_back_is_shown_once_a_tool_starts(self) -> None:
        """A sentence stopped at "Now build" for 12 seconds of the first live run."""
        telegram = Telegram()
        renderer = StreamRenderer(telegram.send, telegram.edit, now=FakeClock())
        await renderer.feed("Now build")
        await renderer.feed(" it.")
        assert telegram.edited == []

        await renderer.flush()
        await renderer.flush()
        assert telegram.edited == [(1, "Now build it.")]

        # A step later, with the line up: it stays.
        await renderer.show_status("Running code...", AsyncMock())
        await renderer.flush()
        assert len(telegram.edited) == 2

    async def test_a_line_somebody_deleted_costs_nothing(self) -> None:
        telegram = Telegram()
        edit = AsyncMock(side_effect=BadRequest("Message to edit not found"))
        renderer = StreamRenderer(telegram.send, edit, now=FakeClock())
        await renderer.show_status("Running code...", AsyncMock(return_value=77))

        await renderer.feed("Done.")

        assert telegram.sent == ["Done."]
        assert renderer.drop_status() == 77  # In case it is still there.

    async def test_a_failed_update_is_not_retried_and_raises_nothing(self) -> None:
        edit = AsyncMock(side_effect=TimedOut())
        renderer = StreamRenderer(AsyncMock(), edit, now=FakeClock())
        await renderer.show_status("Running code...", AsyncMock(return_value=77))

        assert not await renderer.show_status("Running code (step 2)...", AsyncMock())
        edit.assert_awaited_once()


class TestSendingIt:
    def group(self, slow_mode: int | None) -> MagicMock:
        target = MagicMock(chat_id=-100, message_id=7)
        target.chat.type = ChatType.SUPERGROUP
        target.reply_text = AsyncMock(return_value=SimpleNamespace(message_id=5))
        target.get_bot.return_value.get_chat = AsyncMock(
            return_value=SimpleNamespace(slow_mode_delay=slow_mode)
        )
        return target

    @pytest.mark.parametrize(
        ("slow_mode", "shown"), [(None, 5), (10, 5), (int(MAX_FLOOD_WAIT) + 1, None)]
    )
    async def test_not_where_what_replaces_it_would_be_refused(
        self, slow_mode: int | None, shown: int | None
    ) -> None:
        target = self.group(slow_mode)

        assert await reply_status(target, "<i>x</i>") == shown
        assert target.reply_text.await_count == (0 if shown is None else 1)

    async def test_flood_control_is_never_waited_out(self) -> None:
        target = self.group(None)
        target.reply_text.side_effect = RetryAfter(5)

        assert await reply_status(target, "<i>x</i>") is None
        target.reply_text.assert_awaited_once()


class TestWhatReportsIt:
    async def test_claude_names_each_server_tool_as_it_starts(self) -> None:
        shell = {**ran("srvtoolu_2"), "name": "bash_code_execution"}
        server = Server(message([ran("srvtoolu_1"), shell, *fetched_page(), text("Done.")]))

        events = await collect(
            client_for(server, code_execution=True, web_fetch=True).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        )

        kinds = [event.kind for event in events if isinstance(event, Working)]
        assert kinds == ["code", "code", "read"]

    @respx.mock
    async def test_a_model_that_fails_after_one_still_falls_back(self) -> None:
        """Nothing is on screen yet, so a retry is as safe as before any event."""
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        claude = FakeClaude([Working("code"), LLMRefused("declined")])

        events = await collect(make_chain(claude).stream(MESSAGES))

        assert isinstance(events[-1], StreamFinished) and events[-1].model == "f/one"
        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["from openrouter"]

    async def test_one_is_passed_on_before_the_answer(self) -> None:
        claude = FakeClaude([Working("search"), ContentDelta("Hi"), finished()])

        events = await collect(make_chain(claude).stream(MESSAGES))

        assert events[:2] == [Working("search"), ContentDelta("Hi")]


class SlowChain(StreamingChain):
    """Runs code for a while, then answers, fails, or has only a file to show."""

    def __init__(self, *fragments: str, fails: bool = False, works: bool = True) -> None:
        super().__init__(*fragments)
        self.fails = fails
        self.works = works

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        if self.works:
            yield Working("code")
            await asyncio.sleep(SLOW * 4)
        if self.fails:
            raise LLMUnavailable("all down")
        async for event in super().stream(messages):
            yield event


def slow_context(chain: Any, database: Database, *, on: bool = True) -> MagicMock:
    context = make_context(chain, database)
    context.bot.delete_message = AsyncMock()
    context.application.bot_data[chat_handler.PROGRESS_KEY] = on
    return context


@pytest.fixture(autouse=True)
def impatient(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chat_handler, "QUIET_SECONDS", SLOW)


class TestAReply:
    async def test_the_line_becomes_the_answer(self, database: Database, sent: list[str]) -> None:
        context = slow_context(SlowChain("The chart ", "is ready."), database)

        await chat_handler.respond(make_update(context.bot), context)

        assert sent == ["<i>Running code...</i>"]
        last = context.bot.edit_message_text.await_args
        assert last.args[0].startswith("The chart is ready.")
        assert last.kwargs["message_id"] == 1001
        context.bot.delete_message.assert_not_awaited()
        async with database.session() as db:
            rows = await history.recent(db, 7)
        assert rows[-1].content == "The chart is ready."

    async def test_typing_stops_once_the_answer_has_it(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The answer is never sent here, only edited in, and sending is what stopped it."""
        stopped_before_edit = []
        context = slow_context(SlowChain("Ready."), database)
        real = chat_handler.TypingIndicator.stop

        async def stop(self: Any) -> None:
            stopped_before_edit.append(context.bot.edit_message_text.await_count == 0)
            await real(self)

        monkeypatch.setattr(chat_handler.TypingIndicator, "stop", stop)

        await chat_handler.respond(make_update(context.bot), context)

        assert stopped_before_edit[0]

    async def test_a_failure_takes_it_down_and_stores_nothing(
        self, database: Database, sent: list[str]
    ) -> None:
        context = slow_context(SlowChain(fails=True), database)

        await chat_handler.respond(make_update(context.bot), context)

        assert sent == ["<i>Running code...</i>", chat_handler.UNAVAILABLE]
        context.bot.delete_message.assert_awaited_once_with(chat_id=7, message_id=1001)
        async with database.session() as db:
            assert await history.recent(db, 7) == []

    async def test_a_quick_reply_shows_none(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(chat_handler, "QUIET_SECONDS", 30)
        context = slow_context(SlowChain("Quick."), database)

        await chat_handler.respond(make_update(context.bot), context)

        assert not any("Running" in shown for shown in sent)

    async def test_off_everything_is_sent_as_if_no_tool_had_been_named(
        self, database: Database, sent: list[str]
    ) -> None:
        outcomes = []
        for works in (True, False):
            sent.clear()
            context = slow_context(SlowChain("One ", "two.", works=works), database, on=False)
            await chat_handler.respond(make_update(context.bot), context)
            edits = [call.args[0] for call in context.bot.edit_message_text.await_args_list]
            outcomes.append((list(sent), edits))
            context.bot.delete_message.assert_not_awaited()

        assert outcomes[0] == outcomes[1]
        assert outcomes[0][0][0].startswith("One")


@respx.mock
async def test_a_search_the_bot_runs_itself_is_named() -> None:
    respx.post(ENDPOINT).side_effect = [
        searching.asks_to_search(),
        searching.search_found(),
        searching.answer(),
    ]

    events = await searching.drain(searching.make_chain({"tools/primary"}))

    assert events[0] == Working("search")
    assert searching.texts(events) == ["The headline is X."]


def test_the_switch_reads_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert bot_module.build(wiring.make_settings()).bot_data[chat_handler.PROGRESS_KEY] is False
    monkeypatch.setenv("PROGRESS_LINES", "true")
    assert bot_module.build(wiring.make_settings()).bot_data[chat_handler.PROGRESS_KEY] is True
