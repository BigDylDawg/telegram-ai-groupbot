"""The typing indicator: on at once, kept on through a slow reply, off before it appears."""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Message, Update, User
from telegram.error import NetworkError

from gptbot.core import typing_indicator
from gptbot.core.typing_indicator import TypingIndicator
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.client import Completion
from gptbot.llm.stream import ContentDelta, StreamFinished

ANSWER = "Here it is."
# Longer than several refreshes at the shortened cadence the handler tests use.
SLOW_SECONDS = 0.08


async def instant(seconds: float) -> None:
    """A sleep that yields one event loop turn instead of waiting."""
    del seconds
    await asyncio.sleep(0)


async def forever(seconds: float) -> None:
    """A sleep that never ends, so only the first action is sent."""
    del seconds
    await asyncio.Event().wait()


async def turns(count: int) -> None:
    for _ in range(count):
        await asyncio.sleep(0)


class TestTheIndicator:
    async def test_it_is_sent_at_once(self) -> None:
        send = AsyncMock()
        async with TypingIndicator(send, sleep=forever):
            await turns(1)
            send.assert_awaited_once()

    async def test_entering_does_not_wait_for_it(self) -> None:
        """The first action rides the refresh task, so the turn's work overlaps it."""
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow() -> None:
            started.set()
            await release.wait()

        indicator = TypingIndicator(slow, sleep=instant)
        async with indicator:
            assert not started.is_set()
            await started.wait()
            release.set()

    async def test_it_is_refreshed_while_the_work_runs(self) -> None:
        send = AsyncMock()
        async with TypingIndicator(send, sleep=instant):
            await turns(10)
        assert send.await_count > 2

    async def test_nothing_is_sent_after_stop(self) -> None:
        send = AsyncMock()
        indicator = TypingIndicator(send, sleep=instant)
        async with indicator:
            await turns(6)
            await indicator.stop()
            count = send.await_count
            await turns(10)
            assert send.await_count == count
            assert not indicator.running

    async def test_stop_is_safe_twice_and_after_exit(self) -> None:
        indicator = TypingIndicator(AsyncMock(), sleep=instant)
        async with indicator:
            await indicator.stop()
            await indicator.stop()
        await indicator.stop()
        assert not indicator.running

    async def test_a_failed_send_stops_neither_it_nor_the_reply(self) -> None:
        """Not being able to say the bot is typing is no reason to fail the reply."""
        calls = 0

        async def flaky() -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise NetworkError("Bad Gateway")

        indicator = TypingIndicator(flaky, sleep=instant)
        async with indicator:
            await turns(10)

        assert indicator.failed == 1
        assert indicator.sent >= 2

    def test_the_default_cadence_lands_inside_telegrams_five_seconds(self) -> None:
        assert 0 < typing_indicator.REFRESH_SECONDS < 5


@pytest.fixture
def timeline(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What reached Telegram, in order: "typing" for an action, "sent" for a message."""
    events: list[str] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        events.append("sent")
        return Message(
            message_id=1000 + len(events),
            date=dt.datetime.now(tz=dt.UTC),
            chat=self.chat,
            text=text,
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    # Short enough that a slow reply spans several refreshes.
    monkeypatch.setattr(typing_indicator, "REFRESH_SECONDS", 0.01)
    return events


class SlowStream:
    """Takes a while before its first fragment, as a searched turn does."""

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
        await asyncio.sleep(SLOW_SECONDS)
        yield ContentDelta(ANSWER)
        yield StreamFinished(model="p/primary", provider="Test", finish_reason="stop", usage={})


class SlowCompletion:
    """The buffered path's version of a slow turn."""

    @property
    def chain(self) -> list[str]:
        return ["p/primary"]

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    async def complete(self, messages: Any) -> Completion:
        await asyncio.sleep(SLOW_SECONDS)
        return Completion(
            text=ANSWER,
            model="p/primary",
            provider="Test",
            prompt_tokens=1,
            completion_tokens=1,
            reasoning_tokens=0,
            cached_tokens=0,
        )


def make_context(chain: Any, database: Database, timeline: list[str], *, stream: bool) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"

    async def show_typing(**kwargs: Any) -> bool:
        timeline.append("typing")
        return True

    context.bot.send_chat_action = AsyncMock(side_effect=show_typing)
    context.bot.edit_message_text = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: stream,
    }
    return context


def make_update(bot: Any) -> Update:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text="what happened today?",
    )
    message.set_bot(bot)
    return Update(update_id=1, message=message)


class TestTheHandlerKeepsItOn:
    @pytest.mark.parametrize("stream", [True, False], ids=["streamed", "buffered"])
    async def test_a_slow_reply_keeps_it_on_until_the_reply_appears(
        self, database: Database, timeline: list[str], stream: bool
    ) -> None:
        chain = SlowStream() if stream else SlowCompletion()
        context = make_context(chain, database, timeline, stream=stream)

        await chat_handler.respond(make_update(context.bot), context)

        first_message = timeline.index("sent")
        assert timeline[:first_message].count("typing") >= 3
        # Sent after the reply started, it would show "typing" under an answer
        # that is already on screen.
        assert "typing" not in timeline[first_message:]

    async def test_nothing_is_sent_once_the_turn_is_over(
        self, database: Database, timeline: list[str]
    ) -> None:
        context = make_context(SlowStream(), database, timeline, stream=True)

        await chat_handler.respond(make_update(context.bot), context)
        count = timeline.count("typing")
        await asyncio.sleep(SLOW_SECONDS)

        assert timeline.count("typing") == count
