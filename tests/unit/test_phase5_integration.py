"""Rate limiting, /model, and /stats through the handlers."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Message, Update, User

from gptbot.core.ratelimit import RateLimiter
from gptbot.db import usage
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands
from gptbot.llm.client import Completion


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class Chain:
    def __init__(self) -> None:
        self.calls = 0
        self._chain = ["p/primary", "f/one"]
        self.reasoning_effort = "high"
        self.max_tokens = 4000

    @property
    def chain(self) -> list[str]:
        return list(self._chain)

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    async def complete(self, messages: Any) -> Completion:
        self.calls += 1
        return Completion(
            text="an answer",
            model="p/primary",
            provider="Test",
            prompt_tokens=100,
            completion_tokens=50,
            reasoning_tokens=0,
            cached_tokens=0,
        )


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


def context_for(chain: Any, database: Database, limiter: RateLimiter | None = None) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: False,
        chat_handler.VISION_KEY: ["p/primary"],
        chat_handler.LIMITER_KEY: limiter,
    }
    return context


def message(text: str = "hello", *, user_id: int = 7, message_id: int = 1) -> Update:
    msg = Message(
        message_id=message_id,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=user_id, first_name="T", is_bot=False),
        text=text,
    )
    return Update(update_id=message_id, message=msg)


class TestRateLimiting:
    async def test_within_the_limit_the_model_is_called(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = Chain()
        limiter = RateLimiter(capacity=3, per_minute=60.0, now=Clock())
        context = context_for(chain, database, limiter)

        await chat_handler.respond(message(), context)
        assert chain.calls == 1

    async def test_over_the_limit_the_model_is_not_called(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """The point of the limit: protect the pool, not just warn the user."""
        chain = Chain()
        limiter = RateLimiter(capacity=2, per_minute=60.0, now=Clock())
        context = context_for(chain, database, limiter)

        for i in range(5):
            await chat_handler.respond(message(message_id=i + 1), context)

        assert chain.calls == 2

    async def test_limited_user_is_told_how_long_to_wait(
        self, database: Database, reply: AsyncMock
    ) -> None:
        limiter = RateLimiter(capacity=1, per_minute=60.0, now=Clock())
        context = context_for(Chain(), database, limiter)

        await chat_handler.respond(message(), context)
        await chat_handler.respond(message(message_id=2), context)

        assert "seconds" in reply.await_args.args[0]

    async def test_a_limited_turn_is_not_stored_in_history(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """A refused message never reached the model, so it is not context."""
        from gptbot.db import history

        limiter = RateLimiter(capacity=1, per_minute=60.0, now=Clock())
        context = context_for(Chain(), database, limiter)

        await chat_handler.respond(message("first"), context)
        await chat_handler.respond(message("refused", message_id=2), context)

        async with database.session() as db:
            rows = await history.recent(db, 7)
        assert all("refused" not in r.content for r in rows)

    async def test_one_user_does_not_limit_another(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = Chain()
        limiter = RateLimiter(capacity=1, per_minute=60.0, now=Clock())
        context = context_for(chain, database, limiter)

        await chat_handler.respond(message(user_id=1), context)
        await chat_handler.respond(message(user_id=1, message_id=2), context)
        await chat_handler.respond(message(user_id=2, message_id=3), context)

        assert chain.calls == 2

    async def test_no_limiter_configured_means_no_limiting(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = Chain()
        context = context_for(chain, database, None)

        for i in range(5):
            await chat_handler.respond(message(message_id=i + 1), context)

        assert chain.calls == 5


class TestUsageRecording:
    async def test_a_reply_records_usage(self, database: Database, reply: AsyncMock) -> None:
        context = context_for(Chain(), database)
        await chat_handler.respond(message(), context)

        async with database.session() as db:
            summary = await usage.summarise(db, 7)

        assert summary.replies == 1
        assert summary.prompt_tokens == 100
        assert summary.models == {"p/primary": 1}


class TestCommands:
    async def test_model_lists_the_chain_in_order(
        self, database: Database, reply: AsyncMock
    ) -> None:
        context = context_for(Chain(), database)
        await commands.model(message("/model"), context)

        sent = reply.await_args.args[0]
        assert "p/primary" in sent
        assert "f/one" in sent
        assert sent.index("p/primary") < sent.index("f/one")

    async def test_model_marks_the_primary_and_vision_support(
        self, database: Database, reply: AsyncMock
    ) -> None:
        context = context_for(Chain(), database)
        await commands.model(message("/model"), context)

        sent = reply.await_args.args[0]
        assert "primary" in sent
        assert "images" in sent

    async def test_model_reports_the_reasoning_effort_and_budget(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """The effort is a live setting, so /model reads it off the chain in use."""
        chain = Chain()
        chain.reasoning_effort = "medium"
        chain.max_tokens = 1234
        context = context_for(chain, database)
        await commands.model(message("/model"), context)

        sent = reply.await_args.args[0]
        assert "Reasoning effort: <code>medium</code>" in sent
        assert "1234 tokens" in sent

    async def test_model_reports_what_answered_last(
        self, database: Database, reply: AsyncMock
    ) -> None:
        context = context_for(Chain(), database)
        await chat_handler.respond(message(), context)
        await commands.model(message("/model", message_id=2), context)

        assert "Last reply here came from" in reply.await_args.args[0]

    async def test_model_says_so_when_nothing_has_answered(
        self, database: Database, reply: AsyncMock
    ) -> None:
        context = context_for(Chain(), database)
        await commands.model(message("/model"), context)
        assert "Nothing has been answered" in reply.await_args.args[0]

    async def test_stats_on_an_empty_chat(self, database: Database, reply: AsyncMock) -> None:
        context = context_for(Chain(), database)
        await commands.stats(message("/stats"), context)
        assert "No replies" in reply.await_args.args[0]

    async def test_stats_reports_totals(self, database: Database, reply: AsyncMock) -> None:
        context = context_for(Chain(), database)
        await chat_handler.respond(message(), context)
        await commands.stats(message("/stats", message_id=2), context)

        sent = reply.await_args.args[0]
        assert "Replies: 1" in sent
        assert "150" in sent
        # A measured miss is 0%, shown; only an unmeasured chat has no line.
        assert "Tokens in from cache: 0% since " in sent

    async def test_stats_reports_what_has_actually_been_spent(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """This test used to assert the opposite, and was wrong from 2026-08-26.

        It required /stats to contain no dollar sign, on the grounds that
        everything in the chain was free tier. The primary went paid that day
        and the assertion kept passing, which made a test the thing defending
        the false claim rather than catching it.
        """
        context = context_for(Chain(), database)
        await chat_handler.respond(message(), context)
        await commands.stats(message("/stats", message_id=2), context)

        sent = reply.await_args.args[0]
        assert "This month, across every chat" in sent
        assert "$" in sent
        assert "no money has been spent" not in sent.lower()


class TestStatsWithClaude:
    """Phase 17: the credit beside the cash, and the cash heading saying which it is."""

    async def test_the_credit_is_shown_beside_the_cash(
        self, database: Database, reply: AsyncMock
    ) -> None:
        from gptbot.db import usage
        from gptbot.llm.claude import ClaudeClient

        async with database.session() as db:
            await usage.record(
                db,
                chat_id=7,
                model="anthropic:claude-opus-5-5",
                prompt_tokens=100,
                completion_tokens=10,
                streamed=True,
                cost=1.25,
            )
            await usage.record(
                db,
                chat_id=7,
                model="p/primary",
                prompt_tokens=1,
                completion_tokens=1,
                streamed=True,
                cost=0.5,
            )
            await db.commit()
        context = context_for(Chain(), database)
        claude = MagicMock(spec=ClaudeClient)
        context.application.bot_data[chat_handler.CLAUDE_KEY] = claude
        context.application.bot_data[chat_handler.CREDIT_USD_KEY] = 100.0
        context.application.bot_data[chat_handler.CREDIT_RESET_DAY_KEY] = 1
        context.application.bot_data[chat_handler.BUDGET_USD_KEY] = 60.0

        await commands.stats(message("/stats"), context)

        sent = reply.await_args.args[0]
        assert "Claude credit this cycle" in sent
        assert "Used: about $1.25 of $100.00" in sent
        assert "OpenRouter this month, across every chat" in sent
        assert "Spent: $0.50 of $60.00" in sent

    async def test_without_claude_nothing_changes(
        self, database: Database, reply: AsyncMock
    ) -> None:
        context = context_for(Chain(), database)
        await chat_handler.respond(message(), context)
        await commands.stats(message("/stats", message_id=2), context)

        sent = reply.await_args.args[0]
        assert "Claude credit" not in sent
        assert "This month, across every chat" in sent


def test_the_next_refresh_is_the_reset_day_after_this_cycle_began() -> None:
    from gptbot.llm.spend import next_credit_refresh

    now = dt.datetime(2026, 11, 30, 9, tzinfo=dt.UTC)
    assert next_credit_refresh(26, now=now) == dt.datetime(2026, 12, 26, tzinfo=dt.UTC)
    december = dt.datetime(2026, 12, 27, tzinfo=dt.UTC)
    assert next_credit_refresh(26, now=december) == dt.datetime(2027, 1, 26, tzinfo=dt.UTC)
