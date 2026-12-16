"""The heads-up about the Claude credit (Phase 19, PROJECT_PLAN.md 5.10).

No live calls: the decision is pure, and the job runs against an in-memory
database and a mocked bot.
"""

from __future__ import annotations

import datetime as dt
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy import select
from telegram.error import BadRequest, ChatMigrated, Forbidden, TimedOut

from gptbot.chat import credit_notice
from gptbot.chat.credit_notice import BACK, OUT, WARN, Sent, State, due
from gptbot.db.models import CreditNotice, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import credit_notice as job
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.spend import CreditWall, credit_cycle_start

CYCLE = dt.datetime(2026, 10, 26, tzinfo=dt.UTC)
EARLIER_CYCLE = dt.datetime(2026, 9, 26, tzinfo=dt.UTC)
NOON = dt.datetime(2026, 11, 3, 12, 0, tzinfo=dt.UTC)


def state(**overrides: object) -> State:
    base: dict[str, object] = {
        "cycle_start": CYCLE,
        "credit_usd": 100.0,
        "spent": 10.0,
        "wall_stands": False,
        "wall_until": None,
        "last_claude": None,
    }
    return State(**{**base, **overrides})  # type: ignore[arg-type]


def at(minutes: float) -> dt.datetime:
    return NOON + dt.timedelta(minutes=minutes)


class TestWarning:
    def test_nothing_is_due_below_the_share(self) -> None:
        assert due([], state(spent=79.99)) is None

    def test_the_share_warns_once_a_cycle(self) -> None:
        assert due([], state(spent=80.0)) == WARN
        assert due([Sent(WARN, CYCLE, at(0))], state(spent=95.0)) is None
        # A warning in last cycle says nothing about this one.
        assert due([Sent(WARN, EARLIER_CYCLE, at(-1))], state(spent=80.0)) == WARN

    def test_no_credit_figure_means_no_warning(self) -> None:
        """LLM_CLAUDE_MONTHLY_CREDIT_USD at 0: nothing to take 80% of."""
        assert due([], state(credit_usd=0.0, spent=500.0)) is None

    def test_a_cycle_that_already_ran_out_is_not_warned(self) -> None:
        """After a "back" in the same cycle, an 80% warning would only confuse."""
        sent = [Sent(OUT, CYCLE, at(0)), Sent(BACK, CYCLE, at(60))]
        assert due(sent, state(spent=90.0)) is None


class TestOutAndBack:
    def test_the_wall_standing_tells_the_chat_once(self) -> None:
        assert due([], state(wall_stands=True)) == OUT
        assert due([Sent(OUT, CYCLE, at(0))], state(wall_stands=True)) is None

    def test_the_out_comes_even_with_no_warning_before_it(self) -> None:
        """The 80% is the bot's estimate, so the credit can run out first."""
        assert due([], state(wall_stands=True, spent=40.0)) == OUT

    def test_no_warning_while_the_wall_stands(self) -> None:
        assert due([Sent(OUT, CYCLE, at(0))], state(wall_stands=True, spent=99.0)) is None

    def test_back_needs_a_claude_success_after_the_wall_came_down(self) -> None:
        out = [Sent(OUT, CYCLE, at(0))]
        expired = state(wall_until=at(60), last_claude=at(90))
        assert due(out, expired) == BACK

    def test_a_reply_in_flight_when_the_credit_ran_out_is_not_back(self) -> None:
        """The flap the plan names: a streamed reply finishing just after the
        refusal writes a Claude row after the "out". It must not post "back"
        when the wall expires, or the next refusal posts "out" again."""
        out = [Sent(OUT, CYCLE, at(0))]
        assert due(out, state(wall_until=at(60), last_claude=at(0.2))) is None

    def test_after_a_restart_the_out_row_is_the_line(self) -> None:
        """A fresh process has no wall time, so only the out row can be used."""
        out = [Sent(OUT, CYCLE, at(0))]
        assert due(out, state(wall_until=None, last_claude=at(5))) == BACK
        assert due(out, state(wall_until=None, last_claude=at(-5))) is None

    def test_once_back_a_new_out_is_told_again(self) -> None:
        sent = [Sent(OUT, CYCLE, at(0)), Sent(BACK, CYCLE, at(120))]
        assert due(sent, state(wall_stands=True)) == OUT
        assert due(sent, state(wall_until=at(60), last_claude=at(200))) is None


class TestText:
    RENEWS = dt.datetime(2026, 11, 26, tzinfo=dt.UTC)

    def test_each_notice_names_what_happens_and_when_it_renews(self) -> None:
        assert "80%" in credit_notice.text(WARN, self.RENEWS)
        assert "26 November" in credit_notice.text(WARN, self.RENEWS)
        assert "run out" in credit_notice.text(OUT, self.RENEWS)
        assert "26 November" in credit_notice.text(OUT, self.RENEWS)
        assert "back" in credit_notice.text(BACK, self.RENEWS)

    def test_no_em_dashes_and_no_markup(self) -> None:
        for kind in (WARN, OUT, BACK):
            for backup in (True, False):
                sent = credit_notice.text(kind, self.RENEWS, backup=backup)
                assert "—" not in sent
                assert "<" not in sent

    def test_a_backup_is_promised_only_when_there_is_one(self) -> None:
        for kind in (WARN, OUT):
            assert "replies come from a backup" in credit_notice.text(kind, self.RENEWS)
            without = credit_notice.text(kind, self.RENEWS, backup=False)
            assert "replies come from" not in without
            assert "cannot answer until it renews on 26 November" in without


GROUP = -100
OTHER_GROUP = -200
DIRECT = 7


def make_chain(wall: CreditWall, chain: list[str] | None = None) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=chain or ["anthropic:claude-opus-5-5", "a/one"],
        max_tokens=2000,
        claude=MagicMock(),
        credit=wall,
    )


def context_for(
    database: Database,
    wall: CreditWall | None = None,
    *,
    chats: frozenset[int] = frozenset({GROUP, DIRECT}),
    credit_usd: float = 100.0,
    chain: list[str] | None = None,
    send_error: Exception | None = None,
) -> MagicMock:
    context = MagicMock()
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.CHAIN_KEY: make_chain(wall or CreditWall(), chain),
        chat_handler.ALLOWED_CHATS_KEY: chats,
        chat_handler.CREDIT_USD_KEY: credit_usd,
        chat_handler.CREDIT_RESET_DAY_KEY: 26,
    }
    context.bot.send_message = AsyncMock(side_effect=send_error)
    return context


async def spend(database: Database, cost: float, *, when: dt.datetime | None = None) -> None:
    async with database.session() as db:
        db.add(
            UsageRecord(
                chat_id=GROUP,
                model="anthropic:claude-opus-5-5",
                prompt_tokens=1,
                completion_tokens=1,
                streamed=True,
                cost=cost,
                created_at=when or dt.datetime.now(tz=dt.UTC),
            )
        )


async def recorded(database: Database) -> list[tuple[int, str]]:
    async with database.session() as db:
        rows = (await db.execute(select(CreditNotice).order_by(CreditNotice.id))).scalars()
        return [(row.chat_id, row.kind) for row in rows]


class TestJob:
    async def test_the_job_looks_at_what_is_left_to_answer(self, database: Database) -> None:
        wall = CreditWall()
        wall.raise_until(dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1))
        context = context_for(database, wall)
        context.application.bot_data[chat_handler.CHAIN_KEY].funds.refuse("a/one")

        await job.post_credit_notices(context)

        assert "no backup model" in context.bot.send_message.await_args.kwargs["text"]

    async def test_a_group_is_warned_once_and_a_direct_chat_never(self, database: Database) -> None:
        await spend(database, 85.0)
        context = context_for(database)

        await job.post_credit_notices(context)
        await job.post_credit_notices(context)

        context.bot.send_message.assert_awaited_once()
        sent = context.bot.send_message.await_args.kwargs
        assert sent["chat_id"] == GROUP
        assert "80%" in sent["text"]
        # Plain text: nothing for Telegram to refuse as bad HTML.
        assert "parse_mode" not in sent
        assert await recorded(database) == [(GROUP, WARN)]

    async def test_out_then_back_across_a_wall(self, database: Database) -> None:
        wall = CreditWall()
        wall.raise_until(dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1))
        await job.post_credit_notices(context_for(database, wall))
        assert await recorded(database) == [(GROUP, OUT)]

        # The wall came down a minute ago and Claude has answered since.
        wall.until = dt.datetime.now(tz=dt.UTC) - dt.timedelta(minutes=1)
        await spend(database, 0.02)
        context = context_for(database, wall)
        await job.post_credit_notices(context)

        assert "back" in context.bot.send_message.await_args.kwargs["text"]
        assert await recorded(database) == [(GROUP, OUT), (GROUP, BACK)]

    async def test_a_restart_does_not_repeat_the_out(self, database: Database) -> None:
        """The wall lives in memory; the row is what a new process reads."""
        standing = CreditWall()
        standing.raise_until(dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1))
        await job.post_credit_notices(context_for(database, standing))

        again = CreditWall()
        again.raise_until(dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1))
        context = context_for(database, again)
        await job.post_credit_notices(context)

        context.bot.send_message.assert_not_awaited()
        assert await recorded(database) == [(GROUP, OUT)]

    async def test_every_allowlisted_group_is_told(self, database: Database) -> None:
        await spend(database, 90.0)
        context = context_for(database, chats=frozenset({GROUP, OTHER_GROUP, DIRECT}))

        await job.post_credit_notices(context)

        told = sorted(call.kwargs["chat_id"] for call in context.bot.send_message.await_args_list)
        assert told == [OTHER_GROUP, GROUP]

    async def test_nothing_runs_without_a_claude_entry(self, database: Database) -> None:
        await spend(database, 99.0)
        wall = CreditWall()
        wall.raise_until(dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1))
        context = context_for(database, wall, chain=["a/one", "b/two"])

        await job.post_credit_notices(context)

        context.bot.send_message.assert_not_awaited()

    async def test_last_cycles_spend_does_not_count(self, database: Database) -> None:
        start = credit_cycle_start(26)
        await spend(database, 95.0, when=start - dt.timedelta(days=1))
        context = context_for(database)

        await job.post_credit_notices(context)

        context.bot.send_message.assert_not_awaited()

    @pytest.mark.parametrize(
        "error", [BadRequest("Chat not found"), Forbidden("bot was kicked from the group")]
    )
    async def test_a_dead_chat_is_recorded_not_retried(
        self, database: Database, error: Exception
    ) -> None:
        """BadRequest is a NetworkError in python-telegram-bot, and Forbidden is
        neither, so both need catching ahead of the retry branch."""
        await spend(database, 85.0)

        await job.post_credit_notices(context_for(database, send_error=error))

        assert await recorded(database) == [(GROUP, WARN)]

    @pytest.mark.parametrize("error", [TimedOut(), ChatMigrated(-1001234)])
    async def test_a_timeout_is_left_for_the_next_pass(
        self, database: Database, error: Exception
    ) -> None:
        """ChatMigrated too: a group mid-upgrade is told under its new ID once moved."""
        await spend(database, 85.0)

        await job.post_credit_notices(context_for(database, send_error=error))
        assert await recorded(database) == []

        await job.post_credit_notices(context_for(database))
        assert await recorded(database) == [(GROUP, WARN)]
