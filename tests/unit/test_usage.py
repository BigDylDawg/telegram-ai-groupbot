"""Usage accounting behind /stats."""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import select

from gptbot.db import history, usage
from gptbot.db.models import CHIME, CHIME_CHECK, UsageRecord
from gptbot.db.session import Database


async def add(db_session, chat_id: int = 1, model: str = "p/primary", **kw) -> None:  # type: ignore[no-untyped-def]
    await usage.record(
        db_session,
        chat_id=chat_id,
        model=model,
        prompt_tokens=kw.get("prompt_tokens", 100),
        completion_tokens=kw.get("completion_tokens", 50),
        kind=kw.get("kind", "reply"),
        streamed=kw.get("streamed", True),
    )


async def test_empty_chat_summarises_to_zero(database: Database) -> None:
    async with database.session() as db:
        summary = await usage.summarise(db, 1)
    assert summary.replies == 0
    assert summary.total_tokens == 0


async def test_totals_add_up(database: Database) -> None:
    async with database.session() as db:
        for _ in range(3):
            await add(db)

    async with database.session() as db:
        summary = await usage.summarise(db, 1)

    assert summary.replies == 3
    assert summary.prompt_tokens == 300
    assert summary.completion_tokens == 150
    assert summary.total_tokens == 450


async def test_models_are_counted_separately(database: Database) -> None:
    async with database.session() as db:
        await add(db, model="p/primary")
        await add(db, model="p/primary")
        await add(db, model="f/fallback")

    async with database.session() as db:
        summary = await usage.summarise(db, 1)

    assert summary.models == {"p/primary": 2, "f/fallback": 1}


async def test_chats_are_accounted_separately(database: Database) -> None:
    async with database.session() as db:
        await add(db, chat_id=1)
        await add(db, chat_id=-100)

    async with database.session() as db:
        assert (await usage.summarise(db, 1)).replies == 1
        assert (await usage.summarise(db, -100)).replies == 1


async def test_last_model_is_the_most_recent(database: Database) -> None:
    async with database.session() as db:
        await add(db, model="first/model")
        await add(db, model="second/model")

    async with database.session() as db:
        assert await usage.last_model(db, 1) == "second/model"


async def test_last_model_is_none_for_a_fresh_chat(database: Database) -> None:
    async with database.session() as db:
        assert await usage.last_model(db, 999) is None


async def test_usage_survives_reset(database: Database) -> None:
    """/reset clears the conversation. It must not erase what was spent."""
    async with database.session() as db:
        await history.append(db, chat_id=1, role="user", content="hi")
        await add(db)

    async with database.session() as db:
        await history.clear(db, 1)

    async with database.session() as db:
        assert await history.recent(db, 1) == []
        assert (await usage.summarise(db, 1)).replies == 1


class TestCostIsRecorded:
    """What a reply cost has to survive the write, or the budget counts nothing."""

    async def test_cost_round_trips(self, database: Database) -> None:
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=1,
                model="m",
                prompt_tokens=10,
                completion_tokens=5,
                cost=9.75e-06,
                streamed=False,
            )

        async with database.session() as db:
            rows = (await db.execute(select(UsageRecord.cost))).scalars().all()
        assert rows == [9.75e-06]

    async def test_an_unreported_cost_stays_null(self, database: Database) -> None:
        """Null is "not measured". Zero would claim the reply was free."""
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=1,
                model="m",
                prompt_tokens=10,
                completion_tokens=5,
                streamed=False,
            )

        async with database.session() as db:
            rows = (await db.execute(select(UsageRecord.cost))).scalars().all()
        assert rows == [None]


class TestMonthToDateCost:
    """The number the budget wall is compared against."""

    async def record_cost(
        self, database: Database, cost: float | None, when: dt.datetime, chat_id: int = 1
    ) -> None:
        async with database.session() as db:
            db.add(
                UsageRecord(
                    chat_id=chat_id,
                    model="m",
                    prompt_tokens=1,
                    completion_tokens=1,
                    cost=cost,
                    streamed=False,
                    created_at=when,
                )
            )

    async def test_nothing_spent_is_zero(self, database: Database) -> None:
        async with database.session() as db:
            assert await usage.month_to_date_cost(db) == 0.0

    async def test_it_sums_this_month(self, database: Database) -> None:
        now = dt.datetime(2026, 9, 15, tzinfo=dt.UTC)
        await self.record_cost(database, 1.5, dt.datetime(2026, 9, 2, tzinfo=dt.UTC))
        await self.record_cost(database, 2.25, dt.datetime(2026, 9, 14, tzinfo=dt.UTC))

        async with database.session() as db:
            assert await usage.month_to_date_cost(db, now) == 3.75

    async def test_last_month_does_not_count(self, database: Database) -> None:
        """The wall lifts on the 1st, which is the whole point of a monthly cap."""
        now = dt.datetime(2026, 9, 15, tzinfo=dt.UTC)
        await self.record_cost(database, 50.0, dt.datetime(2026, 8, 31, 23, 59, tzinfo=dt.UTC))

        async with database.session() as db:
            assert await usage.month_to_date_cost(db, now) == 0.0

    async def test_it_spans_every_chat(self, database: Database) -> None:
        """One account, one card, one number."""
        now = dt.datetime(2026, 9, 15, tzinfo=dt.UTC)
        await self.record_cost(database, 1.0, dt.datetime(2026, 9, 2, tzinfo=dt.UTC), chat_id=1)
        await self.record_cost(database, 2.0, dt.datetime(2026, 9, 2, tzinfo=dt.UTC), chat_id=-99)

        async with database.session() as db:
            assert await usage.month_to_date_cost(db, now) == 3.0

    async def test_unmeasured_rows_are_ignored_not_counted_as_free(
        self, database: Database
    ) -> None:
        """Rows from before 0004 have an unknown cost, not a zero one."""
        now = dt.datetime(2026, 9, 15, tzinfo=dt.UTC)
        await self.record_cost(database, None, dt.datetime(2026, 9, 2, tzinfo=dt.UTC))
        await self.record_cost(database, 4.0, dt.datetime(2026, 9, 3, tzinfo=dt.UTC))

        async with database.session() as db:
            assert await usage.month_to_date_cost(db, now) == 4.0

    def test_the_month_starts_at_midnight_on_the_first(self) -> None:
        start = usage.month_start(dt.datetime(2026, 9, 15, 13, 45, 30, tzinfo=dt.UTC))
        assert start == dt.datetime(2026, 9, 1, 0, 0, 0, tzinfo=dt.UTC)


class TestKindSeparatesRepliesFromReminders:
    """Reading a /remind request is billed, so the budget counts it. It is not a reply.

    Without the distinction, setting a reminder inflated the reply count in
    /stats, put the parsing model into the "served by" table, and could make
    /model report it as the model that last answered the chat.
    """

    async def test_a_completion_is_a_reply_unless_it_says_otherwise(
        self, database: Database
    ) -> None:
        async with database.session() as db:
            await add(db)

        async with database.session() as db:
            kinds = (await db.execute(select(UsageRecord.kind))).scalars().all()
        assert kinds == ["reply"]

    async def test_a_reminder_is_not_counted_as_a_reply(self, database: Database) -> None:
        async with database.session() as db:
            await add(db, model="p/primary")
            await add(db, model="parser/model", kind="reminder")

        async with database.session() as db:
            summary = await usage.summarise(db, 1)

        assert summary.replies == 1
        assert summary.models == {"p/primary": 1}

    async def test_a_reminder_does_not_become_the_last_model(self, database: Database) -> None:
        async with database.session() as db:
            await add(db, model="answering/model")
            await add(db, model="parser/model", kind="reminder")

        async with database.session() as db:
            assert await usage.last_model(db, 1) == "answering/model"

    async def test_the_budget_still_counts_it(self, database: Database) -> None:
        """A budget that cannot see spend cannot cap it."""
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=1,
                model="parser/model",
                prompt_tokens=40,
                completion_tokens=12,
                cost=0.0002,
                kind="reminder",
                streamed=False,
            )

        async with database.session() as db:
            assert await usage.month_to_date_cost(db) == pytest.approx(0.0002)

    async def test_a_chat_with_only_reminders_reports_no_replies(self, database: Database) -> None:
        """Which is what /stats should say: nothing has been answered here yet."""
        async with database.session() as db:
            await add(db, kind="reminder")

        async with database.session() as db:
            summary = await usage.summarise(db, 1)

        assert summary.replies == 0
        assert summary.total_tokens == 0


class TestByKind:
    """What the chime cooldown and daily caps count, so they survive a deploy."""

    async def test_counts_and_the_latest_by_kind_and_chat(self, database: Database) -> None:
        async with database.session() as db:
            for chat_id, kind in ((-100, CHIME), (-100, CHIME), (-100, CHIME_CHECK), (-200, CHIME)):
                await usage.record(
                    db,
                    chat_id=chat_id,
                    model="p/primary",
                    prompt_tokens=1,
                    completion_tokens=1,
                    streamed=False,
                    kind=kind,
                )
        start_of_day = dt.datetime.now(tz=dt.UTC).replace(hour=0, minute=0, second=0)
        async with database.session() as db:
            assert await usage.count_since(db, chat_id=-100, kind=CHIME, since=start_of_day) == 2
            assert (
                await usage.count_since(db, chat_id=-100, kind=CHIME_CHECK, since=start_of_day) == 1
            )
            latest = await usage.last_at(db, chat_id=-100, kind=CHIME)
            assert latest is not None and latest.tzinfo is not None
            assert await usage.last_at(db, chat_id=-300, kind=CHIME) is None


class TestCacheReads:
    """What decides whether trimming history saves anything, kept past a deploy."""

    async def reply(self, database: Database, prompt: int, cached: int | None) -> None:
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=1,
                model="m",
                prompt_tokens=prompt,
                completion_tokens=5,
                cached_tokens=cached,
                streamed=False,
            )

    async def test_the_rate_covers_only_replies_that_were_measured(
        self, database: Database
    ) -> None:
        """A row from before 0016, or an estimate, is not a miss."""
        await self.reply(database, 1000, None)
        await self.reply(database, 1000, 750)
        await self.reply(database, 3000, 0)

        async with database.session() as db:
            summary = await usage.summarise(db, 1)

        assert summary.prompt_tokens == 5000
        assert summary.cached_tokens == 750
        assert summary.cache_rate == pytest.approx(750 / 4000)
        assert summary.cache_since is not None

    async def test_nothing_measured_is_no_rate(self, database: Database) -> None:
        await self.reply(database, 1000, None)

        async with database.session() as db:
            summary = await usage.summarise(db, 1)

        assert summary.cache_rate is None
        assert summary.cache_since is None
