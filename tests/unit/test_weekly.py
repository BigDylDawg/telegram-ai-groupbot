"""Phase 35: the owner's weekly usage summary, and /report (PROJECT_PLAN.md 5.20).

No live calls: the summary is counted from an in-memory database and sent
through a mocked bot.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from telegram import Chat, Message, MessageEntity, Update, User
from telegram.error import BadRequest, ChatMigrated, Forbidden, RetryAfter, TimedOut

from gptbot import bot
from gptbot.chat import weekly
from gptbot.core.formatting import TELEGRAM_MAX_MESSAGE
from gptbot.db import weekly as records
from gptbot.db.models import (
    ChatTraffic,
    Memory,
    Quote,
    Reminder,
    UsageRecord,
    WeeklySummary,
)
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import reminders as reminders_handler
from gptbot.handlers import weekly as job
from gptbot.llm.claude import ClaudeClient
from gptbot.llm.client import Balance, OpenRouterClient
from gptbot.llm.errors import LLMError
from tests.unit import test_bot_wiring as wiring

LONDON = "Europe/London"
OWNER = 42
GROUP = -100
QUIET_GROUP = -150
UNLISTED_GROUP = -300
DIRECT = 7

# Wednesday 25 November 2026, noon UTC (and in London, on GMT).
NOW = dt.datetime(2026, 11, 25, 12, 0, tzinfo=dt.UTC)
MONDAY = dt.date(2026, 11, 23)


def utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(year, month, day, hour, minute, tzinfo=dt.UTC)


class TestWhenItIsDue:
    def test_the_sunday_before_still_belongs_to_last_week(self) -> None:
        """Sent last week, nothing; never sent, last week's goes late, not this week's."""
        sunday = utc(2026, 11, 22, 23, 59)
        last_week = MONDAY - dt.timedelta(days=7)
        assert weekly.due(sunday, LONDON, {last_week}) is None
        assert weekly.due(sunday, LONDON, set()) == last_week

    def test_not_a_minute_before_nine_on_monday(self) -> None:
        assert weekly.due(utc(2026, 11, 23, 8, 59), LONDON, set()) is None

    def test_from_nine_on_monday(self) -> None:
        assert weekly.due(utc(2026, 11, 23, 9, 0), LONDON, set()) == MONDAY

    def test_a_bot_down_on_monday_sends_later_that_week(self) -> None:
        assert weekly.due(NOW, LONDON, set()) == MONDAY
        assert weekly.due(utc(2026, 11, 29, 23, 59), LONDON, set()) == MONDAY

    def test_never_twice_in_a_week(self) -> None:
        assert weekly.due(NOW, LONDON, {MONDAY}) is None
        # Last week's row says nothing about this one.
        assert weekly.due(NOW, LONDON, {MONDAY - dt.timedelta(days=7)}) == MONDAY

    def test_a_zone_ahead_of_utc_sends_on_the_utc_sunday(self) -> None:
        """Auckland is UTC+13 in November: its Monday 09:00 is Sunday 20:00 UTC."""
        auckland = "Pacific/Auckland"
        assert weekly.due(utc(2026, 11, 22, 19, 59), auckland, set()) is None
        assert weekly.due(utc(2026, 11, 22, 20, 0), auckland, set()) == MONDAY

    def test_a_zone_behind_utc_waits_for_its_own_nine(self) -> None:
        """Los Angeles is UTC-8: Monday 09:00 there is 17:00 UTC."""
        angeles = "America/Los_Angeles"
        assert weekly.due(utc(2026, 11, 23, 16, 59), angeles, set()) is None
        assert weekly.due(utc(2026, 11, 23, 17, 0), angeles, set()) == MONDAY

    @pytest.mark.parametrize(
        ("monday", "nine_utc"),
        [
            # The day after the clocks go forward: 09:00 BST is 08:00 UTC.
            (dt.date(2026, 3, 30), 8),
            # Midsummer, still on BST.
            (dt.date(2026, 7, 13), 8),
            # The day after they go back: 09:00 GMT is 09:00 UTC.
            (dt.date(2026, 10, 26), 9),
        ],
    )
    def test_nine_local_follows_daylight_saving(self, monday: dt.date, nine_utc: int) -> None:
        at = dt.datetime.combine(monday, dt.time(nine_utc), tzinfo=dt.UTC)
        assert weekly.due(at - dt.timedelta(minutes=1), LONDON, set()) is None
        assert weekly.due(at, LONDON, set()) == monday

    def test_a_week_spanning_the_new_year_is_keyed_by_its_monday(self) -> None:
        assert weekly.week_of(utc(2027, 1, 1, 12), LONDON) == dt.date(2026, 12, 28)


async def seed(database: Database) -> None:
    """A week across a group, a quiet group, a group nobody listed and a direct chat."""
    day_ago = NOW - dt.timedelta(days=1)
    async with database.session() as db:

        def usage(chat: int, kind: str, model: str = "m/carbon", **fields: Any) -> None:
            base: dict[str, Any] = {
                "chat_id": chat,
                "model": model,
                "kind": kind,
                "cached_tokens": 0,
                "streamed": False,
                "created_at": day_ago,
            }
            db.add(UsageRecord(**{**base, **fields}))

        usage(GROUP, "reply", streamed=True, cost=0.01, web_searches=2)
        usage(GROUP, "reply", streamed=True, cost=0.01, web_searches=0, pdf=True)
        usage(
            GROUP,
            "reply",
            model="anthropic:claude-opus-5-5",
            cost=0.30,
            web_searches=1,
            link_read=True,
        )
        # Usage the provider never reported.
        usage(GROUP, "reply", cached_tokens=None, cost=None)
        usage(UNLISTED_GROUP, "reply")
        usage(DIRECT, "reply", cost=0.02)
        # A picture is written without a cache figure: not an estimate.
        usage(GROUP, "image", model="m/drawing", cached_tokens=None, cost=0.04)
        usage(GROUP, "chime_check")
        usage(GROUP, "chime_react")
        usage(GROUP, "chime")
        usage(GROUP, "learn")
        # Outside the window: counted by nothing.
        usage(
            GROUP,
            "reply",
            created_at=NOW - dt.timedelta(days=8),
            cost=5.0,
            web_searches=9,
            pdf=True,
            link_read=True,
        )

        db.add(ChatTraffic(chat_id=GROUP, day=day_ago.date(), messages=120, characters=900))
        db.add(ChatTraffic(chat_id=QUIET_GROUP, day=day_ago.date(), messages=8, characters=40))
        db.add(
            Quote(
                chat_id=GROUP,
                speaker_id=11,
                name="Marlo",
                text="SECRET-QUOTE",
                said_at=day_ago,
                created_at=day_ago,
            )
        )
        db.add(
            Quote(
                chat_id=GROUP,
                speaker_id=11,
                name="Marlo",
                text="SECRET-OLD-QUOTE",
                said_at=NOW - dt.timedelta(days=30),
                created_at=NOW - dt.timedelta(days=30),
            )
        )
        db.add(
            Reminder(
                chat_id=GROUP,
                user_id=11,
                name="Marlo",
                text="SECRET-REMINDER",
                due_at=NOW + dt.timedelta(days=1),
            )
        )
        db.add(
            Memory(
                chat_id=GROUP,
                user_id=9,
                name="Alex",
                text="SECRET-FACT",
                created_at=NOW - dt.timedelta(days=40),
            )
        )
        db.add(Memory(chat_id=DIRECT, user_id=7, name="Sam", text="SECRET-NEW", created_at=day_ago))


def bot_data_for(
    database: Database, *, claude: bool = True, owner: int | None = OWNER
) -> dict[str, Any]:
    return {
        chat_handler.DB_KEY: database,
        chat_handler.OWNER_KEY: owner,
        chat_handler.ALLOWED_CHATS_KEY: frozenset({GROUP, QUIET_GROUP, DIRECT}),
        chat_handler.BUDGET_USD_KEY: 60.0,
        chat_handler.CREDIT_USD_KEY: 100.0,
        chat_handler.CREDIT_RESET_DAY_KEY: 26,
        chat_handler.CLAUDE_KEY: MagicMock(spec=ClaudeClient) if claude else None,
        reminders_handler.ZONE_KEY: LONDON,
    }


class TestTheSummary:
    async def test_counts_the_week_and_nothing_older(self, database: Database) -> None:
        await seed(database)

        text, figures = await job.summary(bot_data_for(database), NOW)

        assert figures.kinds["reply"] == 6
        assert "Replies: 6, 2 streamed" in text
        assert "- m/carbon: 5" in text
        assert "- anthropic:claude-opus-5-5: 1" in text
        assert text.startswith("Weekly summary: Wed 18 Nov to Wed 25 Nov 2026 (Europe/London)\n\n")

    async def test_other_work_by_kind_a_reaction_counted_as_a_check(
        self, database: Database
    ) -> None:
        await seed(database)

        text, _ = await job.summary(bot_data_for(database), NOW)

        assert "- Pictures: 1" in text
        assert "- Chime checks: 2" in text
        assert "- Chime reactions: 1" in text
        assert "- Chimes: 1" in text
        # A kind nobody named is shown by its stored name, never dropped.
        assert "- learn: 1" in text
        # A kind with no rows is left out.
        assert "Side-by-side" not in text

    async def test_a_picture_is_not_an_estimate(self, database: Database) -> None:
        await seed(database)

        text, figures = await job.summary(bot_data_for(database), NOW)

        assert figures.estimated == 1
        # Out of the rows that could be estimated: the picture is in neither count.
        assert "Usage estimated: 1 of 10 rows, the provider reported none" in text

    async def test_what_replies_used(self, database: Database) -> None:
        """Recorded on each reply since 0028; the logs that said it went with each deploy."""
        await seed(database)

        text, figures = await job.summary(bot_data_for(database), NOW)

        assert (figures.searched_replies, figures.searches) == (2, 3)
        assert (figures.pdf_replies, figures.link_reads) == (1, 1)
        assert "- Web search: 2 replies, 3 searches" in text
        assert "- A PDF: 1 reply" in text
        assert "- A link read: 1 reply" in text

    def test_nothing_used_says_nothing(self) -> None:
        figures = records.Figures(
            kinds={},
            streamed_replies=0,
            models={},
            estimated=0,
            quotes_saved=0,
            reminders_waiting=0,
            facts_kept=0,
            facts_added=0,
            replies_by_chat={},
            chimes_by_chat={},
            seen_by_chat={},
        )
        assert weekly.used_lines(figures) == []

    async def test_what_is_kept(self, database: Database) -> None:
        await seed(database)

        text, _ = await job.summary(bot_data_for(database), NOW)

        assert "- Quotes saved: 1" in text
        assert "- Reminders waiting: 1" in text
        assert "- Facts kept: 2, 1 new" in text

    async def test_spend_from_the_functions_stats_uses(self, database: Database) -> None:
        await seed(database)

        text, _ = await job.summary(bot_data_for(database), NOW)

        # Cash this week: 0.01 + 0.01 + 0.02 + 0.04; Claude 0.30 apart.
        assert "- This week: $0.08 cash, about $0.30 Claude credit" in text
        # The month includes the row eight days back (17 November).
        assert "- OpenRouter this month: $5.08 of $60.00, $54.92 left" in text
        assert "- Claude credit this cycle: about $0.30 of $100.00, renews 26 November" in text

    async def test_the_credit_cycle_is_not_the_week(self, database: Database) -> None:
        """A Claude row ten days back is in the cycle (from 26 October), not the week."""
        await seed(database)
        async with database.session() as db:
            db.add(
                UsageRecord(
                    chat_id=GROUP,
                    model="anthropic:claude-opus-5-5",
                    kind="reply",
                    cached_tokens=0,
                    streamed=False,
                    cost=1.00,
                    created_at=NOW - dt.timedelta(days=10),
                )
            )

        text, _ = await job.summary(bot_data_for(database), NOW)

        assert "- This week: $0.08 cash, about $0.30 Claude credit" in text
        assert "- Claude credit this cycle: about $1.30 of $100.00, renews 26 November" in text

    async def test_messages_seen_on_every_utc_day_the_window_touches(
        self, database: Database
    ) -> None:
        """The window opens Wed 18 Nov at noon: that day is read, the 17th is not.

        Traffic is kept by whole UTC day. Reading from the day after the
        window opens left a Monday's hours after the send in no summary.
        """
        await seed(database)
        since = NOW - weekly.WINDOW
        async with database.session() as db:
            db.add(ChatTraffic(chat_id=GROUP, day=since.date(), messages=5, characters=50))
            db.add(
                ChatTraffic(
                    chat_id=GROUP,
                    day=since.date() - dt.timedelta(days=1),
                    messages=1000,
                    characters=5000,
                )
            )

        text, figures = await job.summary(bot_data_for(database), NOW)

        assert figures.seen_by_chat[GROUP] == 125
        assert f"- {GROUP}: 4 replies, 1 chime, 125 messages seen" in text

    async def test_without_claude_the_credit_is_not_mentioned(self, database: Database) -> None:
        await seed(database)

        text, _ = await job.summary(bot_data_for(database, claude=False), NOW)

        assert "Claude credit" not in text
        assert "- This month: $5.08 of $60.00" in text

    async def test_groups_by_id_and_nobody_else(self, database: Database) -> None:
        """An allowlisted group is named by its ID; a direct chat's ID is a person's."""
        await seed(database)

        text, _ = await job.summary(bot_data_for(database), NOW)

        assert f"- {GROUP}: 4 replies, 1 chime, 120 messages seen" in text
        assert f"- {QUIET_GROUP}: 0 replies, 8 messages seen" in text
        assert "- Direct chats and other groups: 2 replies" in text
        assert str(UNLISTED_GROUP) not in text
        assert f"{DIRECT}:" not in text

    async def test_no_text_no_names_no_member_ids(self, database: Database) -> None:
        await seed(database)

        text, _ = await job.summary(bot_data_for(database), NOW)

        assert "SECRET" not in text
        for name in ("Marlo", "Alex", "Sam"):
            assert name not in text
        assert "<" not in text and "\u2014" not in text

    def test_stays_inside_one_message_however_busy(self) -> None:
        figures = records.Figures(
            kinds={"reply": 9_999_999, **{f"kind{n:02}": 99_999 for n in range(30)}},
            streamed_replies=9_999_999,
            models={f"vendor/{'x' * 110}-{n}": 99_999 for n in range(60)},
            estimated=9_999,
            quotes_saved=9_999,
            reminders_waiting=9_999,
            facts_kept=9_999,
            facts_added=9_999,
            replies_by_chat={-1_000_000_000_000 - n: 99_999 for n in range(60)},
            chimes_by_chat={-1_000_000_000_000 - n: 999 for n in range(60)},
            seen_by_chat={-1_000_000_000_000 - n: 99_999 for n in range(60)},
            price_changes=tuple(
                (f"vendor/{'y' * 190}-{n}", "repriced", "0.000002", "0.00001", "0.004", "0.02")
                for n in range(60)
            ),
        )
        spend = weekly.Spend(
            cash_week=1.0,
            claude_week=1.0,
            cash_month=1.0,
            budget_usd=60.0,
            claude_on=True,
            credit_cycle=1.0,
            credit_usd=100.0,
            credit_renews=NOW,
        )

        text = weekly.render(
            figures,
            spend,
            since=NOW - weekly.WINDOW,
            now=NOW,
            zone=LONDON,
            groups=frozenset(figures.replies_by_chat),
        )

        assert len(text) <= TELEGRAM_MAX_MESSAGE
        assert "- 55 other models: " in text
        assert "- 52 more allowlisted groups: " in text
        assert "- 55 other changes" in text
        assert weekly.CUT not in text

    def test_one_left_over_is_singular(self) -> None:
        """It read "1 others" until 2026-11-30."""
        shown = weekly.MAX_MODELS
        models = {f"m/{n}": 10 - n for n in range(shown + 1)}
        groups = {-100 - n: 1 for n in range(weekly.MAX_GROUPS + 1)}
        figures = records.Figures(
            kinds={"reply": 1},
            streamed_replies=0,
            models=models,
            estimated=0,
            quotes_saved=0,
            reminders_waiting=0,
            facts_kept=0,
            facts_added=0,
            replies_by_chat=groups,
            chimes_by_chat={},
            seen_by_chat={},
        )
        spend = weekly.Spend(
            cash_week=0.0,
            claude_week=0.0,
            cash_month=0.0,
            budget_usd=60.0,
            claude_on=False,
            credit_cycle=0.0,
            credit_usd=0.0,
            credit_renews=NOW,
        )

        text = weekly.render(
            figures,
            spend,
            since=NOW - weekly.WINDOW,
            now=NOW,
            zone=LONDON,
            groups=frozenset(groups),
        )

        assert "- 1 other model: " in text
        assert "- 1 more allowlisted group: " in text


def openrouter(balance: Balance | Exception) -> MagicMock:
    client = MagicMock(spec=OpenRouterClient)
    client.balance = AsyncMock(side_effect=[balance] if isinstance(balance, Exception) else None)
    if not isinstance(balance, Exception):
        client.balance.return_value = balance
    return client


class TestTheBalance:
    """The OpenRouter balance: read live, for the owner's eyes only."""

    async def test_the_balance_is_a_spend_line(self, database: Database) -> None:
        await seed(database)
        bot_data = bot_data_for(database)
        bot_data[chat_handler.CLIENT_KEY] = openrouter(Balance(bought=35.0, used=29.7))

        text, _ = await job.summary(bot_data, NOW)

        assert "- OpenRouter balance: $5.30 left of $35.00 bought" in text
        assert text.index("OpenRouter this month") < text.index("OpenRouter balance")

    async def test_a_failed_read_is_said_and_the_summary_still_goes(
        self, database: Database
    ) -> None:
        await seed(database)
        bot_data = bot_data_for(database)
        bot_data[chat_handler.CLIENT_KEY] = openrouter(LLMError("balance timed out"))

        text, _ = await job.summary(bot_data, NOW)

        assert "- OpenRouter balance: could not be read just now" in text
        assert "- OpenRouter this month: $5.08 of $60.00" in text

    async def test_no_client_no_line(self, database: Database) -> None:
        await seed(database)

        text, _ = await job.summary(bot_data_for(database), NOW)

        assert "balance" not in text

    async def test_a_report_refused_never_reads_it(
        self, database: Database, replied: list[tuple[str, dict[str, Any]]]
    ) -> None:
        client = openrouter(Balance(bought=35.0, used=29.7))
        for update in (
            command(user=DIRECT),
            command(chat=Chat(id=GROUP, type=Chat.SUPERGROUP)),
        ):
            context = command_context(database)
            context.application.bot_data[chat_handler.CLIENT_KEY] = client

            await job.report(update, context)

        assert [text for text, _ in replied] == [job.NOT_OWNER, job.DIRECT_ONLY]
        client.balance.assert_not_awaited()

    def test_only_the_owner_summary_reads_it(self) -> None:
        """Never /stats or anything a group sees: the owner's choice, 2026-12-02."""
        source = Path(job.__file__).resolve().parents[1]
        readers = sorted(
            str(path.relative_to(source))
            for path in source.rglob("*.py")
            if ".balance(" in path.read_text()
        )

        assert readers == ["handlers/weekly.py"]


class FakeClock:
    def __init__(self, now: dt.datetime) -> None:
        self.now = now

    def __call__(self) -> dt.datetime:
        return self.now


def context_for(
    database: Database, *, send_error: Exception | None = None, owner: int | None = OWNER
) -> MagicMock:
    context = MagicMock()
    context.application.bot_data = bot_data_for(database, owner=owner)
    context.bot.send_message = AsyncMock(side_effect=send_error)
    return context


async def weeks(database: Database) -> list[dt.date]:
    async with database.session() as db:
        return list((await db.execute(select(WeeklySummary.week_start))).scalars())


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock(utc(2026, 11, 23, 9, 30))
    monkeypatch.setattr(job, "_now", fake)
    return fake


class TestTheJob:
    async def test_sent_once_a_week_to_the_owner_as_plain_text(
        self, database: Database, clock: FakeClock
    ) -> None:
        await seed(database)
        context = context_for(database)

        await job.send_weekly_summary(context)
        await job.send_weekly_summary(context)

        context.bot.send_message.assert_awaited_once()
        sent = context.bot.send_message.await_args.kwargs
        assert sent["chat_id"] == OWNER
        assert sent["text"].startswith("Weekly summary: ")
        assert "parse_mode" not in sent
        assert await weeks(database) == [MONDAY]

    async def test_not_before_monday_at_nine(self, database: Database, clock: FakeClock) -> None:
        clock.now = utc(2026, 11, 23, 8, 59)
        context = context_for(database)

        await job.send_weekly_summary(context)

        context.bot.send_message.assert_not_awaited()
        assert await weeks(database) == []

    async def test_a_restart_reads_the_record(self, database: Database, clock: FakeClock) -> None:
        await job.send_weekly_summary(context_for(database))
        clock.now = utc(2026, 11, 26, 10)

        again = context_for(database)
        await job.send_weekly_summary(again)

        again.bot.send_message.assert_not_awaited()

    async def test_next_week_is_sent_again(self, database: Database, clock: FakeClock) -> None:
        await job.send_weekly_summary(context_for(database))
        clock.now = utc(2026, 11, 30, 9, 5)

        await job.send_weekly_summary(context_for(database))

        assert await weeks(database) == [MONDAY, dt.date(2026, 11, 30)]

    async def test_a_zone_ahead_of_utc_sends_once_across_the_utc_sunday(
        self, database: Database, clock: FakeClock
    ) -> None:
        """Auckland's Monday 09:00 is Sunday 20:00 UTC: two passes, one send.

        The week checked and the week recorded must both be the local Monday.
        Keyed by the UTC one instead, the record would never be found until
        UTC reached Monday, and every pass in between would send again.
        """
        clock.now = utc(2026, 11, 22, 20, 30)
        first = context_for(database)
        first.application.bot_data[reminders_handler.ZONE_KEY] = "Pacific/Auckland"
        await job.send_weekly_summary(first)
        clock.now = utc(2026, 11, 22, 21, 30)
        second = context_for(database)
        second.application.bot_data[reminders_handler.ZONE_KEY] = "Pacific/Auckland"
        await job.send_weekly_summary(second)

        first.bot.send_message.assert_awaited_once()
        second.bot.send_message.assert_not_awaited()
        assert await weeks(database) == [MONDAY]

    async def test_nothing_without_an_owner(self, database: Database, clock: FakeClock) -> None:
        context = context_for(database, owner=None)

        await job.send_weekly_summary(context)

        context.bot.send_message.assert_not_awaited()

    @pytest.mark.parametrize(
        "error", [BadRequest("Chat not found"), Forbidden("bot can't initiate conversation")]
    )
    async def test_a_chat_telegram_refuses_is_recorded_not_retried(
        self, database: Database, clock: FakeClock, error: Exception
    ) -> None:
        """BadRequest is a NetworkError in python-telegram-bot: caught first."""
        await job.send_weekly_summary(context_for(database, send_error=error))

        assert await weeks(database) == [MONDAY]

    @pytest.mark.parametrize("error", [TimedOut(), RetryAfter(30), ChatMigrated(-1001234)])
    async def test_a_passing_failure_is_left_for_the_next_pass(
        self, database: Database, clock: FakeClock, error: Exception
    ) -> None:
        await job.send_weekly_summary(context_for(database, send_error=error))
        assert await weeks(database) == []

        context = context_for(database)
        await job.send_weekly_summary(context)
        context.bot.send_message.assert_awaited_once()
        assert await weeks(database) == [MONDAY]

    async def test_a_database_failure_never_raises(
        self, database: Database, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def broken(*_: Any, **__: Any) -> Any:
            raise OperationalError("select", {}, Exception("disk I/O error"))

        monkeypatch.setattr(records, "sent", broken)
        context = context_for(database)

        await job.send_weekly_summary(context)

        context.bot.send_message.assert_not_awaited()

    async def test_a_failed_record_never_raises(
        self, database: Database, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def broken(*_: Any, **__: Any) -> Any:
            raise OperationalError("insert", {}, Exception("database is locked"))

        monkeypatch.setattr(records, "record", broken)
        context = context_for(database)

        await job.send_weekly_summary(context)

        context.bot.send_message.assert_awaited_once()


@pytest.fixture
def replied(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    shown: list[tuple[str, dict[str, Any]]] = []

    async def fake_reply(message: Any, text: str, **kwargs: Any) -> Any:
        shown.append((text, kwargs))
        return MagicMock()

    monkeypatch.setattr(job, "reply", fake_reply)
    return shown


def command(*, user: int = OWNER, chat: Chat | None = None) -> Update:
    message = Message(
        message_id=10,
        date=dt.datetime.now(tz=dt.UTC),
        chat=chat or Chat(id=user, type=Chat.PRIVATE),
        from_user=User(id=user, first_name="Owner", is_bot=False),
        text="/report",
    )
    message.set_bot(MagicMock())
    return Update(update_id=1, message=message)


def command_context(database: Database) -> MagicMock:
    context = MagicMock()
    context.application.bot_data = bot_data_for(database)
    return context


class TestReport:
    async def test_the_owner_gets_it_in_a_direct_chat_and_no_week_is_recorded(
        self, database: Database, replied: list[tuple[str, dict[str, Any]]]
    ) -> None:
        await seed(database)

        await job.report(command(), command_context(database))

        assert len(replied) == 1
        text, kwargs = replied[0]
        assert text.startswith("Weekly summary: ")
        assert "Replies: " in text
        assert not kwargs.get("parse_mode")
        assert await weeks(database) == []

    async def test_anyone_else_is_refused(
        self, database: Database, replied: list[tuple[str, dict[str, Any]]]
    ) -> None:
        await job.report(command(user=DIRECT), command_context(database))

        assert replied == [(job.NOT_OWNER, {})]

    async def test_the_owner_in_a_group_is_sent_to_a_direct_chat(
        self, database: Database, replied: list[tuple[str, dict[str, Any]]]
    ) -> None:
        await job.report(
            command(chat=Chat(id=GROUP, type=Chat.SUPERGROUP)), command_context(database)
        )

        assert replied == [(job.DIRECT_ONLY, {})]

    async def test_an_unreadable_database_is_said(
        self,
        database: Database,
        replied: list[tuple[str, dict[str, Any]]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        async def broken(*_: Any, **__: Any) -> Any:
            raise OperationalError("select", {}, Exception("disk I/O error"))

        monkeypatch.setattr(records, "read", broken)

        await job.report(command(), command_context(database))

        assert replied == [(job.UNREADABLE, {})]


class TestTheWiring:
    def test_report_reaches_its_handler(self) -> None:
        routes = wiring.TestUpdatesAreRouted()
        app = bot.build(wiring.make_settings(owner_user_id=OWNER))
        update = routes.message(
            text="/report",
            entities=(MessageEntity(type=MessageEntity.BOT_COMMAND, offset=0, length=7),),
        )
        assert update.message is not None
        update.message.set_bot(MagicMock(username="gptbot"))
        assert routes.claimed_by(app, update) == ["report"]

    def test_the_job_runs_only_when_switched_on_with_an_owner(self) -> None:
        def jobs(**overrides: object) -> list[str]:
            app = bot.build(wiring.make_settings(**overrides))
            assert app.job_queue is not None
            return [scheduled.name or "" for scheduled in app.job_queue.jobs()]

        assert "send_weekly_summary" in jobs(owner_weekly_summary=True, owner_user_id=OWNER)
        assert "send_weekly_summary" not in jobs(owner_user_id=OWNER)
        assert "send_weekly_summary" not in jobs(owner_weekly_summary=True)

    def test_help_lists_it_beside_the_other_owner_commands(self) -> None:
        from gptbot.handlers import commands

        lines = commands.help_text({}, owner=True).splitlines()
        at = next(n for n, line in enumerate(lines) if line.startswith("/report "))
        assert "owner only" in lines[at]
        assert lines[at - 1].startswith("/optin ")

    def test_the_switch_reads_from_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OWNER_WEEKLY_SUMMARY", "true")
        assert wiring.make_settings().owner_weekly_summary is True


async def test_the_table_holds_one_row_a_week(database: Database) -> None:
    async with database.session() as db:
        await records.record(db, MONDAY, NOW)
    async with database.session() as db:
        assert await records.sent(db, MONDAY)
        assert not await records.sent(db, MONDAY + dt.timedelta(days=7))
        assert (await db.execute(select(func.count(WeeklySummary.week_start)))).scalar() == 1
