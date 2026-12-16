"""Counting group traffic: the lull rule, and which messages are counted at all."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.exc import OperationalError
from telegram import Chat, Message, MessageEntity, Update, User

from gptbot import bot
from gptbot.core.traffic import CLOSE_MARGIN, LULL_QUIET, Counts, TrafficCounter
from gptbot.db import traffic
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands

START = dt.datetime(2026, 9, 22, 12, 0, tzinfo=dt.UTC)
DAY = START.date()


def at(seconds: float) -> dt.datetime:
    return START + dt.timedelta(seconds=seconds)


def burst(counter: TrafficCounter, start: float, n: int, *, chat_id: int = -100) -> float:
    """`n` messages ten seconds apart from `start`. Returns when the last was sent."""
    for i in range(n):
        counter.count(chat_id, 10, at(start + 10 * i))
    return start + 10 * (n - 1)


class TestTheLullRule:
    def test_five_messages_then_quiet_is_one_lull(self) -> None:
        counter = TrafficCounter()
        last = burst(counter, 0, 5)

        counter.count(-100, 10, at(last + 90))

        assert counter.drain()[(-100, DAY)] == Counts(messages=6, characters=60, lulls=1)

    def test_four_are_not_enough(self) -> None:
        counter = TrafficCounter()
        last = burst(counter, 0, 4)

        counter.count(-100, 10, at(last + 600))

        assert counter.drain()[(-100, DAY)].lulls == 0

    def test_the_count_carries_across_a_short_run(self) -> None:
        """3, quiet, 3, quiet is one lull, as it would be one unprompted-reply check."""
        counter = TrafficCounter()
        last = burst(counter, 0, 3)
        last = burst(counter, last + 120, 3)

        counter.count(-100, 10, at(last + 120))

        assert counter.drain()[(-100, DAY)].lulls == 1

    def test_eighty_nine_seconds_is_not_quiet(self) -> None:
        counter = TrafficCounter()
        last = burst(counter, 0, 5)

        counter.count(-100, 10, at(last + 89))

        assert counter.drain()[(-100, DAY)].lulls == 0

    def test_chats_are_counted_apart(self) -> None:
        counter = TrafficCounter()
        burst(counter, 0, 5, chat_id=-100)
        last = burst(counter, 0, 1, chat_id=-200)

        counter.count(-200, 10, at(last + 600))

        drained = counter.drain()
        assert drained[(-100, DAY)].lulls == 0
        assert drained[(-200, DAY)].lulls == 0


class TestClosingOnTheClock:
    def test_a_quiet_run_is_closed_once_past_the_margin(self) -> None:
        counter = TrafficCounter()
        last = burst(counter, 0, 5)

        counter.close_quiet(at(last) + LULL_QUIET + CLOSE_MARGIN)

        assert counter.drain()[(-100, DAY)].lulls == 1

    def test_not_before_the_margin(self) -> None:
        """Messages queued behind a slow reply could still be on their way."""
        counter = TrafficCounter()
        last = burst(counter, 0, 5)

        counter.close_quiet(at(last) + LULL_QUIET + CLOSE_MARGIN - dt.timedelta(seconds=1))

        assert counter.drain()[(-100, DAY)].lulls == 0

    def test_a_closed_lull_is_not_counted_again_by_the_next_message(self) -> None:
        counter = TrafficCounter()
        last = burst(counter, 0, 5)
        counter.close_quiet(at(last) + LULL_QUIET + CLOSE_MARGIN)

        counter.count(-100, 10, at(last + 3600))

        assert counter.drain()[(-100, DAY)].lulls == 1

    def test_a_short_run_still_carries_after_closing(self) -> None:
        counter = TrafficCounter()
        last = burst(counter, 0, 3)
        counter.close_quiet(at(last) + LULL_QUIET + CLOSE_MARGIN)
        last = burst(counter, last + 3600, 2)

        counter.count(-100, 10, at(last + 600))

        assert counter.drain()[(-100, DAY)].lulls == 1

    def test_at_shutdown_the_margin_is_zero(self) -> None:
        counter = TrafficCounter()
        last = burst(counter, 0, 5)

        counter.close_quiet(at(last) + LULL_QUIET, margin=dt.timedelta(0))

        assert counter.drain()[(-100, DAY)].lulls == 1


class TestDays:
    def test_a_lull_lands_on_the_day_the_quiet_began_to_count(self) -> None:
        counter = TrafficCounter()
        evening = dt.datetime(2026, 9, 22, 23, 58, 0, tzinfo=dt.UTC)
        for i in range(5):
            counter.count(-100, 1, evening + dt.timedelta(seconds=10 * i))

        counter.count(-100, 1, evening + dt.timedelta(hours=9))

        drained = counter.drain()
        assert drained[(-100, dt.date(2026, 9, 22))] == Counts(messages=5, characters=5, lulls=0)
        assert drained[(-100, dt.date(2026, 9, 23))] == Counts(messages=1, characters=1, lulls=1)

    def test_a_non_utc_timestamp_is_counted_on_its_utc_day(self) -> None:
        counter = TrafficCounter()
        # 01:00 on the 23rd at UTC+2 is 23:00 on the 22nd in UTC.
        counter.count(
            -100, 1, dt.datetime(2026, 9, 23, 1, tzinfo=dt.timezone(dt.timedelta(hours=2)))
        )

        assert list(counter.drain()) == [(-100, dt.date(2026, 9, 22))]


class TestDrainAndRestore:
    def test_drain_empties(self) -> None:
        counter = TrafficCounter()
        burst(counter, 0, 2)

        assert counter.drain()
        assert counter.drain() == {}

    def test_restore_puts_counts_back_to_be_written_again(self) -> None:
        counter = TrafficCounter()
        burst(counter, 0, 2)
        drained = counter.drain()
        burst(counter, 100, 1)

        counter.restore(drained)

        assert counter.drain()[(-100, DAY)] == Counts(messages=3, characters=30, lulls=0)


HUMAN = User(id=7, first_name="H", is_bot=False)


def group_message(
    text: str = "chatter",
    *,
    chat_id: int = -100,
    chat_type: str = Chat.SUPERGROUP,
    user: User | None = HUMAN,
    entities: tuple[MessageEntity, ...] = (),
) -> Update:
    message = Message(
        message_id=2,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=chat_type),
        from_user=user,
        text=text,
        entities=entities,
    )
    return Update(update_id=1, message=message)


def context_for(counter: TrafficCounter, allowed: frozenset[int] = frozenset({-100})) -> Any:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.application.bot_data = {
        chat_handler.TRAFFIC_KEY: counter,
        chat_handler.ALLOWED_CHATS_KEY: allowed,
    }
    return context


def counted(counter: TrafficCounter) -> int:
    return sum(counts.messages for counts in counter.drain().values())


class TestWhatIsCounted:
    async def test_an_unaddressed_message_in_an_allowlisted_group(self) -> None:
        counter = TrafficCounter()

        await chat_handler.respond(group_message("hello all"), context_for(counter))

        assert list(counter.drain().values()) == [Counts(messages=1, characters=9, lulls=0)]

    async def test_not_in_a_group_reached_only_through_an_allowlisted_member(self) -> None:
        """The guard passes an allowlisted user anywhere; the rest of that group
        agreed to nothing."""
        counter = TrafficCounter()

        await chat_handler.respond(group_message(chat_id=-200), context_for(counter))

        assert counted(counter) == 0

    async def test_not_a_message_addressed_to_the_bot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        counter = TrafficCounter()
        # Stop the addressed turn before it reaches anything that needs a chain.
        monkeypatch.setattr(chat_handler, "throttled", _refuse)
        text = "@gptbot hi"
        update = group_message(
            text, entities=(MessageEntity(type=MessageEntity.MENTION, offset=0, length=7),)
        )

        await chat_handler.respond(update, context_for(counter))

        assert counted(counter) == 0

    async def test_not_a_bot_account(self) -> None:
        """An anonymous admin or a linked channel has no person behind it to count."""
        counter = TrafficCounter()
        anonymous = User(id=1087968824, first_name="Group", is_bot=True)

        await chat_handler.respond(group_message(user=anonymous), context_for(counter))

        assert counted(counter) == 0

    async def test_not_a_direct_chat(self, monkeypatch: pytest.MonkeyPatch) -> None:
        counter = TrafficCounter()
        monkeypatch.setattr(chat_handler, "throttled", _refuse)

        await chat_handler.respond(
            group_message(chat_id=7, chat_type=Chat.PRIVATE),
            context_for(counter, frozenset({7})),
        )

        assert counted(counter) == 0


async def _refuse(message: Message, bot_data: dict[str, Any]) -> bool:
    return True


class TestStorage:
    async def test_a_day_is_added_to_not_replaced(self, database: Database) -> None:
        async with database.session() as db:
            await traffic.add(db, chat_id=-100, day=DAY, messages=3, characters=30, lulls=1)
        async with database.session() as db:
            await traffic.add(db, chat_id=-100, day=DAY, messages=2, characters=5, lulls=0)
        async with database.session() as db:
            days = await traffic.by_day(db, since=DAY, chat_id=-100)

        assert days == {DAY: traffic.DayTraffic(messages=5, characters=35, lulls=1)}

    async def test_one_chat_or_every_chat(self, database: Database) -> None:
        async with database.session() as db:
            await traffic.add(db, chat_id=-100, day=DAY, messages=3, characters=30, lulls=1)
            await traffic.add(db, chat_id=-200, day=DAY, messages=4, characters=40, lulls=2)
            await traffic.add(
                db, chat_id=-100, day=DAY - dt.timedelta(days=9), messages=9, characters=9, lulls=9
            )
        async with database.session() as db:
            one = await traffic.by_day(db, since=DAY - dt.timedelta(days=6), chat_id=-200)
            every = await traffic.by_day(db, since=DAY - dt.timedelta(days=6))

        assert one == {DAY: traffic.DayTraffic(messages=4, characters=40, lulls=2)}
        assert every == {DAY: traffic.DayTraffic(messages=7, characters=70, lulls=3)}


class TestFlush:
    def bot_data(self, counter: TrafficCounter, database: Any) -> dict[str, Any]:
        return {chat_handler.TRAFFIC_KEY: counter, chat_handler.DB_KEY: database}

    async def test_counts_are_written_and_the_counter_emptied(self, database: Database) -> None:
        counter = TrafficCounter()
        burst(counter, 0, 3)

        await bot._write_traffic(self.bot_data(counter, database), margin=CLOSE_MARGIN)  # noqa: SLF001

        async with database.session() as db:
            days = await traffic.by_day(db, since=DAY, chat_id=-100)
        assert days == {DAY: traffic.DayTraffic(messages=3, characters=30, lulls=0)}
        assert counter.drain() == {}

    async def test_the_job_closes_a_quiet_run_before_writing(self, database: Database) -> None:
        """The run's last message was long ago, so the lull must not wait for another."""
        counter = TrafficCounter()
        long_ago = dt.datetime.now(tz=dt.UTC) - dt.timedelta(hours=1)
        for i in range(5):
            counter.count(-100, 1, long_ago + dt.timedelta(seconds=i))
        context = MagicMock()
        context.application.bot_data = self.bot_data(counter, database)

        await bot._flush_traffic(context)  # noqa: SLF001

        async with database.session() as db:
            days = await traffic.by_day(db, since=long_ago.date())
        assert sum(day.lulls for day in days.values()) == 1

    async def test_a_failed_write_keeps_the_counts_for_next_time(self) -> None:
        counter = TrafficCounter()
        burst(counter, 0, 3)
        database = MagicMock(spec=Database)
        database.session = MagicMock(side_effect=OperationalError("stmt", {}, Exception("locked")))

        await bot._write_traffic(self.bot_data(counter, database), margin=CLOSE_MARGIN)  # noqa: SLF001

        assert counter.drain()[(-100, DAY)] == Counts(messages=3, characters=30, lulls=0)

    async def test_nothing_counted_writes_nothing(self, database: Database) -> None:
        await bot._write_traffic(self.bot_data(TrafficCounter(), database), margin=CLOSE_MARGIN)  # noqa: SLF001

        async with database.session() as db:
            assert await traffic.by_day(db, since=DAY - dt.timedelta(days=365)) == {}


OWNER = 111


def stats_command(*, chat_id: int, chat_type: str, user_id: int) -> Update:
    message = Message(
        message_id=3,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=chat_type),
        from_user=User(id=user_id, first_name="O", is_bot=False),
        text="/stats",
    )
    return Update(update_id=1, message=message)


def stats_context(database: Database) -> Any:
    context = MagicMock()
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.OWNER_KEY: OWNER,
        chat_handler.BUDGET_USD_KEY: 60.0,
    }
    return context


class TestTheOwnersView:
    @pytest.fixture
    def reply(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        mock = AsyncMock()
        monkeypatch.setattr(Message, "reply_text", mock)
        return mock

    async def seed(self, database: Database) -> dt.date:
        today = dt.datetime.now(tz=dt.UTC).date()
        async with database.session() as db:
            await traffic.add(db, chat_id=-100, day=today, messages=143, characters=5210, lulls=9)
            await traffic.add(db, chat_id=-200, day=today, messages=7, characters=90, lulls=1)
        return today

    async def test_in_a_group_the_owner_sees_that_group_only(
        self, database: Database, reply: AsyncMock
    ) -> None:
        today = await self.seed(database)

        await commands.stats(
            stats_command(chat_id=-100, chat_type=Chat.SUPERGROUP, user_id=OWNER),
            stats_context(database),
        )

        text = reply.await_args.args[0]
        assert commands.NO_REPLIES in text
        assert f"{today:%a %d %b}: 143 messages, 5,210 characters, 9 lulls" in text
        assert "every group" not in text

    async def test_in_a_direct_chat_every_group_is_summed_and_none_is_named(
        self, database: Database, reply: AsyncMock
    ) -> None:
        today = await self.seed(database)

        await commands.stats(
            stats_command(chat_id=OWNER, chat_type=Chat.PRIVATE, user_id=OWNER),
            stats_context(database),
        )

        text = reply.await_args.args[0]
        assert "every group" in text
        assert f"{today:%a %d %b}: 150 messages, 5,300 characters, 10 lulls" in text
        assert "-100" not in text and "-200" not in text

    async def test_a_week_is_shown_with_empty_days(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await self.seed(database)

        await commands.stats(
            stats_command(chat_id=-100, chat_type=Chat.SUPERGROUP, user_id=OWNER),
            stats_context(database),
        )

        text = reply.await_args.args[0]
        day_lines = [line for line in text.split("\n") if line[:3] in DAY_NAMES]
        assert len(day_lines) == commands.TRAFFIC_DAYS
        assert sum(line.endswith(": none") for line in day_lines) == commands.TRAFFIC_DAYS - 1

    async def test_nobody_else_sees_traffic(self, database: Database, reply: AsyncMock) -> None:
        """It describes how much a group talks among itself."""
        await self.seed(database)

        await commands.stats(
            stats_command(chat_id=-100, chat_type=Chat.SUPERGROUP, user_id=999),
            stats_context(database),
        )

        assert reply.await_args.args[0] == commands.NO_REPLIES


DAY_NAMES = {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}
