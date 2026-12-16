"""Kept chatter: storage, opt-outs, and every promise the purge keeps."""

from __future__ import annotations

import datetime as dt
from unittest.mock import MagicMock

from sqlalchemy.exc import OperationalError

from gptbot.chat import chatter as window
from gptbot.db import chatter, preferences
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import monitor as monitor_handlers

NOW = dt.datetime(2026, 9, 22, 12, 0, tzinfo=dt.UTC)


async def keep(
    database: Database,
    text: str = "hi",
    *,
    chat_id: int = -100,
    user_id: int = 7,
    message_id: int = 1,
    at: dt.datetime = NOW,
) -> None:
    async with database.session() as db:
        await chatter.add(
            db,
            chat_id=chat_id,
            user_id=user_id,
            speaker=f"U (id {user_id})",
            text=text,
            telegram_message_id=message_id,
            created_at=at,
        )


async def texts(database: Database, chat_id: int = -100) -> list[str]:
    async with database.session() as db:
        return [row.text for row in await chatter.recent(db, chat_id, limit=1000)]


async def watch(database: Database, chat_id: int = -100) -> None:
    async with database.session() as db:
        await preferences.set_watch(db, chat_id, True)


class TestStorage:
    async def test_recent_is_the_newest_oldest_first(self, database: Database) -> None:
        for i in range(5):
            await keep(database, f"m{i}", message_id=i)

        async with database.session() as db:
            rows = await chatter.recent(db, -100, limit=3)

        assert [row.text for row in rows] == ["m2", "m3", "m4"]

    async def test_an_edit_replaces_the_text_in_place(self, database: Database) -> None:
        await keep(database, "tpyo", message_id=5)

        async with database.session() as db:
            changed = await chatter.edit(db, -100, 5, "typo")

        assert changed == 1
        assert await texts(database) == ["typo"]

    async def test_an_edit_to_nothing_kept_changes_nothing(self, database: Database) -> None:
        async with database.session() as db:
            assert await chatter.edit(db, -100, 5, "x") == 0

    async def test_forgetting_a_person_touches_no_one_else(self, database: Database) -> None:
        await keep(database, "mine", user_id=7)
        await keep(database, "theirs", user_id=9)
        await keep(database, "mine elsewhere", user_id=7, chat_id=-200)

        async with database.session() as db:
            assert await chatter.forget_person(db, -100, 7) == 1

        assert await texts(database) == ["theirs"]
        assert await texts(database, -200) == ["mine elsewhere"]

    async def test_clearing_a_chat_touches_no_other(self, database: Database) -> None:
        await keep(database, "here")
        await keep(database, "there", chat_id=-200)

        async with database.session() as db:
            assert await chatter.clear_chat(db, -100) == 1

        assert await texts(database) == []
        assert await texts(database, -200) == ["there"]


class TestOptOut:
    async def test_out_then_in(self, database: Database) -> None:
        async with database.session() as db:
            assert await chatter.opt_out(db, -100, 7) is True
        async with database.session() as db:
            assert await chatter.opted_out(db, -100, 7) is True
            assert await chatter.opt_out(db, -100, 7) is False
        async with database.session() as db:
            assert await chatter.opt_in(db, -100, 7) is True
        async with database.session() as db:
            assert await chatter.opted_out(db, -100, 7) is False
            assert await chatter.opt_in(db, -100, 7) is False

    async def test_it_is_per_chat(self, database: Database) -> None:
        async with database.session() as db:
            await chatter.opt_out(db, -100, 7)
        async with database.session() as db:
            assert await chatter.opted_out(db, -200, 7) is False


class TestPurge:
    async def purge(self, database: Database, *, keep_rows: int = 500) -> chatter.Purged:
        async with database.session() as db:
            return await chatter.purge(db, before=NOW - dt.timedelta(hours=24), keep_rows=keep_rows)

    async def test_older_than_the_window_goes(self, database: Database) -> None:
        await watch(database)
        await keep(database, "old", at=NOW - dt.timedelta(hours=25), message_id=1)
        await keep(database, "new", at=NOW - dt.timedelta(hours=23), message_id=2)

        purged = await self.purge(database)

        assert purged.aged == 1
        assert await texts(database) == ["new"]

    async def test_past_the_cap_the_oldest_go(self, database: Database) -> None:
        await watch(database)
        await watch(database, -200)
        for i in range(5):
            await keep(database, f"m{i}", message_id=i)
        await keep(database, "other chat", chat_id=-200)

        purged = await self.purge(database, keep_rows=3)

        assert purged.over_cap == 2
        assert await texts(database) == ["m2", "m3", "m4"]
        assert await texts(database, -200) == ["other chat"]

    async def test_a_chat_no_longer_watching_is_emptied(self, database: Database) -> None:
        await keep(database, "left behind")

        purged = await self.purge(database)

        assert purged.unwatched == 1
        assert await texts(database) == []

    async def test_someone_who_opted_out_is_emptied(self, database: Database) -> None:
        await watch(database)
        await keep(database, "mine", user_id=7)
        await keep(database, "theirs", user_id=9)
        async with database.session() as db:
            await chatter.opt_out(db, -100, 7)

        purged = await self.purge(database)

        assert purged.opted_out == 1
        assert await texts(database) == ["theirs"]

    async def test_nothing_to_do(self, database: Database) -> None:
        await watch(database)
        await keep(database)

        assert (await self.purge(database)).total == 0


class TestThePurgeJob:
    async def test_it_deletes_past_the_window(self, database: Database) -> None:
        await watch(database)
        now = dt.datetime.now(tz=dt.UTC)
        await keep(database, "old", at=now - window.KEEP_FOR - dt.timedelta(minutes=1))
        await keep(database, "new", at=now, message_id=2)
        context = MagicMock()
        context.application.bot_data = {chat_handler.DB_KEY: database}

        await monitor_handlers.purge_chatter(context)

        assert await texts(database) == ["new"]

    async def test_a_failing_purge_is_logged_not_raised(self) -> None:
        """Raised, the error handler would have nothing to answer; logged, it is seen."""
        database = MagicMock(spec=Database)
        database.session = MagicMock(side_effect=OperationalError("stmt", {}, Exception("locked")))
        context = MagicMock()
        context.application.bot_data = {chat_handler.DB_KEY: database}

        await monitor_handlers.purge_chatter(context)
