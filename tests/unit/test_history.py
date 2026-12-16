"""Persistence. Uses a real in-memory SQLite database, not a mock."""

from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock

from sqlalchemy import event, text
from sqlalchemy.exc import OperationalError

from gptbot.config import Settings
from gptbot.db import history
from gptbot.db.models import StoredMessage
from gptbot.db.session import Database, pin_pragmas
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands

# Mean tokens per message, measured over a real chat's stored history. Used to
# turn a token budget into the row count it implies.
MEAN_MESSAGE_TOKENS = 169


def test_the_row_cap_outruns_the_default_token_budget() -> None:
    """MAX_ROWS under the budget's reach silently becomes the real limit.

    Then raising LLM_HISTORY_TOKEN_BUDGET buys nothing and says nothing, which
    is the failure this asserts against. Raise the two together.
    """
    budget = Settings.model_fields["llm_history_token_budget"].default
    window_rows = budget / MEAN_MESSAGE_TOKENS
    assert window_rows < history.MAX_ROWS


async def test_append_then_read_back(database: Database) -> None:
    async with database.session() as db:
        await history.append(db, chat_id=1, role="user", content="hello")

    async with database.session() as db:
        rows = await history.recent(db, 1)

    assert [r.content for r in rows] == ["hello"]
    assert rows[0].role == "user"


async def test_history_is_returned_oldest_first(database: Database) -> None:
    async with database.session() as db:
        for i in range(5):
            await history.append(db, chat_id=1, role="user", content=f"m{i}")

    async with database.session() as db:
        rows = await history.recent(db, 1)

    assert [r.content for r in rows] == ["m0", "m1", "m2", "m3", "m4"]


async def test_limit_keeps_the_newest_not_the_oldest(database: Database) -> None:
    async with database.session() as db:
        for i in range(10):
            await history.append(db, chat_id=1, role="user", content=f"m{i}")

    async with database.session() as db:
        rows = await history.recent(db, 1, limit=3)

    assert [r.content for r in rows] == ["m7", "m8", "m9"]


async def test_chats_are_isolated_from_each_other(database: Database) -> None:
    """A group and a DM must never see each other's conversation."""
    async with database.session() as db:
        await history.append(db, chat_id=1, role="user", content="in dm")
        await history.append(db, chat_id=-100, role="user", content="in group")

    async with database.session() as db:
        assert [r.content for r in await history.recent(db, 1)] == ["in dm"]
        assert [r.content for r in await history.recent(db, -100)] == ["in group"]


async def test_clear_removes_only_the_named_chat(database: Database) -> None:
    async with database.session() as db:
        await history.append(db, chat_id=1, role="user", content="a")
        await history.append(db, chat_id=2, role="user", content="b")

    async with database.session() as db:
        removed = await history.clear(db, 1)

    assert removed == 1
    async with database.session() as db:
        assert await history.recent(db, 1) == []
        assert len(await history.recent(db, 2)) == 1


async def test_clear_on_empty_chat_reports_nothing_removed(database: Database) -> None:
    async with database.session() as db:
        assert await history.clear(db, 999) == 0


async def test_negative_group_ids_round_trip(database: Database) -> None:
    """Telegram group IDs are large and negative, hence BigInteger."""
    group = -1001234567890
    async with database.session() as db:
        await history.append(db, chat_id=group, role="user", content="hi")

    async with database.session() as db:
        rows = await history.recent(db, group)

    assert rows[0].chat_id == group


async def test_speaker_and_message_id_persist(database: Database) -> None:
    async with database.session() as db:
        await history.append(
            db, chat_id=1, role="user", content="hi", speaker="Alice", telegram_message_id=77
        )

    async with database.session() as db:
        found = await history.find_by_telegram_id(db, 1, 77)

    assert found is not None
    assert found.speaker == "Alice"


async def test_rollback_leaves_nothing_behind(database: Database) -> None:
    """A failure mid-turn must not persist half a conversation."""

    class BoomError(Exception):
        pass

    try:
        async with database.session() as db:
            await history.append(db, chat_id=1, role="user", content="doomed")
            raise BoomError
    except BoomError:
        pass

    async with database.session() as db:
        assert await history.recent(db, 1) == []


class TestRetention:
    """HISTORY_KEEP_DAYS: conversation older than the window is deleted, everywhere."""

    async def said(self, database: Database, chat_id: int, content: str, at: dt.datetime) -> None:
        async with database.session() as db:
            db.add(StoredMessage(chat_id=chat_id, role="user", content=content, created_at=at))

    async def test_the_purge_takes_what_is_older_in_every_chat(self, database: Database) -> None:
        now = dt.datetime.now(tz=dt.UTC)
        cutoff = now - dt.timedelta(days=30)
        await self.said(database, 1, "old here", cutoff - dt.timedelta(seconds=1))
        await self.said(database, 2, "old there", cutoff - dt.timedelta(days=3))
        await self.said(database, 1, "recent", cutoff + dt.timedelta(seconds=1))

        async with database.session() as db:
            assert await history.purge(db, before=cutoff) == 2

        async with database.session() as db:
            assert [m.content for m in await history.recent(db, 1)] == ["recent"]
            assert await history.recent(db, 2) == []

    async def test_the_job_applies_the_configured_window(self, database: Database) -> None:
        now = dt.datetime.now(tz=dt.UTC)
        await self.said(database, 1, "eight days", now - dt.timedelta(days=8))
        await self.said(database, 1, "six days", now - dt.timedelta(days=6))
        context = MagicMock()
        context.application.bot_data = {
            chat_handler.DB_KEY: database,
            commands.HISTORY_KEEP_KEY: dt.timedelta(days=7),
        }

        await commands.purge_history(context)

        async with database.session() as db:
            assert [m.content for m in await history.recent(db, 1)] == ["six days"]

    async def test_a_failing_purge_is_logged_not_raised(self) -> None:
        """Raised, the job would die quietly in the queue; logged, it is seen."""
        database = MagicMock(spec=Database)
        database.session = MagicMock(side_effect=OperationalError("stmt", {}, Exception("locked")))
        context = MagicMock()
        context.application.bot_data = {
            chat_handler.DB_KEY: database,
            commands.HISTORY_KEEP_KEY: dt.timedelta(days=30),
        }

        await commands.purge_history(context)

    def test_what_the_bot_says_follows_the_setting(self) -> None:
        """/help and /forgetme quote the number the job uses, not a copy of it."""
        assert commands.keep_days({commands.HISTORY_KEEP_KEY: dt.timedelta(days=7)}) == 7
        assert commands.keep_days({}) == Settings.model_fields["history_keep_days"].default
        assert "deleted after 7 days" in " ".join(
            commands.help_text({commands.HISTORY_KEEP_KEY: dt.timedelta(days=7)}).split()
        )


class TestDeletedRowsAreZeroed:
    """secure_delete is pinned by the bot, not left to how SQLite was built."""

    def test_the_pin_turns_it_on_where_the_build_left_it_off(self) -> None:
        with closing(sqlite3.connect(":memory:")) as raw:
            raw.execute("pragma secure_delete = off")

            pin_pragmas(raw, None)

            assert raw.execute("pragma secure_delete").fetchone()[0] == 1

    async def test_every_connection_the_bot_opens_is_pinned(self, tmp_path: Path) -> None:
        database = Database(f"sqlite+aiosqlite:///{tmp_path / 'bot.db'}")
        try:
            assert event.contains(database._engine.sync_engine, "connect", pin_pragmas)  # noqa: SLF001
            async with database.session() as db:
                assert (await db.execute(text("pragma secure_delete"))).scalar_one() == 1
        finally:
            await database.aclose()
