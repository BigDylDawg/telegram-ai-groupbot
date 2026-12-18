"""A group upgraded to a supergroup keeps its bot (PROJECT_PLAN.md 5.19)."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from telegram import Chat, Message, Update, User
from telegram.error import Forbidden, RetryAfter

from gptbot import bot
from gptbot.auth import follow_moves
from gptbot.config import Settings
from gptbot.core.traffic import TrafficCounter
from gptbot.db import chat_moves, recall
from gptbot.db.models import (
    Announcement,
    ArchivedMessage,
    ArchiveForgotten,
    Birthday,
    ChatMigration,
    ChatOptOut,
    ChatPreference,
    Chatter,
    ChatTraffic,
    CreditNotice,
    DailyNote,
    Memory,
    Quote,
    Reminder,
    Rsvp,
    RsvpAnswer,
    SavedPersona,
    StoredMessage,
    UsageRecord,
    WorkspaceFile,
)
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import supergroup
from tests.unit import test_bot_wiring as wiring
from tests.unit.test_model_names import RecordingLog

OLD, NEW, ELSEWHERE = -100, -1001234, -300
OWNER = 555
NOW = dt.datetime(2026, 11, 25, 12, 0, tzinfo=dt.UTC)


def settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {"allowed_chat_ids": {OLD}, "owner_user_id": OWNER}
    base.update(overrides)
    return wiring.make_settings(**base)


async def seed(database: Database, chat_id: int) -> None:
    """One row of every per-chat table for `chat_id`, Telegram message IDs included."""
    asked = Rsvp(chat_id=chat_id, title="Dinner", telegram_message_id=44)
    async with database.session() as db:
        db.add_all(
            [
                StoredMessage(
                    chat_id=chat_id,
                    role="user",
                    content="T (id 7): pineapple pizza tonight",
                    speaker="T (id 7)",
                    telegram_message_id=41,
                ),
                StoredMessage(chat_id=chat_id, role="assistant", content="Pineapple it is."),
                UsageRecord(chat_id=chat_id, model="m", kind="reply"),
                ChatPreference(chat_id=chat_id, web_search=False),
                CreditNotice(chat_id=chat_id, kind="warn", cycle_start=NOW),
                Reminder(
                    chat_id=chat_id,
                    user_id=7,
                    name="T",
                    text="call",
                    due_at=NOW + dt.timedelta(days=1),
                    telegram_message_id=41,
                ),
                Memory(chat_id=chat_id, user_id=7, name="T", text="likes pineapple"),
                ChatTraffic(chat_id=chat_id, day=NOW.date(), messages=3),
                Chatter(
                    chat_id=chat_id,
                    user_id=9,
                    speaker="A (id 9)",
                    text="see you",
                    telegram_message_id=42,
                    created_at=NOW,
                ),
                ChatOptOut(chat_id=chat_id, user_id=11),
                DailyNote(chat_id=chat_id, day=NOW.date(), text="- Pizza plans"),
                Quote(
                    chat_id=chat_id,
                    speaker_id=9,
                    name="A",
                    text="never again",
                    telegram_message_id=43,
                    said_at=NOW,
                ),
                # Its message stays in the old chat: the ID is cleared.
                asked,
                Birthday(chat_id=chat_id, user_id=7, name="T", month=3, day=14),
                Announcement(chat_id=chat_id, version="2026.11.30.3"),
                # Its message ID belongs to the old chat too, so it is cleared.
                ArchivedMessage(
                    chat_id=chat_id,
                    user_id=9,
                    speaker="A (id 9)",
                    text="the pineapple years",
                    telegram_message_id=12,
                    sent_at=NOW,
                ),
                ArchiveForgotten(chat_id=chat_id, user_id=11, forgotten_at=NOW),
                WorkspaceFile(
                    chat_id=chat_id,
                    user_id=7,
                    container_id="container_1",
                    name="scores.xlsx",
                    telegram_message_id=43,
                ),
                SavedPersona(chat_id=chat_id, user_id=7, name="Kite", card="k", text="kites"),
            ]
        )
        await db.flush()
        db.add(RsvpAnswer(rsvp_id=asked.id, user_id=9, chat_id=chat_id, name="A", choice="in"))


async def rows_of(database: Database, model: type[Any], chat_id: int) -> list[Any]:
    async with database.session() as db:
        result = await db.execute(select(model).where(model.chat_id == chat_id))
        return list(result.scalars().all())


PER_CHAT = (
    StoredMessage,
    UsageRecord,
    ChatPreference,
    CreditNotice,
    Reminder,
    Memory,
    ChatTraffic,
    Chatter,
    ChatOptOut,
    DailyNote,
    Quote,
    Rsvp,
    RsvpAnswer,
    Birthday,
    Announcement,
    WorkspaceFile,
    ArchivedMessage,
    ArchiveForgotten,
    SavedPersona,
)


class TestTheTables:
    def test_every_table_keyed_by_chat_moves(self) -> None:
        """A table added with a chat_id fails here until its message IDs are looked at.

        It moves either way (the list is read from the models). What has to be
        decided by hand is whether it holds a Telegram message ID, which does
        not carry over to the supergroup (db/chat_moves.py).
        """
        assert {table.name for table in chat_moves.per_chat_tables()} == {
            model.__tablename__ for model in PER_CHAT
        }


class TestTheMove:
    async def test_every_row_moves_and_another_chats_stays(self, database: Database) -> None:
        await seed(database, OLD)
        await seed(database, ELSEWHERE)

        async with database.session() as db:
            moved = await chat_moves.move(db, OLD, NEW)

        assert moved is not None
        assert moved.dropped == {}
        assert set(moved.rows) == {model.__tablename__ for model in PER_CHAT}
        for model in PER_CHAT:
            assert await rows_of(database, model, OLD) == [], model.__tablename__
            assert len(await rows_of(database, model, NEW)) >= 1, model.__tablename__
            assert len(await rows_of(database, model, ELSEWHERE)) >= 1, model.__tablename__

    async def test_messages_keep_their_ids_and_stay_findable(self, database: Database) -> None:
        await seed(database, OLD)
        before = [row.id for row in await rows_of(database, StoredMessage, OLD)]

        async with database.session() as db:
            await chat_moves.move(db, OLD, NEW)
        async with database.session() as db:
            found = await recall.search(db, NEW, ["pineapple", "pizza"])
            lost = await recall.search(db, OLD, ["pineapple", "pizza"])

        assert [row.id for row in await rows_of(database, StoredMessage, NEW)] == before
        assert found and not lost

    async def test_old_telegram_message_ids_never_point_into_the_supergroup(
        self, database: Database
    ) -> None:
        """The supergroup numbers its messages afresh: an old ID names some other message."""
        await seed(database, OLD)

        async with database.session() as db:
            await chat_moves.move(db, OLD, NEW)

        assert {row.telegram_message_id for row in await rows_of(database, StoredMessage, NEW)} == {
            None
        }
        assert [row.telegram_message_id for row in await rows_of(database, Reminder, NEW)] == [None]
        assert [row.telegram_message_id for row in await rows_of(database, Quote, NEW)] == [None]
        assert [row.telegram_message_id for row in await rows_of(database, Rsvp, NEW)] == [None]
        files = await rows_of(database, WorkspaceFile, NEW)
        assert [row.telegram_message_id for row in files] == [None]
        # Required for kept messages, so negated: never a supergroup message's, and older.
        assert [row.telegram_message_id for row in await rows_of(database, Chatter, NEW)] == [-42]

    async def test_a_key_the_supergroup_already_holds_wins(self, database: Database) -> None:
        await seed(database, OLD)
        async with database.session() as db:
            db.add(ChatPreference(chat_id=NEW, web_search=True))
            db.add(ChatOptOut(chat_id=NEW, user_id=11))
            db.add(ChatOptOut(chat_id=NEW, user_id=12))

        async with database.session() as db:
            moved = await chat_moves.move(db, OLD, NEW)

        assert moved is not None
        assert moved.dropped == {"chat_preferences": 1, "chat_optouts": 1}
        [preference] = await rows_of(database, ChatPreference, NEW)
        assert preference.web_search is True
        assert {row.user_id for row in await rows_of(database, ChatOptOut, NEW)} == {11, 12}
        assert await rows_of(database, ChatPreference, OLD) == []

    async def test_the_second_announcement_changes_nothing(self, database: Database) -> None:
        await seed(database, OLD)
        async with database.session() as db:
            assert await chat_moves.move(db, OLD, NEW) is not None
        await seed(database, OLD)

        async with database.session() as db:
            assert await chat_moves.move(db, OLD, NEW) is None
            assert await chat_moves.recorded(db) == [(OLD, NEW)]

        assert len(await rows_of(database, Memory, OLD)) == 1

    async def test_the_index_is_scrubbed_after(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        scrubbed = AsyncMock()
        monkeypatch.setattr(chat_moves.recall, "scrub", scrubbed)

        async with database.session() as db:
            await chat_moves.move(db, OLD, NEW)

        scrubbed.assert_awaited_once()

    async def test_a_failure_part_way_moves_nothing(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One transaction: a move that fails at its last step leaves every row where it was.

        Half a move would split a chat's history across two IDs with no record
        to say so, and the second announcement would then move only the rest.
        """
        await seed(database, OLD)
        monkeypatch.setattr(
            chat_moves.recall,
            "scrub",
            AsyncMock(side_effect=OperationalError("x", None, Exception())),
        )

        with pytest.raises(OperationalError):
            async with database.session() as db:
                await chat_moves.move(db, OLD, NEW)

        for model in PER_CHAT:
            assert len(await rows_of(database, model, OLD)) >= 1, model.__tablename__
            assert await rows_of(database, model, NEW) == [], model.__tablename__
        stored = await rows_of(database, StoredMessage, OLD)
        assert 41 in {row.telegram_message_id for row in stored}
        async with database.session() as db:
            assert await chat_moves.recorded(db) == []


class TestTheAllowlist:
    def test_the_new_id_is_allowed_when_the_old_one_is(self) -> None:
        listed = settings()
        assert follow_moves(listed, [(OLD, NEW)]) == [NEW]
        assert NEW in listed.allowed_chat_ids

    def test_never_for_a_group_nobody_allowed(self) -> None:
        listed = settings()
        assert follow_moves(listed, [(ELSEWHERE, NEW)]) == []
        assert NEW not in listed.allowed_chat_ids

    def test_the_group_features_lose_the_dead_id(self) -> None:
        bot_data: dict[str, Any] = {supergroup.SETTINGS_KEY: settings()}
        assert supergroup.follow(bot_data, [(OLD, NEW)]) == {OLD}
        assert bot_data[chat_handler.ALLOWED_CHATS_KEY] == frozenset({NEW})

    def test_an_earlier_moves_dead_id_never_comes_back(self) -> None:
        """Two groups upgraded in one process: neither old ID returns with the second."""
        other_old, other_new = -400, -1004321
        listed = settings(allowed_chat_ids={OLD, other_old})
        bot_data: dict[str, Any] = {
            supergroup.SETTINGS_KEY: listed,
            chat_handler.ALLOWED_CHATS_KEY: frozenset(listed.allowed_chat_ids),
        }

        supergroup.follow(bot_data, [(OLD, NEW)])
        supergroup.follow(bot_data, [(other_old, other_new)])

        assert bot_data[chat_handler.ALLOWED_CHATS_KEY] == frozenset({NEW, other_new})

    async def test_recorded_moves_are_followed_at_startup(self, database: Database) -> None:
        async with database.session() as db:
            db.add(ChatMigration(old_chat_id=OLD, new_chat_id=NEW))
        listed = settings()
        bot_data: dict[str, Any] = {
            chat_handler.DB_KEY: database,
            supergroup.SETTINGS_KEY: listed,
            chat_handler.ALLOWED_CHATS_KEY: frozenset({OLD}),
        }

        await supergroup.follow_recorded(bot_data)

        assert NEW in listed.allowed_chat_ids
        assert bot_data[chat_handler.ALLOWED_CHATS_KEY] == frozenset({NEW})

    async def test_the_bots_startup_follows_them(self, database: Database) -> None:
        """Through _on_startup itself: without the call, a restart refuses the supergroup."""
        async with database.session() as db:
            db.add(ChatMigration(old_chat_id=OLD, new_chat_id=NEW))
        listed = settings()
        application = MagicMock()
        application.bot_data = {
            chat_handler.DB_KEY: database,
            supergroup.SETTINGS_KEY: listed,
            chat_handler.ALLOWED_CHATS_KEY: frozenset(listed.allowed_chat_ids),
        }
        application.bot.set_my_commands = AsyncMock()
        application.bot.get_me = AsyncMock(return_value=User(id=1, first_name="B", is_bot=True))

        await bot._on_startup(application)  # noqa: SLF001

        assert NEW in listed.allowed_chat_ids
        assert application.bot_data[chat_handler.ALLOWED_CHATS_KEY] == frozenset({NEW})


def test_pending_traffic_is_counted_under_the_new_id() -> None:
    counter = TrafficCounter()
    counter.count(OLD, 10, NOW)
    counter.count(NEW, 5, NOW)

    counter.move(OLD, NEW)

    drained = counter.drain()
    assert (OLD, NOW.date()) not in drained
    assert drained[(NEW, NOW.date())].messages == 2
    assert drained[(NEW, NOW.date())].characters == 15


def migration(*, to: bool = True, user_id: int = 7) -> Update:
    """The service message Telegram sends in the old group (to) or the new supergroup."""
    message = Message(
        message_id=1,
        date=NOW,
        chat=Chat(id=OLD, type=Chat.GROUP) if to else Chat(id=NEW, type=Chat.SUPERGROUP),
        from_user=User(id=user_id, first_name="T", is_bot=False),
        migrate_to_chat_id=NEW if to else None,
        migrate_from_chat_id=None if to else OLD,
    )
    return Update(update_id=1, message=message)


def context_for(database: Database, listed: Settings) -> MagicMock:
    context = MagicMock()
    context.bot.send_message = AsyncMock()
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.OWNER_KEY: listed.owner_user_id,
        chat_handler.ALLOWED_CHATS_KEY: frozenset(listed.allowed_chat_ids),
        chat_handler.TRAFFIC_KEY: TrafficCounter(),
        supergroup.SETTINGS_KEY: listed,
    }
    return context


class TestTheHandler:
    async def test_moves_once_allows_the_new_id_and_tells_the_owner_once(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(supergroup, "log", recorder)
        await seed(database, OLD)
        listed = settings()
        context = context_for(database, listed)

        await supergroup.on_migrated(migration(to=True), context)
        await supergroup.on_migrated(migration(to=False), context)

        assert len(await rows_of(database, Memory, NEW)) == 1
        assert NEW in listed.allowed_chat_ids
        assert context.application.bot_data[chat_handler.ALLOWED_CHATS_KEY] == frozenset({NEW})
        context.bot.send_message.assert_awaited_once()
        sent = context.bot.send_message.await_args.kwargs
        assert sent["chat_id"] == OWNER
        assert str(NEW) in sent["text"] and "ALLOWED_CHAT_IDS" in sent["text"]
        assert "parse_mode" not in sent
        events = [event for event, _ in recorder.calls]
        assert events.count("chat_migrated") == 1
        assert "chat_migration_seen" in events

    async def test_the_supergroups_announcement_alone_does_it_too(self, database: Database) -> None:
        await seed(database, OLD)
        context = context_for(database, settings())

        await supergroup.on_migrated(migration(to=False), context)

        assert len(await rows_of(database, Memory, NEW)) == 1

    async def test_an_owner_who_never_started_the_bot_is_logged_not_raised(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(supergroup, "log", recorder)
        context = context_for(database, settings())
        context.bot.send_message = AsyncMock(
            side_effect=Forbidden("bot can't initiate conversation with a user")
        )

        await supergroup.on_migrated(migration(), context)

        unreached = [
            fields for event, fields in recorder.calls if event == "chat_migrated_owner_unreached"
        ]
        assert unreached and unreached[0]["reason"] == "Forbidden"

    async def test_flood_control_on_the_owners_message_is_logged_not_raised(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(supergroup, "log", recorder)
        context = context_for(database, settings())
        context.bot.send_message = AsyncMock(side_effect=RetryAfter(30))

        await supergroup.on_migrated(migration(), context)

        unreached = [
            fields for event, fields in recorder.calls if event == "chat_migrated_owner_unreached"
        ]
        assert unreached and unreached[0]["reason"] == "RetryAfter"

    async def test_a_group_nobody_allowed_moves_its_rows_and_allows_nothing(
        self, database: Database
    ) -> None:
        """Reached through an allowlisted member: its rows follow, the allowlist does not."""
        await seed(database, OLD)
        listed = settings(allowed_chat_ids=set(), allowed_user_ids={7})
        context = context_for(database, listed)

        await supergroup.on_migrated(migration(), context)

        assert len(await rows_of(database, Memory, NEW)) == 1
        assert NEW not in listed.allowed_chat_ids
        context.bot.send_message.assert_not_awaited()

    async def test_a_database_failure_is_logged_and_never_raised(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(supergroup, "log", recorder)
        monkeypatch.setattr(
            chat_moves, "move", AsyncMock(side_effect=OperationalError("x", None, Exception()))
        )
        listed = settings()
        context = context_for(database, listed)

        await supergroup.on_migrated(migration(), context)

        assert "chat_migration_failed" in [event for event, _ in recorder.calls]
        assert NEW not in listed.allowed_chat_ids
        context.bot.send_message.assert_not_awaited()


class TestTheRouting:
    def handler(self, app: Any, update: Update) -> Any:
        found = [h for h in app.handlers[0] if h.check_update(update) not in (None, False)]
        assert len(found) == 1, found
        return found[0]

    @pytest.mark.parametrize("to", [True, False])
    def test_both_announcements_are_routed(self, to: bool) -> None:
        app = bot.build(settings())
        assert self.handler(app, migration(to=to)).callback.__name__ == "on_migrated"

    @pytest.mark.parametrize("to", [True, False])
    async def test_judged_by_the_group_it_was(
        self, to: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stranger upgraded an allowed group: the supergroup's own ID is allowed by nothing."""
        reached = AsyncMock()
        monkeypatch.setattr(supergroup, "on_migrated", reached)
        app = bot.build(settings())
        update = migration(to=to, user_id=999)

        await self.handler(app, update).callback(update, MagicMock())

        reached.assert_awaited_once()

    async def test_a_group_nobody_allowed_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        reached = AsyncMock()
        monkeypatch.setattr(supergroup, "on_migrated", reached)
        app = bot.build(settings(allowed_chat_ids={ELSEWHERE}))
        update = migration(to=False, user_id=999)

        await self.handler(app, update).callback(update, MagicMock())

        reached.assert_not_awaited()

    def test_the_guard_reads_the_settings_the_move_widens(self) -> None:
        listed = settings()
        app = bot.build(listed)
        assert app.bot_data[supergroup.SETTINGS_KEY] is listed
