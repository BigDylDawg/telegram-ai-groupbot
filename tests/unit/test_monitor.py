"""/monitor, /optout and /optin: who may switch, what each deletes, and where they refuse."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.exc import OperationalError
from telegram import Chat, Message, PhotoSize, Update, User
from telegram.error import Forbidden

from gptbot import bot
from gptbot.chat import chatter as window
from gptbot.config import Settings
from gptbot.core.identity import RoleCache
from gptbot.db import chatter, preferences
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import monitor

GROUP = -100
OWNER = 111


def command(
    name: str, *args: str, chat_id: int = GROUP, user_id: int = 7, private: bool = False
) -> Update:
    message = Message(
        message_id=9,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=Chat.PRIVATE if private else Chat.SUPERGROUP),
        from_user=User(id=user_id, first_name="U", is_bot=False),
        text=" ".join([f"/{name}", *args]),
    )
    return Update(update_id=1, message=message)


def context_for(
    database: Database,
    args: list[str] | None = None,
    *,
    role: str = "member",
    allowed: frozenset[int] = frozenset({GROUP}),
    purging: bool = True,
) -> Any:
    """Stubs the role Telegram actually returns, never None: see CLAUDE.md."""
    roles = MagicMock()
    roles.__class__ = RoleCache
    roles.role_for = AsyncMock(return_value=role)
    context = MagicMock()
    context.args = args or []
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.OWNER_KEY: OWNER,
        chat_handler.ROLES_KEY: roles,
        chat_handler.ALLOWED_CHATS_KEY: allowed,
        chat_handler.CHATTER_PURGE_KEY: purging,
    }
    return context


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


async def watching(database: Database, chat_id: int = GROUP) -> bool:
    async with database.session() as db:
        return await preferences.watching(db, chat_id)


async def keep(database: Database, text: str, *, user_id: int = 7, chat_id: int = GROUP) -> None:
    async with database.session() as db:
        await chatter.add(
            db,
            chat_id=chat_id,
            user_id=user_id,
            speaker=f"U (id {user_id})",
            text=text,
            telegram_message_id=1,
            created_at=dt.datetime.now(tz=dt.UTC),
        )


async def kept(database: Database, chat_id: int = GROUP) -> list[str]:
    async with database.session() as db:
        return [row.text for row in await chatter.recent(db, chat_id, limit=100)]


class TestWhoMaySwitch:
    @pytest.mark.parametrize(
        ("role", "user_id", "allowed"),
        [
            ("member", 7, False),
            ("admin", 7, False),
            ("chat owner", 7, True),
            ("member", OWNER, True),
        ],
    )
    async def test_the_bot_owner_or_the_group_owner_only(
        self, database: Database, reply: AsyncMock, role: str, user_id: int, allowed: bool
    ) -> None:
        await monitor.monitor_command(
            command("watch", "on", user_id=user_id), context_for(database, ["on"], role=role)
        )

        assert await watching(database) is allowed
        expected = monitor.MONITORING_ON if allowed else monitor.NOT_ALLOWED
        assert reply.await_args.args[0] == expected

    async def test_not_in_a_group_reached_through_one_allowlisted_member(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await monitor.monitor_command(
            command("watch", "on", chat_id=-200, user_id=OWNER),
            context_for(database, ["on"], role="chat owner"),
        )

        assert await watching(database, -200) is False
        assert reply.await_args.args[0] == monitor.NOT_ALLOWLISTED

    async def test_not_in_a_direct_chat(self, database: Database, reply: AsyncMock) -> None:
        await monitor.monitor_command(
            command("watch", "on", chat_id=OWNER, user_id=OWNER, private=True),
            context_for(database, ["on"]),
        )

        assert reply.await_args.args[0] == monitor.DIRECT_CHAT

    async def test_not_without_the_purge(self, database: Database, reply: AsyncMock) -> None:
        """Announcing it would promise a window nothing keeps."""
        await monitor.monitor_command(
            command("watch", "on", user_id=OWNER), context_for(database, ["on"], purging=False)
        )

        assert await watching(database) is False
        assert reply.await_args.args[0] == monitor.UNAVAILABLE


class TestSwitching:
    async def test_anyone_may_see_the_status(self, database: Database, reply: AsyncMock) -> None:
        await monitor.monitor_command(command("watch"), context_for(database))

        assert reply.await_args.args[0] == monitor.MONITORING_OFF

    async def test_on_twice_says_so(self, database: Database, reply: AsyncMock) -> None:
        for _ in range(2):
            await monitor.monitor_command(
                command("watch", "on", user_id=OWNER), context_for(database, ["on"])
            )

        assert reply.await_args.args[0] == monitor.ALREADY_ON

    async def test_off_deletes_what_was_kept_and_keeps_other_choices(
        self, database: Database, reply: AsyncMock
    ) -> None:
        async with database.session() as db:
            await preferences.set_persona(db, GROUP, "roast")
            await preferences.set_watch(db, GROUP, True)
        await keep(database, "hello")
        await keep(database, "elsewhere", chat_id=-200)

        await monitor.monitor_command(
            command("watch", "off", user_id=OWNER), context_for(database, ["off"])
        )

        assert await watching(database) is False
        assert await kept(database) == []
        assert await kept(database, -200) == ["elsewhere"]
        async with database.session() as db:
            assert await preferences.get_persona(db, GROUP) == "roast"
        assert reply.await_args.args[0] == monitor.TURNED_OFF.format(removed=1)

    async def test_anything_else_gets_the_usage(self, database: Database, reply: AsyncMock) -> None:
        await monitor.monitor_command(
            command("watch", "maybe", user_id=OWNER), context_for(database, ["maybe"])
        )

        assert reply.await_args.args[0] == monitor.USAGE

    def test_the_announcement_states_the_window_the_purge_keeps(self) -> None:
        assert "24 hours" in monitor.MONITORING_ON
        assert "latest 500 messages" in monitor.MONITORING_ON
        assert "/optout" in monitor.MONITORING_ON


def reply_command(
    name: str, *, by: int = OWNER, about: User | None = None, private: bool = False
) -> Update:
    """/optout or /optin, sent by `by` as a reply to a message from `about`."""
    chat = Chat(id=by if private else GROUP, type=Chat.PRIVATE if private else Chat.SUPERGROUP)
    target = (
        Message(
            message_id=8,
            date=dt.datetime.now(tz=dt.UTC),
            chat=chat,
            from_user=about,
            text="something",
        )
        if about is not None
        else None
    )
    message = Message(
        message_id=9,
        date=dt.datetime.now(tz=dt.UTC),
        chat=chat,
        from_user=User(id=by, first_name="O", is_bot=False),
        text=f"/{name}",
        reply_to_message=target,
    )
    return Update(update_id=1, message=message)


SAM = User(id=7, first_name="Sam", is_bot=False)


class TestOptingOut:
    """An owner's call since 2026-09-23, made as a reply to that person."""

    async def test_an_owner_opts_someone_out_and_their_kept_messages_go(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await keep(database, "mine", user_id=7)
        await keep(database, "theirs", user_id=9)
        await keep(database, "mine elsewhere", user_id=7, chat_id=-200)

        await monitor.opt_out(reply_command("optout", about=SAM), context_for(database))

        assert await kept(database) == ["theirs"]
        assert await kept(database, -200) == ["mine elsewhere"]
        assert reply.await_args.args[0] == monitor.OPTED_OUT.format(name="Sam", removed=1)
        async with database.session() as db:
            assert await chatter.opted_out(db, GROUP, 7)

    @pytest.mark.parametrize(
        ("role", "by", "allowed"),
        [
            ("member", 7, False),
            ("admin", 9, False),
            ("chat owner", 9, True),
            ("member", OWNER, True),
        ],
    )
    async def test_only_the_bot_owner_or_the_group_owner(
        self, database: Database, reply: AsyncMock, role: str, by: int, allowed: bool
    ) -> None:
        """Including a member opting themselves out, which they no longer can."""
        await monitor.opt_out(
            reply_command("optout", by=by, about=SAM), context_for(database, role=role)
        )

        async with database.session() as db:
            assert await chatter.opted_out(db, GROUP, 7) is allowed
        if not allowed:
            assert reply.await_args.args[0] == monitor.OPT_NOT_ALLOWED

    async def test_it_needs_a_reply_to_say_who(self, database: Database, reply: AsyncMock) -> None:
        await monitor.opt_out(reply_command("optout"), context_for(database))

        assert reply.await_args.args[0] == monitor.NO_TARGET

    async def test_not_a_bot_account(self, database: Database, reply: AsyncMock) -> None:
        bot_account = User(id=1087968824, first_name="Group", is_bot=True)

        await monitor.opt_out(reply_command("optout", about=bot_account), context_for(database))

        assert reply.await_args.args[0] == monitor.NOT_A_PERSON

    async def test_twice_says_so(self, database: Database, reply: AsyncMock) -> None:
        for _ in range(2):
            await monitor.opt_out(reply_command("optout", about=SAM), context_for(database))

        assert reply.await_args.args[0] == monitor.ALREADY_OUT.format(name="Sam")

    async def test_in_and_back(self, database: Database, reply: AsyncMock) -> None:
        await monitor.opt_in(reply_command("optin", about=SAM), context_for(database))
        assert reply.await_args.args[0] == monitor.NOT_OUT.format(name="Sam")

        await monitor.opt_out(reply_command("optout", about=SAM), context_for(database))
        await monitor.opt_in(reply_command("optin", about=SAM), context_for(database))

        assert reply.await_args.args[0] == monitor.OPTED_IN.format(name="Sam")
        async with database.session() as db:
            assert not await chatter.opted_out(db, GROUP, 7)

    async def test_a_direct_chat_has_nothing_to_opt_out_of(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await monitor.opt_out(
            reply_command("optout", about=SAM, private=True), context_for(database)
        )

        assert reply.await_args.args[0] == monitor.NOTHING_IN_DIRECT

    def test_nothing_tells_members_they_can_opt_themselves_out(self) -> None:
        """The announcement and the welcome must describe the rule as it is."""
        assert "as a reply to someone" in monitor.MONITORING_ON
        assert "/optout" not in monitor.JOIN_NOTICE
        assert "Ask the bot's owner or the group's owner" in monitor.JOIN_NOTICE


def group_update(
    text: str | None = "anyone up for lunch",
    *,
    chat_id: int = GROUP,
    user: User | None = None,
    message_id: int = 20,
    **extra: Any,
) -> Update:
    message = Message(
        message_id=message_id,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=Chat.SUPERGROUP),
        from_user=user or User(id=7, first_name="Sam", is_bot=False, username="sam"),
        text=text,
        **extra,
    )
    return Update(update_id=1, message=message)


def capture_context(database: Database, *, purging: bool = True) -> Any:
    context = context_for(database, purging=purging)
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.get_chat_member = AsyncMock()
    return context


async def start_watching(database: Database, chat_id: int = GROUP) -> None:
    async with database.session() as db:
        await preferences.set_watch(db, chat_id, True)


async def rows(database: Database, chat_id: int = GROUP) -> list[chatter.Chatter]:
    async with database.session() as db:
        return await chatter.recent(db, chat_id, limit=100)


class TestCapture:
    async def test_a_watching_group_keeps_it_with_who_sent_it(self, database: Database) -> None:
        await start_watching(database)

        await chat_handler.respond(group_update(), capture_context(database))

        [row] = await rows(database)
        assert row.text == "anyone up for lunch"
        assert row.speaker == "Sam (@sam, id 7)"
        assert (row.user_id, row.telegram_message_id) == (7, 20)

    async def test_a_group_not_watching_keeps_nothing(self, database: Database) -> None:
        await chat_handler.respond(group_update(), capture_context(database))

        assert await rows(database) == []

    async def test_nothing_without_the_purge(self, database: Database) -> None:
        """Fails closed: nothing is kept that nothing would delete."""
        await start_watching(database)

        await chat_handler.respond(group_update(), capture_context(database, purging=False))

        assert await rows(database) == []

    async def test_nothing_from_someone_who_opted_out(self, database: Database) -> None:
        await start_watching(database)
        async with database.session() as db:
            await chatter.opt_out(db, GROUP, 7)

        await chat_handler.respond(group_update(), capture_context(database))

        assert await rows(database) == []

    async def test_nothing_from_a_bot_account(self, database: Database) -> None:
        """An anonymous admin arrives as GroupAnonymousBot: nobody to attribute or opt out."""
        await start_watching(database)
        anonymous = User(id=1087968824, first_name="Group", is_bot=True)

        await chat_handler.respond(group_update(user=anonymous), capture_context(database))

        assert await rows(database) == []

    async def test_a_caption_says_what_it_captioned(self, database: Database) -> None:
        await start_watching(database)
        photo = (PhotoSize(file_id="f", file_unique_id="u", width=1, height=1, file_size=10),)

        await chat_handler.respond(
            group_update(None, photo=photo, caption="look at this"), capture_context(database)
        )
        await chat_handler.respond(
            group_update(None, photo=photo, message_id=21), capture_context(database)
        )

        assert [row.text for row in await rows(database)] == ["[photo] look at this"]

    async def test_a_wall_of_text_is_clipped(self, database: Database) -> None:
        await start_watching(database)

        await chat_handler.respond(group_update("x" * 5000), capture_context(database))

        [row] = await rows(database)
        assert len(row.text) == window.MAX_CHARS
        assert row.text.endswith(window.CUT)

    async def test_no_role_lookup_per_message(self, database: Database) -> None:
        """The speaker label carries no role, so capture costs no Telegram call."""
        await start_watching(database)
        context = capture_context(database)

        await chat_handler.respond(group_update(), context)

        context.bot.get_chat_member.assert_not_awaited()

    async def test_a_failure_is_logged_never_answered(
        self, database: Database, monkeypatch: pytest.MonkeyPatch, reply: AsyncMock
    ) -> None:
        """Raised, the error handler would reply to someone who asked nothing."""
        await start_watching(database)

        async def broken(*args: Any, **kwargs: Any) -> None:
            raise OperationalError("insert", {}, Exception("disk I/O error"))

        monkeypatch.setattr(chatter, "add", broken)

        await chat_handler.respond(group_update(), capture_context(database))

        reply.assert_not_awaited()
        assert await rows(database) == []


class TestCaptureIsWired:
    """Through the real registration and the real allowlist guard."""

    async def run(self, database: Database, update: Update, *, allowed_users: set[int]) -> None:
        app = bot.build(make_settings(allowed_user_ids=allowed_users, allowed_chat_ids={GROUP}))
        app.bot_data[chat_handler.DB_KEY] = database
        [handler] = [
            h
            for h in app.handlers[0]
            if getattr(h.callback, "__name__", "") == "respond" and h.check_update(update)
        ]
        context = MagicMock()
        context.application.bot_data = app.bot_data
        context.bot.id = 42
        context.bot.username = "gptbot"
        await handler.callback(update, context)

    async def test_anyone_in_an_allowlisted_group_is_kept(self, database: Database) -> None:
        await start_watching(database)

        await self.run(
            database,
            group_update(user=User(id=999, first_name="Guest", is_bot=False)),
            allowed_users={111},
        )

        assert [row.user_id for row in await rows(database)] == [999]

    async def test_not_a_group_reached_through_one_allowlisted_member(
        self, database: Database
    ) -> None:
        """The guard passes this message; the group itself agreed to nothing."""
        await start_watching(database, -200)

        await self.run(
            database,
            group_update(chat_id=-200, user=User(id=111, first_name="Me", is_bot=False)),
            allowed_users={111},
        )

        assert await rows(database, -200) == []


def make_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "telegram_bot_token": "123456789:AAFakeTokenForTestingPurposesOnly1234567",
        "openrouter_api_key": "k",
        "_env_file": None,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def edited_update(text: str, *, chat_id: int = GROUP, message_id: int = 20) -> Update:
    now = dt.datetime.now(tz=dt.UTC)
    message = Message(
        message_id=message_id,
        date=now,
        edit_date=now,
        chat=Chat(id=chat_id, type=Chat.SUPERGROUP),
        from_user=User(id=7, first_name="Sam", is_bot=False),
        text=text,
    )
    return Update(update_id=2, edited_message=message)


class TestEdits:
    async def test_an_edit_replaces_the_kept_text_and_sends_nothing(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await start_watching(database)
        await chat_handler.respond(group_update("lnuch?"), capture_context(database))

        await chat_handler.on_edited(edited_update("lunch?"), capture_context(database))

        assert [row.text for row in await rows(database)] == ["lunch?"]
        reply.assert_not_awaited()

    async def test_an_edit_to_something_never_kept_keeps_nothing(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await start_watching(database)

        await chat_handler.on_edited(edited_update("lunch?"), capture_context(database))

        assert await rows(database) == []
        reply.assert_not_awaited()

    async def test_a_failure_is_logged_never_answered(
        self, database: Database, monkeypatch: pytest.MonkeyPatch, reply: AsyncMock
    ) -> None:
        async def broken(*args: Any, **kwargs: Any) -> int:
            raise OperationalError("update", {}, Exception("locked"))

        monkeypatch.setattr(chatter, "edit", broken)

        await chat_handler.on_edited(edited_update("lunch?"), capture_context(database))

        reply.assert_not_awaited()


def join_update(*members: User, chat_id: int = GROUP) -> Update:
    message = Message(
        message_id=30,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=Chat.SUPERGROUP),
        from_user=members[0],
        new_chat_members=members,
    )
    return Update(update_id=3, message=message)


NEWCOMER = User(id=55, first_name="New", is_bot=False)
A_BOT = User(id=56, first_name="Helper", is_bot=True)


class TestJoining:
    async def test_someone_joining_a_watching_group_is_told(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await start_watching(database)

        await monitor.on_new_members(join_update(NEWCOMER), capture_context(database))

        reply.assert_awaited_once()
        assert reply.await_args.args[0] == monitor.JOIN_NOTICE

    async def test_nothing_when_the_group_is_not_watching(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await monitor.on_new_members(join_update(NEWCOMER), capture_context(database))

        reply.assert_not_awaited()

    async def test_nothing_when_only_bots_joined(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Including the bot itself, which is in the list when it is added."""
        await start_watching(database)

        await monitor.on_new_members(join_update(A_BOT), capture_context(database))

        reply.assert_not_awaited()

    async def test_a_notice_that_cannot_be_sent_is_logged_not_raised(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await start_watching(database)
        monkeypatch.setattr(Message, "reply_text", AsyncMock(side_effect=Forbidden("kicked")))

        await monitor.on_new_members(join_update(NEWCOMER), capture_context(database))

    def test_a_join_is_routed_to_it(self) -> None:
        app = bot.build(make_settings(allowed_user_ids={111}, allowed_chat_ids={GROUP}))
        update = join_update(NEWCOMER)
        claimed = [
            h.callback.__name__
            for h in app.handlers[0]
            if h.check_update(update) not in (None, False)
        ]
        assert claimed == ["on_new_members"]
