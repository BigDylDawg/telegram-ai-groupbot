"""Per-chat command menus and /announce (Phase 41, PROJECT_PLAN.md 5.26)."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import (
    BotCommandScopeAllChatAdministrators,
    BotCommandScopeChat,
    BotCommandScopeDefault,
    Chat,
    Message,
    Update,
    User,
)
from telegram.error import BadRequest, Forbidden

from gptbot import bot as bot_module
from gptbot.chat.changelog import Release
from gptbot.db import announcements
from gptbot.db.session import Database
from gptbot.handlers import announce as handler
from gptbot.handlers import chat as chat_handler

OWNER = 555
GROUPS = frozenset({-1001, -1002})
RELEASE = Release(title="2026.12.1", body="- Polls can close by themselves.\n- A fix.")


def names(commands: list[Any]) -> set[str]:
    return {command.command for command in commands}


class TestTheMenus:
    def test_everyone_sees_the_everyday_commands_only(self) -> None:
        default, admins, owner = bot_module.menus(OWNER)

        assert isinstance(default[1], BotCommandScopeDefault)
        assert {"optout", "optin", "report", "announce"}.isdisjoint(names(default[0]))
        assert {"help", "rsvp", "changelog"} <= names(default[0])

    def test_group_admins_also_see_opting_out(self) -> None:
        _, admins, _ = bot_module.menus(OWNER)

        assert isinstance(admins[1], BotCommandScopeAllChatAdministrators)
        assert {"optout", "optin"} <= names(admins[0])
        assert "report" not in names(admins[0])

    def test_the_owners_own_chat_also_sees_report_and_announce(self) -> None:
        _, _, owner = bot_module.menus(OWNER)

        assert isinstance(owner[1], BotCommandScopeChat) and owner[1].chat_id == OWNER
        assert {"report", "announce", "help"} <= names(owner[0])

    def test_no_owner_no_owner_menu(self) -> None:
        assert len(bot_module.menus(None)) == 2

    def test_every_menu_command_is_registered(self) -> None:
        from tests.unit.test_bot_wiring import make_settings

        app = bot_module.build(make_settings())
        registered = {
            command for handler_ in app.handlers[0] for command in getattr(handler_, "commands", ())
        }
        for commands_shown, _ in bot_module.menus(OWNER):
            assert names(commands_shown) <= registered

    async def test_a_refused_menu_is_logged_not_fatal(self) -> None:
        app = MagicMock()
        app.bot_data = {chat_handler.OWNER_KEY: OWNER}
        app.bot.set_my_commands = AsyncMock(side_effect=[None, BadRequest("nope"), None])

        await bot_module.set_menus(app)

        assert app.bot.set_my_commands.await_count == 3


def context_for(database: Database) -> MagicMock:
    context = MagicMock()
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.OWNER_KEY: OWNER,
        chat_handler.ALLOWED_CHATS_KEY: GROUPS,
    }
    context.bot.send_message = AsyncMock()
    return context


def command(*, sender: int = OWNER, chat: Chat | None = None) -> Update:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=chat or Chat(id=sender, type=Chat.PRIVATE),
        from_user=User(id=sender, first_name="Owner", is_bot=False),
        text="/announce",
    )
    return Update(update_id=1, message=message)


@pytest.fixture
def said(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    async def reply(message: Message, text: str, **kwargs: Any) -> Message:
        captured.append({"text": text, **kwargs})
        return message

    monkeypatch.setattr(handler, "reply", reply)
    monkeypatch.setattr(handler, "newest", lambda: RELEASE)
    return captured


def tap(data: str, *, user: int = OWNER) -> MagicMock:
    update = MagicMock()
    update.callback_query.data = data
    update.callback_query.answer = AsyncMock()
    update.callback_query.edit_message_text = AsyncMock()
    update.effective_user.id = user
    return update


class TestThePreview:
    async def test_shows_the_release_and_how_many_groups(
        self, database: Database, said: list[dict[str, Any]]
    ) -> None:
        await handler.announce(command(), context_for(database))

        [preview] = said
        assert preview["text"].startswith("This goes to 2 groups:")
        assert "What's new in GPTBot 2026.12.1" in preview["text"]
        assert "Polls can close by themselves." in preview["text"]
        buttons = preview["reply_markup"].inline_keyboard[0]
        assert [b.callback_data for b in buttons] == ["ann:post:2026.12.1", "ann:cancel"]

    async def test_not_for_anyone_else(
        self, database: Database, said: list[dict[str, Any]]
    ) -> None:
        await handler.announce(command(sender=7), context_for(database))

        assert said == [{"text": handler.NOT_OWNER}]

    async def test_not_in_a_group(self, database: Database, said: list[dict[str, Any]]) -> None:
        group = Chat(id=-1001, type=Chat.SUPERGROUP)

        await handler.announce(command(chat=group), context_for(database))

        assert said == [{"text": handler.DIRECT_ONLY}]

    async def test_already_everywhere(self, database: Database, said: list[dict[str, Any]]) -> None:
        async with database.session() as db:
            for group in GROUPS:
                await announcements.record(db, group, "2026.12.1")

        await handler.announce(command(), context_for(database))

        assert said == [{"text": handler.ALL_DONE.format(version="2026.12.1")}]


class TestPosting:
    @pytest.fixture(autouse=True)
    def _release(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(handler, "newest", lambda: RELEASE)

    async def test_posts_to_every_group_once(self, database: Database) -> None:
        context = context_for(database)

        await handler.on_announce_tap(tap("ann:post:2026.12.1"), context)
        await handler.on_announce_tap(tap("ann:post:2026.12.1"), context)

        sent_to = [call.kwargs["chat_id"] for call in context.bot.send_message.await_args_list]
        assert sorted(sent_to) == sorted(GROUPS)
        first = context.bot.send_message.await_args_list[0].kwargs
        assert first["parse_mode"] == "HTML" and "2026.12.1" in first["text"]
        async with database.session() as db:
            assert await announcements.announced(db, "2026.12.1") == set(GROUPS)

    async def test_a_group_that_refuses_is_not_recorded(self, database: Database) -> None:
        context = context_for(database)
        context.bot.send_message = AsyncMock(side_effect=[Forbidden("kicked"), None])
        update = tap("ann:post:2026.12.1")

        await handler.on_announce_tap(update, context)

        async with database.session() as db:
            assert len(await announcements.announced(db, "2026.12.1")) == 1
        result = update.callback_query.edit_message_text.await_args.args[0]
        assert "Posted 2026.12.1 to 1 group." in result and "1 refused it" in result

    async def test_html_refused_goes_out_plain(self, database: Database) -> None:
        context = context_for(database)
        context.application.bot_data[chat_handler.ALLOWED_CHATS_KEY] = frozenset({-1001})
        context.bot.send_message = AsyncMock(side_effect=[BadRequest("Can't parse entities"), None])

        await handler.on_announce_tap(tap("ann:post:2026.12.1"), context)

        plain = context.bot.send_message.await_args_list[1].kwargs
        assert "parse_mode" not in plain and plain["text"].startswith("📣 What's new")

    async def test_only_the_owners_tap(self, database: Database) -> None:
        context = context_for(database)
        update = tap("ann:post:2026.12.1", user=7)

        await handler.on_announce_tap(update, context)

        context.bot.send_message.assert_not_awaited()
        update.callback_query.answer.assert_awaited_once_with(handler.NOT_OWNER, show_alert=True)

    async def test_a_stale_preview_posts_nothing(self, database: Database) -> None:
        context = context_for(database)
        update = tap("ann:post:2026.11.30")

        await handler.on_announce_tap(update, context)

        context.bot.send_message.assert_not_awaited()
        update.callback_query.answer.assert_awaited_once_with(handler.STALE, show_alert=True)

    async def test_cancel(self, database: Database) -> None:
        context = context_for(database)
        update = tap("ann:cancel")

        await handler.on_announce_tap(update, context)

        context.bot.send_message.assert_not_awaited()
        update.callback_query.edit_message_text.assert_awaited_once_with(handler.CANCELLED)


def test_the_real_newest_release_is_numbered() -> None:
    release = handler.newest()
    assert release is not None and release.version is not None
