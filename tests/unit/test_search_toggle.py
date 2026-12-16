"""/search: the per-chat web search switch, typed and tapped.

No network. The setting goes into a real in-memory database and is read back
from it; whether a turn honours it is test_search_handler.py's business.
"""

from __future__ import annotations

import datetime as dt
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, InlineKeyboardMarkup, Message, Update, User
from telegram.error import BadRequest

from gptbot.db import preferences
from gptbot.db.models import UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands
from gptbot.llm.search import WebSearch


def context_for(
    database: Database,
    args: list[str] | None = None,
    *,
    search: WebSearch | None = WebSearch(),  # noqa: B008 (frozen, so shared safely)
    budget_usd: float = 60.0,
) -> MagicMock:
    context = MagicMock()
    context.args = args or []
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.SEARCH_KEY: search,
        chat_handler.BUDGET_USD_KEY: budget_usd,
    }
    return context


def command(*args: str) -> tuple[Update, list[str]]:
    msg = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=" ".join(["/search", *args]),
    )
    return Update(update_id=1, message=msg), list(args)


def tap(data: str, *, edit_error: Exception | None = None) -> MagicMock:
    update = MagicMock()
    update.callback_query.data = data
    update.callback_query.answer = AsyncMock()
    update.callback_query.edit_message_text = AsyncMock(side_effect=edit_error)
    update.effective_chat.id = 7
    return update


def button(markup: InlineKeyboardMarkup) -> tuple[str, object]:
    [[only]] = markup.inline_keyboard
    return only.text, only.callback_data


async def stored(database: Database, chat_id: int = 7) -> bool:
    async with database.session() as db:
        return await preferences.search_enabled(db, chat_id)


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


class TestSearchCommand:
    async def test_bare_it_shows_on_with_a_button_to_turn_it_off(
        self, database: Database, reply: AsyncMock
    ) -> None:
        update, args = command()
        await commands.search(update, context_for(database, args))

        assert "Web search: on" in reply.await_args.args[0]
        assert button(reply.await_args.kwargs["reply_markup"]) == ("Turn search off", "search:off")

    async def test_bare_it_changes_nothing(self, database: Database, reply: AsyncMock) -> None:
        """Sending the command is a request to look, as with a bare /model."""
        async with database.session() as db:
            await preferences.set_search(db, 7, False)

        update, args = command()
        await commands.search(update, context_for(database, args))

        assert await stored(database) is False
        assert "Web search: off" in reply.await_args.args[0]

    async def test_off_turns_it_off(self, database: Database, reply: AsyncMock) -> None:
        update, args = command("off")
        await commands.search(update, context_for(database, args))

        assert await stored(database) is False
        assert "Web search: off" in reply.await_args.args[0]
        assert button(reply.await_args.kwargs["reply_markup"]) == ("Turn search on", "search:on")

    async def test_on_turns_it_back_on(self, database: Database, reply: AsyncMock) -> None:
        async with database.session() as db:
            await preferences.set_search(db, 7, False)

        update, args = command("on")
        await commands.search(update, context_for(database, args))

        assert await stored(database) is True

    async def test_the_word_is_case_insensitive(self, database: Database, reply: AsyncMock) -> None:
        update, args = command("OFF")
        await commands.search(update, context_for(database, args))

        assert await stored(database) is False

    async def test_a_query_is_explained_rather_than_read_as_a_setting(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """ "/search cats" is a reasonable thing to try."""
        update, args = command("cats")
        await commands.search(update, context_for(database, args))

        assert await stored(database) is True
        assert reply.await_args.args[0] == commands.SEARCH_USAGE

    async def test_off_bot_wide_it_says_so_and_stores_nothing(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """A chat can narrow LLM_WEB_SEARCH, never widen it, so there is nothing to set."""
        update, args = command("off")
        await commands.search(update, context_for(database, args, search=None))

        assert reply.await_args.args[0] == commands.SEARCH_UNAVAILABLE
        async with database.session() as db:
            assert await preferences.search_enabled(db, 7) is True

    async def test_past_the_budget_on_says_nothing_searches(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """On but not in force. Saying only "on" would be true and misleading."""
        async with database.session() as db:
            db.add(
                UsageRecord(
                    chat_id=1,
                    model="p/paid",
                    prompt_tokens=1,
                    completion_tokens=1,
                    cost=61.0,
                    streamed=False,
                    created_at=dt.datetime.now(tz=dt.UTC),
                )
            )

        update, args = command()
        await commands.search(update, context_for(database, args))

        assert "budget is spent" in reply.await_args.args[0]

    async def test_under_the_budget_the_budget_is_not_mentioned(
        self, database: Database, reply: AsyncMock
    ) -> None:
        update, args = command()
        await commands.search(update, context_for(database, args))

        assert "budget" not in reply.await_args.args[0]


class TestOnSearchToggled:
    async def test_a_tap_stores_the_state_it_names(self, database: Database) -> None:
        await commands.on_search_toggled(tap("search:off"), context_for(database))

        assert await stored(database) is False

    async def test_it_is_answered_and_the_button_now_offers_the_opposite(
        self, database: Database
    ) -> None:
        update = tap("search:off")
        await commands.on_search_toggled(update, context_for(database))

        update.callback_query.answer.assert_awaited_once()
        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        assert button(markup) == ("Turn search on", "search:on")

    async def test_a_stale_button_sets_rather_than_flips(self, database: Database) -> None:
        """Two people tapping the same old "off" button must not turn it back on."""
        await commands.on_search_toggled(tap("search:off"), context_for(database))
        again = tap("search:off", edit_error=BadRequest("Message is not modified"))
        await commands.on_search_toggled(again, context_for(database))

        assert await stored(database) is False
        again.callback_query.answer.assert_awaited_once()

    async def test_a_real_edit_failure_still_propagates(self, database: Database) -> None:
        """Unparseable HTML is a bug to fix, not a condition to swallow."""
        update = tap("search:off", edit_error=BadRequest("Can't parse entities: unclosed tag"))
        with pytest.raises(BadRequest):
            await commands.on_search_toggled(update, context_for(database))

    async def test_unknown_data_is_answered_and_changes_nothing(self, database: Database) -> None:
        update = tap("search:maybe")
        await commands.on_search_toggled(update, context_for(database))

        update.callback_query.answer.assert_awaited_once()
        update.callback_query.edit_message_text.assert_not_awaited()
        assert await stored(database) is True

    async def test_a_button_from_before_search_went_off_bot_wide(self, database: Database) -> None:
        update = tap("search:on")
        async with database.session() as db:
            await preferences.set_search(db, 7, False)

        await commands.on_search_toggled(update, context_for(database, search=None))

        assert update.callback_query.answer.await_args.kwargs.get("show_alert") is True
        update.callback_query.edit_message_text.assert_not_awaited()
        assert await stored(database) is False
