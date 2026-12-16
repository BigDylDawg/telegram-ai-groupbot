"""Choosing any Claude model for a chat, and how hard it thinks (Phase 42).

Buttons, typed names, the pin read back on a turn, and /effort. The Claude API
is a mock transport and the database an in-memory one.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import pytest
from sqlalchemy import select
from telegram import Chat, InlineKeyboardMarkup, Message, Update, User
from telegram.error import BadRequest

from gptbot.db import preferences
from gptbot.db.models import ChatPreference, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands, effort
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import ClaudeClient
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.limits import MODELS_ARRAY_CAP
from tests.unit.claude_listing import LISTING, knowing_client
from tests.unit.test_claude_client import Server, error, message, text

OWNER = 7
OPUS = "anthropic:claude-opus-5-5"
FABLE = "anthropic:claude-fable-5-2"
SONNET = "anthropic:claude-sonnet-5-5"
CHAIN = ["p/primary", OPUS, "free/one:free"]


def context_for(
    database: Database,
    claude: ClaudeClient | None,
    args: list[str] | None = None,
    *,
    owner: int | None = OWNER,
    **extra: Any,
) -> MagicMock:
    context = MagicMock()
    context.args = args or []
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=CHAIN,
            max_tokens=4000,
            claude=claude,
            claude_effort="medium",
        ),
        chat_handler.DB_KEY: database,
        chat_handler.OWNER_KEY: owner,
        chat_handler.VISION_KEY: [OPUS],
        **({chat_handler.CLAUDE_KEY: claude} if claude is not None else {}),
        **extra,
    }
    return context


def command(words: str) -> Update:
    return Update(
        update_id=1,
        message=Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=User(id=OWNER, first_name="T", is_bot=False),
            text=words,
        ),
    )


def tap(data: str, *, edit_error: Exception | None = None) -> MagicMock:
    update = MagicMock()
    update.callback_query.data = data
    update.callback_query.answer = AsyncMock()
    update.callback_query.edit_message_text = AsyncMock(side_effect=edit_error)
    update.effective_chat = Chat(id=7, type=Chat.PRIVATE)
    update.effective_user = User(id=OWNER, first_name="T", is_bot=False)
    return update


def answering() -> Server:
    """The smoke test's answer."""
    return Server(message([text("OK.")]))


def labels(markup: InlineKeyboardMarkup) -> list[str]:
    return [button.text for row in markup.inline_keyboard for button in row]


async def pin_of(database: Database) -> str | None:
    async with database.session() as db:
        return await preferences.get_pinned_model(db, 7)


async def pin(database: Database, model: str) -> None:
    async with database.session() as db:
        await preferences.pin_model(db, 7, model)


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


class TestTheButtons:
    async def test_model_offers_the_claude_list_and_the_list_every_model(
        self, database: Database, reply: AsyncMock
    ) -> None:
        context = context_for(database, await knowing_client())
        await commands.model(command("/model"), context)
        assert "Claude models..." in labels(reply.await_args.kwargs["reply_markup"])

        update = tap("pin:claude")
        await commands.on_model_selected(update, context)
        shown = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        assert labels(shown) == [
            *(str(m["display_name"]).removeprefix("Claude ") for m in LISTING),
            "Back",
        ]
        assert await pin_of(database) is None

        update = tap("pin:chain")
        await commands.on_model_selected(update, context)
        shown = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        assert "Claude models..." in labels(shown)

    async def test_no_button_without_a_listing(self, database: Database, reply: AsyncMock) -> None:
        await commands.model(command("/model"), context_for(database, None))
        assert "Claude models..." not in labels(reply.await_args.kwargs["reply_markup"])

    async def test_a_tap_checks_the_model_bills_the_check_and_pins(
        self, database: Database
    ) -> None:
        server = answering()
        update = tap(f"pin:{FABLE}")
        await commands.on_model_selected(
            update, context_for(database, await knowing_client(server))
        )

        assert await pin_of(database) == FABLE
        assert server.requests[0]["model"] == "claude-fable-5-2"
        # What differs between models is checked too, not only that it answers.
        assert [tool["name"] for tool in server.requests[0]["tools"]] == ["web_search"]
        update.callback_query.answer.assert_awaited_once()
        async with database.session() as db:
            [row] = (await db.execute(select(UsageRecord))).scalars().all()
        assert row.kind == "smoke" and row.cost

    async def test_a_model_that_fails_the_check_is_not_pinned(self, database: Database) -> None:
        server = Server(error(404, "not_found_error", "no such model at https://api.example"))
        update = tap(f"pin:{FABLE}")
        await commands.on_model_selected(
            update, context_for(database, await knowing_client(server))
        )

        assert await pin_of(database) is None
        body = update.callback_query.edit_message_text.await_args.args[0]
        assert body.startswith("Not pinned: ")
        assert "example" not in body

    async def test_only_the_owner_or_an_admin(self, database: Database) -> None:
        update = tap(f"pin:{FABLE}")
        await commands.on_model_selected(
            update, context_for(database, await knowing_client(), owner=999)
        )
        assert await pin_of(database) is None
        assert update.callback_query.answer.await_args.kwargs["show_alert"] is True


class TestTypedNames:
    async def test_a_claude_model_is_pinned_by_name(
        self, database: Database, reply: AsyncMock
    ) -> None:
        context = context_for(database, await knowing_client(answering()), ["sonnet", "5.5"])
        await commands.model(command("/model sonnet 5.5"), context)
        assert await pin_of(database) == SONNET
        assert "configured chain sits underneath" in reply.await_args.args[0]

    async def test_a_configured_claude_entry_needs_no_check(
        self, database: Database, reply: AsyncMock
    ) -> None:
        context = context_for(database, await knowing_client(), ["opus", "5.5"])
        await commands.model(command("/model opus 5.5"), context)
        assert await pin_of(database) == OPUS

    async def test_a_whole_name_beats_a_fragment_of_the_chain(self) -> None:
        """ "opus-5" is a fragment of the configured claude-opus-5-5, and another model's name."""
        models = (await knowing_client()).offered()
        choice = commands.resolve_choice(CHAIN, "opus-5", models)
        assert choice.model == "anthropic:claude-opus-5"
        assert commands.resolve_choice(CHAIN, "opus", models).model == OPUS

    async def test_a_name_meaning_several_asks_which(self) -> None:
        models = (await knowing_client()).offered()
        choice = commands.resolve_choice(CHAIN, "sonnet", models)
        assert choice.model is None
        assert choice.error == "Which one? Sonnet 5.5, Sonnet 4.6."

    async def test_modellist_takes_the_entry_too(
        self, database: Database, reply: AsyncMock
    ) -> None:
        context = context_for(database, await knowing_client(answering()), [FABLE])
        await commands.modellist(command(f"/modellist {FABLE}"), context)
        assert await pin_of(database) == FABLE

    @pytest.mark.parametrize(("owner", "argument"), [(999, FABLE), (OWNER, "anthropic:claude-x")])
    async def test_modellist_refuses_a_stranger_and_an_unknown_name(
        self, database: Database, reply: AsyncMock, owner: int, argument: str
    ) -> None:
        context = context_for(database, await knowing_client(), [argument], owner=owner)
        await commands.modellist(command(f"/modellist {argument}"), context)
        assert await pin_of(database) is None
        reply.assert_awaited_once()


async def prepared(database: Database, claude: ClaudeClient | None, **extra: Any) -> Any:
    message_ = command("hi").effective_message
    assert message_ is not None
    context = context_for(database, claude, **extra)
    turn = await chat_handler._prepare(message_, context.application.bot_data)  # noqa: SLF001
    assert turn is not None
    return turn


class TestTheTurn:
    async def test_the_pin_leads_over_the_whole_chain(self, database: Database) -> None:
        """The configured Claude entry included: with OpenRouter unpaid it is the only backup."""
        await pin(database, FABLE)
        turn = await prepared(database, await knowing_client())
        assert turn.chain.chain == [FABLE, *CHAIN]
        assert turn.pin_reads_images is True

    async def test_an_unread_listing_keeps_the_pin(self, database: Database) -> None:
        await pin(database, FABLE)
        unread = ClaudeClient("k")
        turn = await prepared(database, unread)
        assert turn.chain.primary == FABLE
        await unread.aclose()

    async def test_a_model_no_longer_listed_is_cleared(self, database: Database) -> None:
        await pin(database, "anthropic:claude-gone")
        turn = await prepared(database, await knowing_client())
        assert turn.chain.chain == CHAIN
        assert await pin_of(database) is None

    async def test_without_a_claude_client_the_pin_is_stale(self, database: Database) -> None:
        await pin(database, FABLE)
        turn = await prepared(database, None)
        assert turn.chain.chain == CHAIN

    async def test_past_the_cash_budget_a_claude_pin_still_leads(
        self, database: Database, reply: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The credit pays for it, not the cash the budget counts."""

        async def free_only(chain: list[str], _catalogue: Any) -> tuple[list[str], str]:
            return chain[1:], "test"

        monkeypatch.setattr(chat_handler, "free_entries", free_only)
        await pin(database, FABLE)
        async with database.session() as db:
            db.add(
                UsageRecord(
                    chat_id=7, model="p/primary", prompt_tokens=1, completion_tokens=1, cost=9.0
                )
            )
        turn = await prepared(
            database,
            await knowing_client(),
            **{chat_handler.BUDGET_USD_KEY: 5.0, chat_handler.CATALOGUE_KEY: MagicMock()},
        )
        assert turn.chain.chain == [FABLE, OPUS, "free/one:free"]

    async def test_a_claude_pin_never_shares_a_batch(self) -> None:
        from gptbot.llm.limits import batch_models

        batches = batch_models([FABLE, *CHAIN])
        assert batches[0] == [FABLE]
        assert all(len(batch) <= MODELS_ARRAY_CAP for batch in batches)


class TestEffort:
    async def test_typed_stored_and_sent(self, database: Database, reply: AsyncMock) -> None:
        bodies: list[dict[str, Any]] = []

        def serve(request: httpx2.Request) -> httpx2.Response:
            bodies.append(json.loads(request.content))
            return httpx2.Response(200, json=message([text("hello")]))

        claude = await knowing_client(serve)
        await effort.effort(command("/effort high"), context_for(database, claude, ["high"]))
        assert "Claude effort: high" in reply.await_args.args[0]

        await pin(database, OPUS)
        turn = await prepared(database, claude)
        await turn.chain.complete([{"role": "user", "content": "hi"}])
        assert bodies[0]["output_config"] == {"effort": "high"}

    async def test_the_shared_chain_is_untouched(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_claude_effort(db, 7, "low")
        context = context_for(database, await knowing_client())
        message_ = command("hi").effective_message
        assert message_ is not None
        bot_data = context.application.bot_data
        turn = await chat_handler._prepare(message_, bot_data)  # noqa: SLF001
        assert turn is not None and turn.chain.claude_effort == "low"
        assert cast(ModelChain, bot_data[chat_handler.CHAIN_KEY]).claude_effort == "medium"

    async def test_model_shows_the_chats_own(self, database: Database, reply: AsyncMock) -> None:
        async with database.session() as db:
            await preferences.set_claude_effort(db, 7, "low")
        await commands.model(command("/model"), context_for(database, await knowing_client()))
        assert "Effort: <code>low</code> for Claude" in reply.await_args.args[0]

    async def test_auto_goes_back_and_drops_the_row(
        self, database: Database, reply: AsyncMock
    ) -> None:
        claude = await knowing_client()
        await effort.effort(command("/effort low"), context_for(database, claude, ["low"]))
        await effort.effort(command("/effort auto"), context_for(database, claude, ["auto"]))
        assert "Claude effort: medium" in reply.await_args.args[0]
        async with database.session() as db:
            assert await db.get(ChatPreference, 7) is None

    async def test_clearing_a_pin_keeps_the_effort(self, database: Database) -> None:
        await pin(database, OPUS)
        async with database.session() as db:
            await preferences.set_claude_effort(db, 7, "high")
        async with database.session() as db:
            await preferences.clear_pin(db, 7)
        async with database.session() as db:
            assert await preferences.effective_claude_effort(db, 7, ("high",)) == "high"

    async def test_a_level_no_longer_offered_is_cleared(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_claude_effort(db, 7, "max")
        turn = await prepared(database, await knowing_client())
        assert turn.chain.claude_effort == "medium"
        async with database.session() as db:
            assert await db.get(ChatPreference, 7) is None

    @pytest.mark.parametrize("word", ["xhigh", "max", "loud"])
    async def test_anything_else_is_explained(
        self, database: Database, reply: AsyncMock, word: str
    ) -> None:
        context = context_for(database, await knowing_client(), [word])
        await effort.effort(command(f"/effort {word}"), context)
        assert reply.await_args.args[0] == effort.USAGE

    async def test_a_tap_sets_it(self, database: Database) -> None:
        update = tap("effort:low")
        await effort.on_effort_selected(update, context_for(database, await knowing_client()))
        shown = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        assert "✓ Low" in labels(shown)
        async with database.session() as db:
            assert await preferences.effective_claude_effort(db, 7, ("low",)) == "low"

    async def test_tapping_the_level_in_force_is_not_an_error(self, database: Database) -> None:
        update = tap("effort:auto", edit_error=BadRequest("Message is not modified"))
        await effort.on_effort_selected(update, context_for(database, await knowing_client()))
        update.callback_query.answer.assert_awaited_once()

    async def test_only_the_owner_or_an_admin(self, database: Database, reply: AsyncMock) -> None:
        claude = await knowing_client()
        context = context_for(database, claude, ["high"], owner=999)
        await effort.effort(command("/effort high"), context)
        assert reply.await_args.args[0] == effort.NOT_ALLOWED
        update = tap("effort:high")
        await effort.on_effort_selected(update, context)
        assert update.callback_query.answer.await_args.kwargs["show_alert"] is True
        async with database.session() as db:
            assert await db.get(ChatPreference, 7) is None

    async def test_without_claude_there_is_nothing_to_change(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await effort.effort(command("/effort high"), context_for(database, None, ["high"]))
        assert reply.await_args.args[0] == effort.UNAVAILABLE
