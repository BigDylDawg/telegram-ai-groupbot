"""The /model keyboard, the typed form, and the callback that pins.

Nothing here is a network call. The chain is a real ModelChain over a real
client that is never asked to send anything, because the menu is built from
the configured chain and never talks to a provider.
"""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from telegram import Chat, Message, Update, User
from telegram.error import BadRequest

from gptbot.db import preferences
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import Completion, OpenRouterClient

CHAIN = ["p/primary", "z-ai/glm-5.2:free", "google/gemma-4-31b-it:free", "openrouter/free"]


def make_chain() -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()), chain=CHAIN, max_tokens=4000
    )


def context_for(database: Database, args: list[str] | None = None) -> MagicMock:
    context = MagicMock()
    context.args = args or []
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: make_chain(),
        chat_handler.DB_KEY: database,
        chat_handler.VISION_KEY: ["p/primary", "google/gemma-4-31b-it:free"],
    }
    return context


def command(text: str = "/model") -> Update:
    msg = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=text,
    )
    return Update(update_id=1, message=msg)


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


class TestResolveChoice:
    """Typed arguments. `/model 2` and `/model gemma` ride the same code."""

    def test_a_number_is_a_position_in_the_chain(self) -> None:
        assert commands.resolve_choice(CHAIN, "2").model == "z-ai/glm-5.2:free"

    def test_numbering_is_one_based_to_match_what_model_prints(self) -> None:
        assert commands.resolve_choice(CHAIN, "1").model == "p/primary"

    def test_a_number_past_the_end_says_how_many_there_are(self) -> None:
        error = commands.resolve_choice(CHAIN, "9").error
        assert error is not None and "4" in error

    def test_zero_is_out_of_range(self) -> None:
        assert commands.resolve_choice(CHAIN, "0").error is not None

    def test_a_unique_fragment_resolves(self) -> None:
        assert commands.resolve_choice(CHAIN, "gemma").model == "google/gemma-4-31b-it:free"

    def test_matching_is_case_insensitive(self) -> None:
        assert commands.resolve_choice(CHAIN, "GEMMA").model == "google/gemma-4-31b-it:free"

    def test_an_ambiguous_fragment_asks_rather_than_guesses(self) -> None:
        """ "free" spans three entries here. Picking one silently is worse."""
        choice = commands.resolve_choice(CHAIN, "free")
        assert choice.model is None
        assert choice.error is not None

    def test_an_unknown_fragment_is_an_error(self) -> None:
        assert commands.resolve_choice(CHAIN, "claude").error is not None

    def test_an_unknown_model_points_at_pinning_by_id(self) -> None:
        """/model is where a new model's ID gets typed first, and it only knows .env."""
        error = commands.resolve_choice(CHAIN, "z-ai/glm-5.3-flashx").error or ""
        assert "/modellist" in error

    @pytest.mark.parametrize("word", ["auto", "off", "clear", "none", "default", "AUTO"])
    def test_the_auto_words_mean_no_pin(self, word: str) -> None:
        choice = commands.resolve_choice(CHAIN, word)
        assert choice.model is None
        assert choice.error is None


class TestPinKeyboard:
    def test_every_chain_entry_gets_a_button_plus_auto(self) -> None:
        rows = commands.pin_keyboard(CHAIN, None).inline_keyboard
        assert len(rows) == len(CHAIN) + 1

    def test_the_callback_data_carries_the_model_id(self) -> None:
        """Not an index: an index in a stale keyboard would pin the wrong model."""
        rows = commands.pin_keyboard(CHAIN, None).inline_keyboard
        assert rows[1][0].callback_data == "pin:z-ai/glm-5.2:free"

    def test_auto_is_marked_when_nothing_is_pinned(self) -> None:
        rows = commands.pin_keyboard(CHAIN, None).inline_keyboard
        assert "✓" in (rows[-1][0].text or "")

    def test_the_pinned_model_is_marked_and_auto_is_not(self) -> None:
        rows = commands.pin_keyboard(CHAIN, "openrouter/free").inline_keyboard
        marked = [row[0].text for row in rows if "✓" in (row[0].text or "")]
        assert marked == ["✓ 4. openrouter/free"]

    def test_a_model_too_long_for_callback_data_is_skipped_not_truncated(self) -> None:
        """A truncated ID would pin something else. 64 bytes is Telegram's cap."""
        long_name = "vendor/" + "x" * 60
        rows = commands.pin_keyboard([*CHAIN, long_name], None).inline_keyboard
        assert all(long_name not in (row[0].callback_data or "") for row in rows)
        assert len(rows) == len(CHAIN) + 1


class TestRenderChain:
    def test_without_a_pin_the_configured_order_is_shown(self) -> None:
        text = commands.render_chain(make_chain(), [], None, None)
        assert text.index("p/primary") < text.index("openrouter/free")

    def test_a_pin_moves_the_model_to_the_top(self) -> None:
        text = commands.render_chain(make_chain(), [], None, "openrouter/free")
        assert text.index("openrouter/free") < text.index("p/primary")

    def test_the_pinned_model_says_so(self) -> None:
        text = commands.render_chain(make_chain(), [], None, "openrouter/free")
        assert "pinned here" in text

    def test_the_vision_models_are_still_marked(self) -> None:
        text = commands.render_chain(make_chain(), ["p/primary"], None, None)
        assert "images" in text

    def test_a_catalogue_pin_is_named_and_the_primary_does_not_claim_the_lead(self) -> None:
        """led_by leaves the order alone for a model in no chain, so the text has to say it.

        Otherwise the list shows the paid primary as "retried before any
        fallback" in a chat where a pinned model leads and the primary is skipped.
        """
        text = commands.render_chain(make_chain(), [], None, "new/release")
        assert "<code>new/release</code> is pinned here" in text
        assert "retried before any fallback" not in text


class TestModelCommand:
    async def test_the_reply_carries_a_keyboard(self, database: Database, reply: AsyncMock) -> None:
        await commands.model(command(), context_for(database))
        assert reply.await_args.kwargs["reply_markup"] is not None

    async def test_a_typed_number_pins(self, database: Database, reply: AsyncMock) -> None:
        await commands.model(command("/model 4"), context_for(database, ["4"]))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "openrouter/free"

    async def test_a_typed_fragment_pins(self, database: Database, reply: AsyncMock) -> None:
        await commands.model(command("/model gemma"), context_for(database, ["gemma"]))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "google/gemma-4-31b-it:free"

    async def test_auto_clears_an_existing_pin(self, database: Database, reply: AsyncMock) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, "openrouter/free")

        await commands.model(command("/model auto"), context_for(database, ["auto"]))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None

    async def test_a_bad_argument_does_not_pin_anything(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await commands.model(command("/model claude"), context_for(database, ["claude"]))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None
        assert "matches" in reply.await_args.args[0]

    async def test_a_stale_pin_degrades_to_auto_on_read(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """A model can leave .env long after someone pinned it."""
        async with database.session() as db:
            await preferences.pin_model(db, 7, "withdrawn/model")

        await commands.model(command(), context_for(database))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None


class TestOnModelSelected:
    def tap(self, data: str, *, edit_error: Exception | None = None) -> MagicMock:
        update = MagicMock()
        update.callback_query.data = data
        update.callback_query.answer = AsyncMock()
        update.callback_query.edit_message_text = AsyncMock(side_effect=edit_error)
        update.effective_chat.id = 7
        return update

    async def test_a_tap_pins_the_model(self, database: Database) -> None:
        update = self.tap("pin:openrouter/free")

        await commands.on_model_selected(update, context_for(database))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "openrouter/free"

    async def test_the_callback_is_always_answered(self, database: Database) -> None:
        """An unanswered callback leaves a spinner on the button forever."""
        update = self.tap("pin:openrouter/free")
        await commands.on_model_selected(update, context_for(database))
        update.callback_query.answer.assert_awaited_once()

    async def test_the_message_is_edited_in_place(self, database: Database) -> None:
        update = self.tap("pin:openrouter/free")
        await commands.on_model_selected(update, context_for(database))
        update.callback_query.edit_message_text.assert_awaited_once()

    async def test_auto_clears_the_pin(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, "openrouter/free")

        await commands.on_model_selected(self.tap("pin:auto"), context_for(database))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None

    async def test_a_model_no_longer_in_the_chain_is_refused(self, database: Database) -> None:
        """A keyboard from before a .env change is still sitting in the chat."""
        update = self.tap("pin:withdrawn/model")

        await commands.on_model_selected(update, context_for(database))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None
        assert update.callback_query.answer.await_args.kwargs.get("show_alert") is True

    async def test_a_refused_tap_still_redraws_the_keyboard(self, database: Database) -> None:
        """Otherwise the stale buttons stay on screen and stay tappable."""
        update = self.tap("pin:withdrawn/model")
        await commands.on_model_selected(update, context_for(database))
        update.callback_query.edit_message_text.assert_awaited_once()

    async def test_repinning_the_same_model_is_not_an_error(self, database: Database) -> None:
        """Telegram rejects an edit that changes nothing. The user did nothing wrong."""
        async with database.session() as db:
            await preferences.pin_model(db, 7, "openrouter/free")

        update = self.tap("pin:openrouter/free", edit_error=BadRequest("Message is not modified"))
        await commands.on_model_selected(update, context_for(database))

        update.callback_query.answer.assert_awaited_once()

    async def test_a_real_edit_failure_still_propagates(self, database: Database) -> None:
        """Unparseable HTML is a bug to fix, not a condition to swallow."""
        update = self.tap(
            "pin:openrouter/free", edit_error=BadRequest("Can't parse entities: unclosed tag")
        )
        with pytest.raises(BadRequest):
            await commands.on_model_selected(update, context_for(database))

    async def test_a_callback_without_data_is_ignored(self, database: Database) -> None:
        update = MagicMock()
        update.callback_query.data = None
        update.callback_query.answer = AsyncMock()

        await commands.on_model_selected(update, context_for(database))

        update.callback_query.answer.assert_not_awaited()


def test_no_model_id_is_hardcoded_in_the_handler() -> None:
    """Hard rule: handlers index into the configured chain, they do not name models.

    The buttons carry model IDs, but they come from settings by way of the
    chain object. A literal here would survive a .env change and start lying.
    """
    import inspect

    body = inspect.getsource(commands)
    for banned in ("google/gemini", "z-ai/glm", "minimax/", "openrouter/free", "gemma-4"):
        assert banned not in body, f"{banned} is a model ID in handlers/"


class TestThePinReachesTheChain:
    """The pin is stored, read, and applied to the turn.

    Storing a pin that no turn ever reads is the same failure as a handler
    that is never registered: every unit test passes and the feature does
    nothing. This asserts the chain is actually re-headed.
    """

    class PinAware:
        """Records what it was asked to lead with."""

        def __init__(self) -> None:
            self.led_by_calls: list[str] = []

        @property
        def chain(self) -> list[str]:
            return list(CHAIN)

        def led_by(self, model: str) -> Any:
            self.led_by_calls.append(model)
            return self

        def without_walled(self) -> Any:
            return self

        def for_chat(self, chat_id: int) -> Any:
            return self

        def with_background(self, parts: tuple[str, ...]) -> Any:
            return self

        async def complete(self, messages: Any) -> Completion:
            return Completion(
                text="an answer",
                model="p/primary",
                provider="Test",
                prompt_tokens=1,
                completion_tokens=1,
                reasoning_tokens=0,
                cached_tokens=0,
            )

    def context_for(self, chain: Any, database: Database) -> MagicMock:
        context = MagicMock()
        context.bot.id = 42
        context.bot.username = "gptbot"
        context.bot.send_chat_action = AsyncMock()
        context.application.bot_data = {
            chat_handler.CHAIN_KEY: chain,
            chat_handler.DB_KEY: database,
            chat_handler.BUDGET_KEY: 8000,
            chat_handler.STREAM_KEY: False,
        }
        return context

    def turn(self) -> Update:
        msg = Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=User(id=7, first_name="T", is_bot=False),
            text="hello",
        )
        return Update(update_id=1, message=msg)

    async def test_a_pinned_chat_re_heads_the_chain(
        self, database: Database, reply: AsyncMock
    ) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, "openrouter/free")
        chain = self.PinAware()

        await chat_handler.respond(self.turn(), self.context_for(chain, database))

        assert chain.led_by_calls == ["openrouter/free"]

    async def test_an_unpinned_chat_leaves_the_chain_alone(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = self.PinAware()

        await chat_handler.respond(self.turn(), self.context_for(chain, database))

        assert chain.led_by_calls == []

    async def test_a_stale_pin_does_not_re_head_the_chain(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """It degrades to auto on read, so the turn runs in configured order."""
        async with database.session() as db:
            await preferences.pin_model(db, 7, "withdrawn/model")
        chain = self.PinAware()

        await chat_handler.respond(self.turn(), self.context_for(chain, database))

        assert chain.led_by_calls == []
        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None


class TestChoosingCollapsesTheList:
    """A choice made is not a choice offered, so the list goes away.

    Telegram has no disabled inline button, so "unclickable" is a button whose
    callback is answered and ignored. Answered rather than dropped: an
    unanswered callback leaves a spinner turning on the button forever.
    """

    async def test_tapping_auto_collapses_to_one_button(self, database: Database) -> None:
        update = TestOnModelSelected().tap("pin:auto")

        await commands.on_model_selected(update, context_for(database))

        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        assert [len(row) for row in markup.inline_keyboard] == [1]
        assert markup.inline_keyboard[0][0].text == "✓ Auto selected"

    async def test_the_collapsed_view_lists_no_choices(self, database: Database) -> None:
        update = TestOnModelSelected().tap("pin:auto")

        await commands.on_model_selected(update, context_for(database))

        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        data = [b.callback_data for row in markup.inline_keyboard for b in row]
        assert data == [commands.NOOP_DATA]

    async def test_the_collapsed_view_says_how_to_get_back(self, database: Database) -> None:
        """The keyboard is a dead end by design, so the text has to be the way out."""
        update = TestOnModelSelected().tap("pin:auto")

        await commands.on_model_selected(update, context_for(database))

        body = update.callback_query.edit_message_text.await_args.args[0]
        assert "/modellist" in body

    async def test_the_dead_button_does_nothing_but_is_answered(self, database: Database) -> None:
        update = TestOnModelSelected().tap(commands.NOOP_DATA)

        await commands.on_model_selected(update, context_for(database))

        update.callback_query.answer.assert_awaited_once()
        update.callback_query.edit_message_text.assert_not_awaited()

    async def test_the_dead_button_changes_no_state(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, "openrouter/free")

        await commands.on_model_selected(
            TestOnModelSelected().tap(commands.NOOP_DATA), context_for(database)
        )

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "openrouter/free"

    async def test_picking_a_model_collapses_too(self, database: Database) -> None:
        update = TestOnModelSelected().tap("pin:openrouter/free")

        await commands.on_model_selected(update, context_for(database))

        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        assert [len(row) for row in markup.inline_keyboard] == [1]
        assert markup.inline_keyboard[0][0].text == "✓ free selected"

    async def test_the_collapsed_view_names_the_pinned_model(self, database: Database) -> None:
        update = TestOnModelSelected().tap("pin:google/gemma-4-31b-it:free")

        await commands.on_model_selected(update, context_for(database))

        body = update.callback_query.edit_message_text.await_args.args[0]
        assert "google/gemma-4-31b-it:free" in body
        assert "pinned, tried first" in body

    async def test_a_refused_tap_keeps_the_list(self, database: Database) -> None:
        """Nothing was chosen, so hiding the choices would strand the user."""
        update = TestOnModelSelected().tap("pin:withdrawn/model")

        await commands.on_model_selected(update, context_for(database))

        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        assert len(markup.inline_keyboard) > 1

    async def test_a_typed_model_choice_collapses(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await commands.model(command("/model 4"), context_for(database, ["4"]))

        markup = reply.await_args.kwargs["reply_markup"]
        assert [len(row) for row in markup.inline_keyboard] == [1]

    async def test_a_bad_typed_argument_does_not_collapse(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """It chose nothing, so it gets the error and no keyboard at all."""
        await commands.model(command("/model claude"), context_for(database, ["claude"]))

        assert "matches" in reply.await_args.args[0]

    async def test_typed_auto_collapses_too(self, database: Database, reply: AsyncMock) -> None:
        """Same explicit choice, same answer."""
        await commands.model(command("/model auto"), context_for(database, ["auto"]))

        markup = reply.await_args.kwargs["reply_markup"]
        assert [len(row) for row in markup.inline_keyboard] == [1]

    async def test_a_bare_command_on_auto_still_opens_the_list(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Auto is the default state, so collapsing here would break the command."""
        await commands.model(command(), context_for(database))

        markup = reply.await_args.kwargs["reply_markup"]
        assert len(markup.inline_keyboard) > 1


class TestWhoMayPinAPaidModel:
    """Owner or a group admin for anything that spends (README), on /model too.

    Until 2026-10-26 neither /model path checked who was asking. Roles are
    stubbed as the label Telegram returns, "member", never as None: a test
    that stubbed None once hid that every member passed /modellist's check.
    """

    HEAD = "anthropic:claude-opus-5-5"
    PAID = "google/gemini-3.8-flash"
    FREE = "z-ai/glm-5.2:free"
    OWNER = 1
    MEMBER = 9
    GROUP = -100

    def context(self, database: Database, role: str, args: list[str] | None = None) -> MagicMock:
        from gptbot.core.identity import RoleCache
        from gptbot.llm.catalogue import Catalogue

        catalogue = MagicMock(spec=Catalogue)
        catalogue.free_model_ids = AsyncMock(return_value={self.FREE})
        roles = MagicMock(spec=RoleCache)
        roles.role_for = AsyncMock(return_value=role)
        context = MagicMock()
        context.args = args or []
        context.application.bot_data = {
            chat_handler.CHAIN_KEY: ModelChain(
                OpenRouterClient("k", client=httpx.AsyncClient()),
                chain=[self.HEAD, self.PAID, self.FREE],
                max_tokens=4000,
            ),
            chat_handler.DB_KEY: database,
            chat_handler.VISION_KEY: [],
            chat_handler.CATALOGUE_KEY: catalogue,
            chat_handler.ROLES_KEY: roles,
            chat_handler.OWNER_KEY: self.OWNER,
        }
        return context

    def typed(self, text: str, user_id: int) -> Update:
        msg = Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=self.GROUP, type=Chat.SUPERGROUP),
            from_user=User(id=user_id, first_name="T", is_bot=False),
            text=text,
        )
        return Update(update_id=1, message=msg)

    def tap(self, model: str, user_id: int) -> MagicMock:
        update = MagicMock()
        update.callback_query.data = f"pin:{model}"
        update.callback_query.answer = AsyncMock()
        update.callback_query.edit_message_text = AsyncMock()
        update.effective_chat.id = self.GROUP
        update.effective_chat.type = Chat.SUPERGROUP
        update.effective_user.id = user_id
        return update

    async def pinned(self, database: Database) -> str | None:
        async with database.session() as db:
            return await preferences.get_pinned_model(db, self.GROUP)

    async def test_a_member_may_not_type_a_paid_model_in(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await commands.model(
            self.typed("/model gemini", self.MEMBER),
            self.context(database, "member", ["gemini"]),
        )

        assert await self.pinned(database) is None
        assert reply.await_args.args[0] == commands.NOT_ALLOWED_TO_SPEND

    async def test_a_member_may_not_tap_a_paid_model_in(self, database: Database) -> None:
        update = self.tap(self.PAID, self.MEMBER)

        await commands.on_model_selected(update, self.context(database, "member"))

        assert await self.pinned(database) is None
        update.callback_query.answer.assert_awaited_once_with(
            commands.NOT_ALLOWED_TO_SPEND, show_alert=True
        )
        # The list stays, as for any refused tap.
        assert "Model chain" in update.callback_query.edit_message_text.await_args.args[0]

    async def test_a_claude_entry_spends_credit_and_needs_the_same(
        self, database: Database
    ) -> None:
        context = self.context(database, "member")
        chain = context.application.bot_data[chat_handler.CHAIN_KEY]
        context.application.bot_data[chat_handler.CHAIN_KEY] = chain.led_by(self.PAID)

        await commands.on_model_selected(self.tap(self.HEAD, self.MEMBER), context)

        assert await self.pinned(database) is None

    async def test_a_member_may_pin_a_free_model(self, database: Database) -> None:
        await commands.on_model_selected(
            self.tap(self.FREE, self.MEMBER), self.context(database, "member")
        )

        assert await self.pinned(database) == self.FREE

    async def test_a_member_may_go_back_to_auto_or_the_head(self, database: Database) -> None:
        await commands.on_model_selected(
            self.tap(self.HEAD, self.MEMBER), self.context(database, "member")
        )
        assert await self.pinned(database) == self.HEAD

        await commands.on_model_selected(
            self.tap("auto", self.MEMBER), self.context(database, "member")
        )
        assert await self.pinned(database) is None

    async def test_an_admin_may_pin_a_paid_model(self, database: Database) -> None:
        await commands.on_model_selected(
            self.tap(self.PAID, self.MEMBER), self.context(database, "admin")
        )

        assert await self.pinned(database) == self.PAID

    async def test_the_owner_may_pin_a_paid_model(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await commands.model(
            self.typed("/model gemini", self.OWNER),
            self.context(database, "member", ["gemini"]),
        )

        assert await self.pinned(database) == self.PAID


def test_model_names_both_efforts_when_claude_is_in_the_chain() -> None:
    chain = ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=["anthropic:claude-opus-5-5", "google/gemini-3.8-flash"],
        max_tokens=4000,
        reasoning_effort="low",
        claude_effort="high",
    )

    body = commands.render_chain(chain, [], None, None)

    assert "Effort: <code>high</code> for Claude, <code>low</code> for the rest" in body
    assert "cannot be disabled on the primary" not in body
