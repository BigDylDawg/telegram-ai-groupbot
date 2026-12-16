"""/modellist: the catalogue menu, its paging, and who may spend money with it."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from telegram import Chat, Message, Update, User

from gptbot.core.identity import RoleCache
from gptbot.db import preferences
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands
from gptbot.llm.catalogue import CATALOGUE_SORT, Catalogue, CatalogueModel
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import BASE_URL, OpenRouterClient

MODELS_URL = f"{BASE_URL}/models"
COMPLETIONS = f"{BASE_URL}/chat/completions"
CHAIN = ["cfg/primary", "cfg/free:free"]

OWNER = 111
STRANGER = 222


def catalogue_entry(model_id: str, prompt: str = "0", completion: str = "0") -> dict[str, Any]:
    return {
        "id": model_id,
        "name": model_id,
        "context_length": 100000,
        "pricing": {"prompt": prompt, "completion": completion},
        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
    }


def listing(*entries: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json={"data": list(entries)})


def model(model_id: str = "paid/one", free: bool = False) -> CatalogueModel:
    return CatalogueModel(
        id=model_id,
        name=model_id,
        input_price=0.0 if free else 1.0,
        output_price=0.0 if free else 2.0,
        context_length=1000,
        accepts_images=False,
    )


def completion_ok() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "paid/one",
            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 1e-06},
        },
    )


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


def context_for(
    database: Database,
    client: httpx.AsyncClient,
    *,
    owner_id: int | None = OWNER,
    roles: RoleCache | None = None,
) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: ModelChain(
            OpenRouterClient("k", client=client), chain=CHAIN, max_tokens=2048
        ),
        chat_handler.DB_KEY: database,
        chat_handler.VISION_KEY: [],
        chat_handler.CLIENT_KEY: OpenRouterClient("k", client=client),
        chat_handler.CATALOGUE_KEY: Catalogue(
            "k", max_input_price=2.0, max_output_price=5.0, client=client
        ),
        chat_handler.OWNER_KEY: owner_id,
        chat_handler.ROLES_KEY: roles,
    }
    return context


def command(chat_id: int = 7) -> Update:
    msg = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=Chat.PRIVATE),
        from_user=User(id=OWNER, first_name="T", is_bot=False),
        text="/modellist",
    )
    return Update(update_id=1, message=msg)


def tap(data: str, *, user_id: int = OWNER, private: bool = True, chat_id: int = 7) -> MagicMock:
    update = MagicMock()
    update.callback_query.data = data
    update.callback_query.answer = AsyncMock()
    update.callback_query.edit_message_text = AsyncMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = "private" if private else "supergroup"
    update.effective_user.id = user_id
    return update


class TestPaging:
    def models(self, count: int) -> list[CatalogueModel]:
        return [model(f"m/{i}", free=True) for i in range(count)]

    def test_a_short_list_has_no_navigation_row(self) -> None:
        rows = commands.modellist_keyboard(self.models(3), 0, None).inline_keyboard
        assert len(rows) == 3  # two model rows (2 + 1) plus Auto

    def test_models_are_two_to_a_row(self) -> None:
        rows = commands.modellist_keyboard(self.models(4), 0, None).inline_keyboard
        assert [len(row) for row in rows[:2]] == [2, 2]

    def test_an_odd_count_leaves_a_single_button_last(self) -> None:
        rows = commands.modellist_keyboard(self.models(5), 0, None).inline_keyboard
        assert [len(row) for row in rows[:3]] == [2, 2, 1]

    def test_a_long_list_pages(self) -> None:
        rows = commands.modellist_keyboard(self.models(20), 0, None).inline_keyboard
        model_rows = (commands.PAGE_SIZE + commands.COLUMNS - 1) // commands.COLUMNS
        assert len(rows) == model_rows + 2  # model rows, nav, Auto

    def test_navigation_stays_on_its_own_full_width_row(self) -> None:
        """Paging is not a model, so it must not be mistaken for one."""
        rows = commands.modellist_keyboard(self.models(30), 1, None).inline_keyboard
        assert all(button.callback_data.startswith("ml:page:") for button in rows[-2])

    def test_the_first_page_has_no_back_button(self) -> None:
        rows = commands.modellist_keyboard(self.models(20), 0, None).inline_keyboard
        assert "Back" not in " ".join(b.text or "" for b in rows[-2])

    def test_the_last_page_has_no_next_button(self) -> None:
        rows = commands.modellist_keyboard(self.models(20), 1, None).inline_keyboard
        assert "Next" not in " ".join(b.text or "" for b in rows[-2])

    def test_an_out_of_range_page_is_clamped_not_an_error(self) -> None:
        """A stale keyboard can name a page that no longer exists."""
        text = commands.render_modellist(self.models(20), 99, None)
        assert "page 2 of 2" in text

    def test_a_negative_page_is_clamped(self) -> None:
        assert "page 1 of 2" in commands.render_modellist(self.models(20), -5, None)

    def test_the_pinned_model_is_marked(self) -> None:
        """Every button, not the first of each row: at two-up the pin can be
        in either column, and checking column zero would miss half of them."""
        rows = commands.modellist_keyboard(self.models(3), 0, "m/1").inline_keyboard
        marked = [b.text for row in rows for b in row if "✓" in (b.text or "")]
        assert marked == ["✓ 1"]

    def test_a_pin_outside_the_list_is_named_above_it(self) -> None:
        """Otherwise nothing is ticked and the chat looks unpinned."""
        text = commands.render_modellist(self.models(3), 0, "new/release")
        assert "Pinned here: <code>new/release</code>" in text

    def test_a_pin_in_the_list_is_not_named_twice(self) -> None:
        assert "Pinned here" not in commands.render_modellist(self.models(3), 0, "m/1")

    def test_paging_data_is_distinct_from_the_model_keyboard(self) -> None:
        """One CallbackQueryHandler pattern must not claim the other's buttons."""
        rows = commands.modellist_keyboard(self.models(20), 0, None).inline_keyboard
        assert rows[0][0].callback_data.startswith(commands.ADOPT_PREFIX)
        assert commands.LIST_PREFIX not in commands.PIN_PREFIX


class TestTheCommand:
    @respx.mock
    async def test_it_lists_offerable_models(self, database: Database, reply: AsyncMock) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/a")))

        async with httpx.AsyncClient() as client:
            await commands.modellist(command(), context_for(database, client))

        assert "free/a" in reply.await_args.args[0]

    @respx.mock
    async def test_a_dead_catalogue_degrades_to_the_configured_chain(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """The command helps someone choose, and the chain is a valid answer."""
        respx.get(MODELS_URL).mock(return_value=httpx.Response(503))

        async with httpx.AsyncClient() as client:
            await commands.modellist(command(), context_for(database, client))

        assert "could not read the model catalogue" in reply.await_args.args[0]
        assert reply.await_args.kwargs["reply_markup"] is not None


class TestPinningByID:
    """`/modellist vendor/model`: any model the catalogue offers, by its ID.

    The menu ranks by intelligence index and a model with no score sorts below
    every scored one (111th and down, 2026-09-22), so a new release can only be
    pinned this way. Same gates, same spending rule, same smoke test as a tap.
    """

    def typed(
        self,
        database: Database,
        client: httpx.AsyncClient,
        argument: str,
        *,
        user_id: int = OWNER,
        owner_id: int | None = OWNER,
        group: bool = False,
    ) -> tuple[Update, MagicMock]:
        msg = Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.SUPERGROUP if group else Chat.PRIVATE),
            from_user=User(id=user_id, first_name="T", is_bot=False),
            text=f"/modellist {argument}",
        )
        context = context_for(database, client, owner_id=owner_id)
        context.args = argument.split()
        context.bot.send_chat_action = AsyncMock()
        return Update(update_id=1, message=msg), context

    async def pin_now(self, database: Database) -> str | None:
        async with database.session() as db:
            return await preferences.get_pinned_model(db, 7)

    @respx.mock
    async def test_the_owner_pins_a_paid_model_after_a_smoke_test(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("new/release", "0.000001", "0.000002"))
        )
        smoke = respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            update, context = self.typed(database, client, "new/release")
            await commands.modellist(update, context)

        assert await self.pin_now(database) == "new/release"
        assert smoke.call_count == 1
        # A real completion with no button spinner, so the chat shows typing.
        context.bot.send_chat_action.assert_awaited()

    @respx.mock
    async def test_the_smoke_test_is_counted_as_spend(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Billed like any completion, so the budget must see it: until 2026-11-24 it did not."""
        from sqlalchemy import select

        from gptbot.db.models import SMOKE, UsageRecord

        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("new/release", "0.000001", "0.000002"))
        )
        respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "new/release"))

        async with database.session() as db:
            row = (await db.execute(select(UsageRecord))).scalar_one()
        assert row.kind == SMOKE
        assert row.cost == pytest.approx(1e-06)
        assert row.chat_id == 7

    @respx.mock
    async def test_a_pin_reads_its_flex_tier_at_once(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Rather than leaving its first replies to wait an hour for the job."""
        import asyncio

        from gptbot.llm import flex as flex_module
        from gptbot.llm.flex import FlexRoutes

        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("new/release")))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())
        respx.get(f"{BASE_URL}/models/new/release/endpoints").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": {
                        "endpoints": [
                            {"tag": "maker/flex", "quantization": "unknown"},
                            {"tag": "maker", "quantization": "unknown"},
                        ]
                    }
                },
            )
        )
        routes = FlexRoutes(enabled=True)

        async with httpx.AsyncClient() as client:
            update, context = self.typed(database, client, "new/release")
            context.application.bot_data[chat_handler.FLEX_KEY] = routes
            await commands.modellist(update, context)
            await asyncio.gather(*flex_module._PENDING)  # noqa: SLF001

        assert routes.known() == {"new/release": ("maker/flex", "maker")}

    @respx.mock
    async def test_a_pin_collapses_to_the_choice_like_a_tap(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("new/release")))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "new/release"))

        markup = reply.await_args.kwargs["reply_markup"]
        assert [b.callback_data for row in markup.inline_keyboard for b in row] == [
            commands.NOOP_DATA
        ]
        assert "free chain sits" in reply.await_args.args[0]

    @respx.mock
    async def test_an_unlisted_id_is_refused_and_says_so(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("some/model")))
        smoke = respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "typo/modle"))

        assert await self.pin_now(database) is None
        assert smoke.call_count == 0
        said = reply.await_args.args[0]
        assert "lists no model" in said
        assert "<code>typo/modle</code>" in said

    @respx.mock
    async def test_the_typed_id_is_escaped(self, database: Database, reply: AsyncMock) -> None:
        """It goes back to the chat as HTML, and Telegram rejects a malformed reply."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("some/model")))

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "<b>oops"))

        assert "&lt;b&gt;oops" in reply.await_args.args[0]

    @respx.mock
    async def test_a_model_over_the_ceiling_is_refused_with_its_price(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("pricey/one", "0.000004", "0.00002"))
        )
        smoke = respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "pricey/one"))

        assert await self.pin_now(database) is None
        assert smoke.call_count == 0
        assert "$4.00/$20.00" in reply.await_args.args[0]

    @respx.mock
    async def test_a_router_is_refused(self, database: Database, reply: AsyncMock) -> None:
        """Priced at -1, it would otherwise clear every ceiling and route anywhere."""
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("openrouter/auto", "-1", "-1"))
        )

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "openrouter/auto"))

        assert await self.pin_now(database) is None
        assert "routes" in reply.await_args.args[0]

    @respx.mock
    async def test_a_batch_twin_is_refused(self, database: Database, reply: AsyncMock) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("vendor/model:batch")))

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "vendor/model:batch"))

        assert await self.pin_now(database) is None
        assert "Batch API" in reply.await_args.args[0]

    @respx.mock
    async def test_a_stranger_may_not_pin_a_paid_model(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("new/release", "0.000001", "0.000002"))
        )
        smoke = respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "new/release", user_id=STRANGER))

        assert await self.pin_now(database) is None
        # Refused before the smoke test, which would itself spend money.
        assert smoke.call_count == 0
        assert reply.await_args.args[0] == commands.NOT_ALLOWED_TO_SPEND

    @respx.mock
    async def test_with_no_owner_configured_nobody_may_spend(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("new/release", "0.000001", "0.000002"))
        )

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "new/release", owner_id=None))

        assert await self.pin_now(database) is None

    @respx.mock
    async def test_anyone_may_pin_a_free_model(self, database: Database, reply: AsyncMock) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("new/release:free")))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.modellist(
                *self.typed(database, client, "new/release:free", user_id=STRANGER)
            )

        assert await self.pin_now(database) == "new/release:free"

    @respx.mock
    async def test_a_model_that_does_not_answer_is_not_pinned(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Listed and priced is not callable: inkling was listed and 403."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("new/release")))
        respx.post(COMPLETIONS).mock(
            return_value=httpx.Response(403, json={"error": {"message": "no"}})
        )

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "new/release"))

        assert await self.pin_now(database) is None
        assert reply.await_args.args[0].startswith("Not pinned")

    @respx.mock
    async def test_the_catalogue_down_changes_nothing(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Could not check is not the same sentence as not listed."""
        respx.get(MODELS_URL).mock(return_value=httpx.Response(503))
        async with database.session() as db:
            await preferences.pin_model(db, 7, "cfg/free:free")

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "new/release"))

        assert await self.pin_now(database) == "cfg/free:free"
        assert reply.await_args.args[0] == commands.CATALOGUE_DOWN_FOR_ID

    @respx.mock
    async def test_case_is_forgiven_and_the_catalogues_spelling_stored(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """A stored pin must match the listing exactly, or the next turn drops it."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("z-ai/glm-5.3-flashx")))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.modellist(*self.typed(database, client, "Z-ai/GLM-5.3-FlashX"))

        assert await self.pin_now(database) == "z-ai/glm-5.3-flashx"

    @respx.mock
    async def test_a_configured_entry_pins_like_model_does(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Already in the chain and probed, so no smoke test, whoever asks for a free one."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("cfg/free:free")))
        smoke = respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.modellist(
                *self.typed(database, client, "cfg/free:free", user_id=STRANGER)
            )

        assert await self.pin_now(database) == "cfg/free:free"
        assert smoke.call_count == 0

    @respx.mock
    @pytest.mark.parametrize("entry", ["anthropic:claude-test", "cfg/paid"])
    @pytest.mark.parametrize("role", ["member", None])
    async def test_a_configured_entry_that_spends_needs_the_owner_or_an_admin(
        self, database: Database, reply: AsyncMock, entry: str, role: str | None
    ) -> None:
        """/model asked and this path did not, so anyone could pin the credit here."""
        respx.get(MODELS_URL).mock(
            # The server filters by price, so the free query answers only this.
            return_value=listing(catalogue_entry("cfg/free:free"))
        )
        roles = MagicMock()
        roles.__class__ = RoleCache
        roles.role_for = AsyncMock(return_value=role)

        async with httpx.AsyncClient() as client:
            update, context = self.typed(database, client, entry, user_id=STRANGER, group=True)
            context.application.bot_data[chat_handler.ROLES_KEY] = roles
            context.application.bot_data[chat_handler.CHAIN_KEY] = ModelChain(
                OpenRouterClient("k", client=client),
                chain=["cfg/primary", "anthropic:claude-test", "cfg/paid", "cfg/free:free"],
                max_tokens=2048,
            )
            await commands.modellist(update, context)
            assert await self.pin_now(database) is None
            assert reply.await_args.args[0] == commands.NOT_ALLOWED_TO_SPEND

            roles.role_for = AsyncMock(return_value="admin")
            await commands.modellist(update, context)

        assert await self.pin_now(database) == entry

    def test_the_menu_says_how(self) -> None:
        """Nothing else tells anyone the typed form exists."""
        body = commands.render_modellist([model("m/1", free=True)], 0, None)
        assert "/modellist followed by its ID" in body


class TestWhoMayPinAPaidModel:
    @respx.mock
    async def test_the_owner_may(self, database: Database) -> None:
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("paid/one", "0.000001", "0.000002"))
        )
        respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(
                tap(f"{commands.ADOPT_PREFIX}paid/one"), context_for(database, client)
            )

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "paid/one"

    @respx.mock
    async def test_a_stranger_in_a_direct_chat_may_not(self, database: Database) -> None:
        """A direct chat has no administrators, so only the owner qualifies."""
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("paid/one", "0.000001", "0.000002"))
        )
        update = tap(f"{commands.ADOPT_PREFIX}paid/one", user_id=STRANGER)

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None
        assert update.callback_query.answer.await_args.kwargs.get("show_alert") is True

    @respx.mock
    async def test_a_group_admin_may(self, database: Database) -> None:
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("paid/one", "0.000001", "0.000002"))
        )
        respx.post(COMPLETIONS).mock(return_value=completion_ok())
        roles = MagicMock()
        roles.__class__ = RoleCache
        roles.role_for = AsyncMock(return_value="admin")
        update = tap(f"{commands.ADOPT_PREFIX}paid/one", user_id=STRANGER, private=False)

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client, roles=roles))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "paid/one"

    @respx.mock
    @pytest.mark.parametrize("role", ["member", "restricted", None])
    async def test_an_ordinary_group_member_may_not(
        self, database: Database, role: str | None
    ) -> None:
        """With the role getChatMember really returns, not only None.

        Stubbed as None alone, this passed for three weeks while every member
        could pin paid models: "member" was one of the admin roles.
        """
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("paid/one", "0.000001", "0.000002"))
        )
        roles = MagicMock()
        roles.__class__ = RoleCache
        roles.role_for = AsyncMock(return_value=role)
        update = tap(f"{commands.ADOPT_PREFIX}paid/one", user_id=STRANGER, private=False)

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client, roles=roles))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None

    @respx.mock
    async def test_anyone_may_pin_a_free_model(self, database: Database) -> None:
        """The gate is about spending money, not about who may choose."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())
        update = tap(f"{commands.ADOPT_PREFIX}free/one", user_id=STRANGER)

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "free/one"

    @respx.mock
    async def test_with_no_owner_configured_nobody_may_spend(self, database: Database) -> None:
        """Fails closed. Unset means the feature is off, not open to everyone."""
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("paid/one", "0.000001", "0.000002"))
        )
        update = tap(f"{commands.ADOPT_PREFIX}paid/one", user_id=OWNER)

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client, owner_id=None))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None


class TestTheSmokeTest:
    @respx.mock
    async def test_a_model_that_does_not_answer_is_not_pinned(self, database: Database) -> None:
        """Listed and priced does not mean callable: inkling was listed and 403."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        respx.post(COMPLETIONS).mock(
            return_value=httpx.Response(403, json={"error": {"message": "no"}})
        )
        update = tap(f"{commands.ADOPT_PREFIX}free/one")

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None

    @respx.mock
    async def test_the_user_is_told_why_it_was_not_pinned(self, database: Database) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        respx.post(COMPLETIONS).mock(
            return_value=httpx.Response(403, json={"error": {"message": "no"}})
        )
        update = tap(f"{commands.ADOPT_PREFIX}free/one")

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        body = update.callback_query.edit_message_text.await_args.args[0]
        assert "Not pinned <code>free/one</code>: it did not answer." in body

    @respx.mock
    async def test_the_callback_is_answered_exactly_once(self, database: Database) -> None:
        """Telegram takes one answer per callback, so the reason cannot be a second.

        Until 2026-09-22 a failed smoke test answered twice: "Checking" and then
        the reason as an alert. The second call fails in production, which
        turned every refused pin into the generic apology.
        """
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        respx.post(COMPLETIONS).mock(
            return_value=httpx.Response(403, json={"error": {"message": "no"}})
        )
        update = tap(f"{commands.ADOPT_PREFIX}free/one")

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        update.callback_query.answer.assert_awaited_once()

    @respx.mock
    async def test_a_model_no_longer_offered_is_refused(self, database: Database) -> None:
        """A keyboard from before the catalogue moved under it."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        update = tap(f"{commands.ADOPT_PREFIX}withdrawn/model")

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None
        assert update.callback_query.answer.await_args.kwargs.get("show_alert") is True

    @respx.mock
    async def test_paging_does_not_call_a_model(self, database: Database) -> None:
        """Turning a page is not adopting anything and must never spend."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        route = respx.post(COMPLETIONS).mock(return_value=completion_ok())

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(
                tap(f"{commands.PAGE_PREFIX}1"), context_for(database, client)
            )

        assert route.call_count == 0


class TestACataloguePinSurvivesTheTurn:
    """The path that ties /modellist to an actual reply.

    A pin from the catalogue is in no configured chain, so Phase 7's
    validation would have deleted it on the next message and led_by would have
    left the chain untouched. Both are asserted here rather than assumed.
    """

    def turn(self) -> Update:
        msg = Message(
            message_id=2,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=User(id=OWNER, first_name="T", is_bot=False),
            text="hello",
        )
        return Update(update_id=2, message=msg)

    def chat_context(self, database: Database, client: httpx.AsyncClient, chain: Any) -> MagicMock:
        context = MagicMock()
        context.bot.id = 42
        context.bot.username = "gptbot"
        context.bot.send_chat_action = AsyncMock()
        context.application.bot_data = {
            chat_handler.CHAIN_KEY: chain,
            chat_handler.DB_KEY: database,
            chat_handler.BUDGET_KEY: 8000,
            chat_handler.STREAM_KEY: False,
            chat_handler.CATALOGUE_KEY: Catalogue(
                "k", max_input_price=2.0, max_output_price=5.0, client=client
            ),
            chat_handler.BUDGET_USD_KEY: 60.0,
        }
        return context

    @respx.mock
    async def test_the_pin_is_not_deleted_as_stale(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("cat/pick")))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())
        async with database.session() as db:
            await preferences.pin_model(db, 7, "cat/pick")

        async with httpx.AsyncClient() as client:
            chain = ModelChain(OpenRouterClient("k", client=client), chain=CHAIN, max_tokens=2048)
            await chat_handler.respond(self.turn(), self.chat_context(database, client, chain))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "cat/pick"

    @respx.mock
    async def test_the_pinned_model_actually_leads_the_request(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("cat/pick")))
        route = respx.post(COMPLETIONS).mock(return_value=completion_ok())
        async with database.session() as db:
            await preferences.pin_model(db, 7, "cat/pick")

        async with httpx.AsyncClient() as client:
            chain = ModelChain(OpenRouterClient("k", client=client), chain=CHAIN, max_tokens=2048)
            await chat_handler.respond(self.turn(), self.chat_context(database, client, chain))

        import json as _json

        sent = _json.loads(route.calls[0].request.content)["models"]
        assert sent == ["cat/pick"]

    @respx.mock
    async def test_a_pin_the_menu_does_not_show_survives_and_leads(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Checked against the menu's fifty, a pin typed by ID died on the next message.

        The menu ranks by intelligence index and a new release has no score, so
        the model most worth typing in is exactly the one the menu leaves out.
        """
        respx.get(MODELS_URL, params__contains={"sort": CATALOGUE_SORT}).mock(
            return_value=listing(catalogue_entry("ranked/model"))
        )
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("ranked/model"), catalogue_entry("new/release"))
        )
        route = respx.post(COMPLETIONS).mock(return_value=completion_ok())
        async with database.session() as db:
            await preferences.pin_model(db, 7, "new/release")

        async with httpx.AsyncClient() as client:
            chain = ModelChain(OpenRouterClient("k", client=client), chain=CHAIN, max_tokens=2048)
            await chat_handler.respond(self.turn(), self.chat_context(database, client, chain))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "new/release"
        assert json.loads(route.calls[0].request.content)["models"] == ["new/release"]

    @respx.mock
    async def test_a_withdrawn_catalogue_pin_degrades_to_auto(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Gone from the catalogue is one of the three ways a pin goes stale."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("something/else")))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())
        async with database.session() as db:
            await preferences.pin_model(db, 7, "cat/gone")

        async with httpx.AsyncClient() as client:
            chain = ModelChain(OpenRouterClient("k", client=client), chain=CHAIN, max_tokens=2048)
            await chat_handler.respond(self.turn(), self.chat_context(database, client, chain))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None

    @respx.mock
    async def test_an_unreachable_catalogue_keeps_the_pin(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Not being able to check is not evidence against."""
        respx.get(MODELS_URL).mock(return_value=httpx.Response(503))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())
        async with database.session() as db:
            await preferences.pin_model(db, 7, "cat/pick")

        async with httpx.AsyncClient() as client:
            chain = ModelChain(OpenRouterClient("k", client=client), chain=CHAIN, max_tokens=2048)
            await chat_handler.respond(self.turn(), self.chat_context(database, client, chain))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "cat/pick"


class TestEveryMenuKeepsACataloguePin:
    """Opening a menu must not clear a pin that a turn would have honoured.

    Until 2026-09-22 /model validated its pin against the configured chain
    alone, so opening it deleted any pin made from the catalogue, and
    /modellist did the same whenever the catalogue was unreachable.
    """

    async def pinned(self, database: Database, model_id: str = "cat/pick") -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, model_id)

    async def pin_now(self, database: Database) -> str | None:
        async with database.session() as db:
            return await preferences.get_pinned_model(db, 7)

    @respx.mock
    async def test_opening_model_keeps_it(self, database: Database, reply: AsyncMock) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("cat/pick")))
        await self.pinned(database)

        async with httpx.AsyncClient() as client:
            await commands.model(command(), context_for(database, client))

        assert await self.pin_now(database) == "cat/pick"

    @respx.mock
    async def test_model_says_the_pin_leads_not_the_primary(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("cat/pick")))
        await self.pinned(database)

        async with httpx.AsyncClient() as client:
            await commands.model(command(), context_for(database, client))

        body = reply.await_args.args[0]
        assert "cat/pick" in body
        assert "retried before any fallback" not in body

    @respx.mock
    async def test_model_still_clears_a_pin_the_catalogue_dropped(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Keeping a live pin is not the same as keeping every pin."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("something/else")))
        await self.pinned(database, "cat/gone")

        async with httpx.AsyncClient() as client:
            await commands.model(command(), context_for(database, client))

        assert await self.pin_now(database) is None

    @respx.mock
    async def test_opening_modellist_with_the_catalogue_down_keeps_it(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Not being able to check is not evidence against."""
        respx.get(MODELS_URL).mock(return_value=httpx.Response(503))
        await self.pinned(database)

        async with httpx.AsyncClient() as client:
            await commands.modellist(command(), context_for(database, client))

        assert await self.pin_now(database) == "cat/pick"

    @respx.mock
    async def test_modellist_keeps_and_names_a_pin_it_does_not_list(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL, params__contains={"sort": CATALOGUE_SORT}).mock(
            return_value=listing(catalogue_entry("ranked/model"))
        )
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("ranked/model"), catalogue_entry("new/release"))
        )
        await self.pinned(database, "new/release")

        async with httpx.AsyncClient() as client:
            await commands.modellist(command(), context_for(database, client))

        assert await self.pin_now(database) == "new/release"
        assert "Pinned here: <code>new/release</code>" in reply.await_args.args[0]


class TestACataloguePinAndImages:
    """A catalogue pin's image support comes from the catalogue, not settings.

    LLM_VISION_MODELS lists configured chain entries, and a catalogue pin is in
    no chain, so filtering on that setting alone strips a vision-capable pin
    from every image turn. /modellist would then mark a model "images", the
    user would pin it, and every photo would silently go somewhere else.
    """

    def entry_with_images(self, model_id: str) -> dict[str, Any]:
        body = catalogue_entry(model_id)
        body["architecture"]["input_modalities"] = ["text", "image"]
        return body

    def photo_turn(self) -> Update:
        from telegram import PhotoSize

        msg = Message(
            message_id=3,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=User(id=OWNER, first_name="T", is_bot=False),
            photo=(PhotoSize(file_id="f", file_unique_id="u", width=8, height=8, file_size=64),),
            caption="what is this?",
        )
        return Update(update_id=3, message=msg)

    def chat_context(
        self, database: Database, client: httpx.AsyncClient, chain: Any, vision: list[str]
    ) -> MagicMock:
        context = MagicMock()
        context.bot.id = 42
        context.bot.username = "gptbot"
        context.bot.send_chat_action = AsyncMock()
        context.application.bot_data = {
            chat_handler.CHAIN_KEY: chain,
            chat_handler.DB_KEY: database,
            chat_handler.BUDGET_KEY: 8000,
            chat_handler.STREAM_KEY: False,
            chat_handler.VISION_KEY: vision,
            chat_handler.CATALOGUE_KEY: Catalogue(
                "k", max_input_price=2.0, max_output_price=5.0, client=client
            ),
            chat_handler.BUDGET_USD_KEY: 60.0,
        }
        return context

    @pytest.fixture(autouse=True)
    def _tiny_image(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Skip the Telegram download: this is about chain selection, not files."""

        async def fake_read(message: Any, attachment: Any) -> Any:
            from gptbot.core.attachments import Extracted

            # ok is a property derived from error, not a field.
            return Extracted(image_data_url="data:image/png;base64,AAA")

        monkeypatch.setattr(chat_handler, "_read_attachment", fake_read)

    @respx.mock
    async def test_a_vision_capable_catalogue_pin_survives_an_image_turn(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(self.entry_with_images("cat/sees")))
        route = respx.post(COMPLETIONS).mock(return_value=completion_ok())
        async with database.session() as db:
            await preferences.pin_model(db, 7, "cat/sees")

        async with httpx.AsyncClient() as client:
            chain = ModelChain(OpenRouterClient("k", client=client), chain=CHAIN, max_tokens=2048)
            await chat_handler.respond(
                self.photo_turn(), self.chat_context(database, client, chain, ["cfg/free:free"])
            )

        import json as _json

        assert _json.loads(route.calls[0].request.content)["models"][0] == "cat/sees"

    @respx.mock
    async def test_a_text_only_catalogue_pin_is_still_dropped(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """The control. An answer beats a refusal, so a text-only pin loses."""
        # The configured free entry is listed too, as it is in production, so
        # there is something for the filter to fall back to. Without it the
        # chain empties and the turn refuses, which is correct but is a
        # different case from the one under test.
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("cat/textonly"), catalogue_entry("cfg/free:free"))
        )
        route = respx.post(COMPLETIONS).mock(return_value=completion_ok())
        async with database.session() as db:
            await preferences.pin_model(db, 7, "cat/textonly")

        async with httpx.AsyncClient() as client:
            chain = ModelChain(OpenRouterClient("k", client=client), chain=CHAIN, max_tokens=2048)
            await chat_handler.respond(
                self.photo_turn(), self.chat_context(database, client, chain, ["cfg/free:free"])
            )

        import json as _json

        assert "cat/textonly" not in _json.loads(route.calls[0].request.content)["models"]


class TestShortLabels:
    """Two columns only fit if the vendor prefix comes off.

    Measured against the live catalogue: full labels ran 24 to 51 characters
    and a phone gives roughly 18 to 20 per button at two-up, so the price came
    off too. Both still appear in the message body directly above.
    """

    def make(self, *ids: str) -> list[CatalogueModel]:
        return [
            CatalogueModel(
                id=i,
                name=i,
                input_price=0.0,
                output_price=0.0,
                context_length=1,
                accepts_images=False,
            )
            for i in ids
        ]

    def test_the_vendor_prefix_is_dropped(self) -> None:
        page = self.make("openai/gpt-5.6-luna", "z-ai/glm-5.3-flash")
        assert commands.short_label(page[0], page) == "gpt-5.6-luna"

    def test_a_model_with_no_prefix_is_unchanged(self) -> None:
        page = self.make("openrouter/free")
        assert commands.short_label(page[0], page) == "free"

    def test_twins_on_one_page_keep_their_full_ids(self) -> None:
        """Two identical buttons are unusable even though their data differs."""
        page = self.make("vendor-a/glm-5.3", "vendor-b/glm-5.3")
        assert commands.short_label(page[0], page) == "vendor-a/glm-5.3"
        assert commands.short_label(page[1], page) == "vendor-b/glm-5.3"

    def test_a_twin_on_another_page_does_not_shorten_this_one(self) -> None:
        page = self.make("vendor-a/glm-5.3")
        assert commands.short_label(page[0], page) == "glm-5.3"

    def test_the_button_carries_the_full_id_whatever_the_label(self) -> None:
        """The label is for reading; the callback data is what pins."""
        models = self.make("deepseek/deepseek-v4-flash-0731")
        rows = commands.modellist_keyboard(models, 0, None).inline_keyboard
        assert rows[0][0].callback_data == "ml:pin:deepseek/deepseek-v4-flash-0731"
        assert rows[0][0].text == "deepseek-v4-flash-0731"

    def test_the_price_stays_in_the_body(self) -> None:
        models = [
            CatalogueModel(
                id="v/m",
                name="m",
                input_price=0.75,
                output_price=3.75,
                context_length=1,
                accepts_images=False,
            )
        ]
        body = commands.render_modellist(models, 0, None)
        rows = commands.modellist_keyboard(models, 0, None).inline_keyboard
        assert "$0.75/$3.75" in body
        assert "$" not in (rows[0][0].text or "")

    def test_the_pin_mark_survives_shortening(self) -> None:
        page = self.make("vendor/thing")
        rows = commands.modellist_keyboard(page, 0, "vendor/thing").inline_keyboard
        assert rows[0][0].text == "✓ thing"


class TestModellistAuto:
    """Auto inside /modellist, which used to be handled by the wrong menu."""

    @respx.mock
    async def test_auto_collapses_the_catalogue_list(self, database: Database) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        async with database.session() as db:
            await preferences.pin_model(db, 7, "free/one")
        update = tap(commands.LIST_AUTO_DATA)

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        assert [b.callback_data for row in markup.inline_keyboard for b in row] == [
            commands.NOOP_DATA
        ]

    @respx.mock
    async def test_auto_clears_the_pin(self, database: Database) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        async with database.session() as db:
            await preferences.pin_model(db, 7, "free/one")

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(
                tap(commands.LIST_AUTO_DATA), context_for(database, client)
            )

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None

    @respx.mock
    async def test_auto_works_with_the_catalogue_down(self, database: Database) -> None:
        """Going back to the configured chain must not need an endpoint to be up."""
        respx.get(MODELS_URL).mock(return_value=httpx.Response(503))
        async with database.session() as db:
            await preferences.pin_model(db, 7, "free/one")
        update = tap(commands.LIST_AUTO_DATA)

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) is None
        update.callback_query.edit_message_text.assert_awaited_once()

    def test_the_auto_button_is_claimed_by_this_menu(self) -> None:
        """With pin: it matched the /model handler, which redrew this message
        as the chain view, so tapping Auto changed which menu you were in."""
        assert commands.LIST_AUTO_DATA.startswith(commands.LIST_PREFIX)
        assert not commands.LIST_AUTO_DATA.startswith(commands.PIN_PREFIX)


class TestModellistCollapsesOnChoice:
    """Adopting a model from the catalogue collapses the list, like Auto does.

    Only on a real choice, though. A rejected tap, a refused paid pin and a
    failed smoke test all changed nothing, and hiding the list would leave the
    user on a dead button with the same pin they started with.
    """

    @respx.mock
    async def test_a_successful_adoption_collapses(self, database: Database) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())
        update = tap(f"{commands.ADOPT_PREFIX}free/one")

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        assert [b.callback_data for row in markup.inline_keyboard for b in row] == [
            commands.NOOP_DATA
        ]
        assert markup.inline_keyboard[0][0].text == "✓ one selected"

    @respx.mock
    async def test_a_failed_smoke_test_keeps_the_list(self, database: Database) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        respx.post(COMPLETIONS).mock(
            return_value=httpx.Response(403, json={"error": {"message": "no"}})
        )
        update = tap(f"{commands.ADOPT_PREFIX}free/one")

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        data = [b.callback_data for row in markup.inline_keyboard for b in row]
        assert commands.NOOP_DATA not in data

    @respx.mock
    async def test_a_refused_paid_pin_keeps_the_list(self, database: Database) -> None:
        respx.get(MODELS_URL).mock(
            return_value=listing(catalogue_entry("paid/one", "0.000001", "0.000002"))
        )
        update = tap(f"{commands.ADOPT_PREFIX}paid/one", user_id=STRANGER)

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        data = [b.callback_data for row in markup.inline_keyboard for b in row]
        assert commands.NOOP_DATA not in data

    @respx.mock
    async def test_paging_keeps_the_list(self, database: Database) -> None:
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        update = tap(f"{commands.PAGE_PREFIX}0")

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        markup = update.callback_query.edit_message_text.await_args.kwargs["reply_markup"]
        data = [b.callback_data for row in markup.inline_keyboard for b in row]
        assert commands.NOOP_DATA not in data

    @respx.mock
    async def test_the_collapsed_view_explains_a_catalogue_pin(self, database: Database) -> None:
        """It is in no configured chain, so the fallbacks cannot be listed here."""
        respx.get(MODELS_URL).mock(return_value=listing(catalogue_entry("free/one")))
        respx.post(COMPLETIONS).mock(return_value=completion_ok())
        update = tap(f"{commands.ADOPT_PREFIX}free/one")

        async with httpx.AsyncClient() as client:
            await commands.on_modellist_action(update, context_for(database, client))

        body = update.callback_query.edit_message_text.await_args.args[0]
        assert "free/one" in body
        assert "free chain sits" in body
