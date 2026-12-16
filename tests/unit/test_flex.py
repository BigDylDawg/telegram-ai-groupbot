"""Flex tiers: which endpoints count, what rides on a request, and the job that reads them.

The endpoint shapes are OpenRouter's /models/{id}/endpoints as read on
2026-11-24 for the models this bot had used.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import respx

from gptbot import bot
from gptbot.db import preferences
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.chain import PRIMARY_ATTEMPTS, ModelChain
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.errors import CatalogueUnavailable
from gptbot.llm.flex import FlexRoutes, flex_order, wants_endpoints
from tests.unit.test_search import make_settings
from tests.unit.test_search_chain import (
    CHAIN,
    ENDPOINT,
    SEARCH,
    answer,
    asks_to_search,
    body_of,
    drain,
    no_sleep,
    search_found,
    throttled,
)


def endpoint(tag: str, quantization: str = "unknown") -> dict[str, Any]:
    return {"tag": tag, "quantization": quantization, "pricing": {"prompt": "0.000001"}}


CARBON = [
    endpoint("google-ai-studio/flex"),
    endpoint("google-vertex/global"),
    endpoint("google-ai-studio"),
    endpoint("google-vertex/global/priority"),
    endpoint("google-ai-studio/priority"),
]
# GLM 5.3 as listed: its one flex endpoint a four-bit copy, most others not.
GLM = [
    endpoint("deepinfra/fp4/flex", "fp4"),
    endpoint("deepinfra/fp4", "fp4"),
    endpoint("z-ai", "unknown"),
    endpoint("novita/fp8", "fp8"),
]


class TestWhichFlexEndpointsCount:
    def test_the_providers_own_flex_tier_first_then_its_standard_one(self) -> None:
        assert flex_order(CARBON) == ("google-ai-studio/flex", "google-ai-studio")

    def test_several_providers_each_bring_their_own(self) -> None:
        listing = [
            endpoint("google-ai-studio/flex"),
            endpoint("google-vertex/global/flex"),
            endpoint("google-ai-studio"),
            endpoint("google-vertex/global"),
        ]
        assert flex_order(listing) == (
            "google-ai-studio/flex",
            "google-vertex/global/flex",
            "google-ai-studio",
            "google-vertex/global",
        )

    def test_a_flex_copy_quantised_below_the_model_is_refused(self) -> None:
        assert flex_order(GLM) == ()

    def test_a_flex_endpoint_whose_provider_has_no_standard_tier_is_refused(self) -> None:
        assert flex_order([endpoint("particle-ai/us/flex"), endpoint("z-ai")]) == ()

    def test_no_flex_tier_is_no_order(self) -> None:
        assert flex_order([endpoint("xai"), endpoint("xai/priority")]) == ()
        assert flex_order([]) == ()

    def test_free_models_routers_and_claude_are_never_read(self) -> None:
        assert wants_endpoints("google/gemini-4-carbon")
        assert not wants_endpoints("z-ai/glm-5.2:free")
        assert not wants_endpoints("openrouter/free")
        assert not wants_endpoints("anthropic:claude-opus-5-5")


class TestTheRoutes:
    def test_off_nothing_rides_on_a_request(self) -> None:
        routes = FlexRoutes(enabled=False)
        routes.update({"g/carbon": ("google-ai-studio/flex", "google-ai-studio")})
        assert routes.order_for(["g/carbon"]) == ()

    def test_a_batch_carries_every_listed_models_tags_once(self) -> None:
        routes = FlexRoutes(enabled=True)
        routes.update({"a/one": ("x/flex", "x"), "b/two": ("y/flex", "y", "x")})
        assert routes.order_for(["a/one", "free/one", "b/two"]) == ("x/flex", "x", "y/flex", "y")
        assert routes.order_for(["free/one"]) == ()

    def test_a_model_that_lost_its_tier_is_forgotten_and_the_rest_kept(self) -> None:
        routes = FlexRoutes(enabled=True)
        routes.update({"a/one": ("x/flex", "x"), "b/two": ("y/flex", "y")})
        routes.update({"a/one": ()})
        assert routes.known() == {"b/two": ("y/flex", "y")}


def flexing_chain(enabled: bool = True) -> ModelChain:
    routes = FlexRoutes(enabled=enabled)
    routes.update({"tools/primary": ("google-ai-studio/flex", "google-ai-studio")})
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=CHAIN,
        max_tokens=2048,
        sleep=no_sleep,
        flex=routes,
    ).with_search(SEARCH, frozenset({"tools/primary"}))


ORDER = {"order": ["google-ai-studio/flex", "google-ai-studio"], "allow_fallbacks": True}


class TestARequestAsksForFlex:
    @respx.mock
    async def test_the_ask_the_search_and_the_answer_all_do(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(), search_found(), answer()]

        await drain(flexing_chain().for_chat(7))

        assert [body_of(call).get("provider") for call in route.calls] == [ORDER] * 3

    @respx.mock
    async def test_a_pinned_model_with_a_tier_gets_its_own(self) -> None:
        routes = FlexRoutes(enabled=True)
        routes.update({"free/one": ("deepinfra/flex", "deepinfra")})
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=CHAIN,
            max_tokens=2048,
            sleep=no_sleep,
            flex=routes,
        ).led_by("free/one")
        route = respx.post(ENDPOINT).mock(return_value=answer(model="free/one"))

        await drain(chain)

        assert body_of(route.calls[0])["provider"]["order"] == ["deepinfra/flex", "deepinfra"]

    @respx.mock
    async def test_a_batch_with_no_tier_names_none(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [throttled()] * PRIMARY_ATTEMPTS + [answer(model="free/one")]

        await drain(flexing_chain())

        assert body_of(route.calls[0])["provider"] == ORDER
        assert "provider" not in body_of(route.calls[-1])

    @respx.mock
    async def test_switched_off_nothing_does(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer())

        await drain(flexing_chain(enabled=False))

        assert "provider" not in body_of(route.calls[0])


class TestTheJob:
    def context(self, catalogue: Any, routes: FlexRoutes, chain: Any) -> MagicMock:
        context = MagicMock()
        context.application.bot_data = {
            chat_handler.CATALOGUE_KEY: catalogue,
            chat_handler.FLEX_KEY: routes,
            chat_handler.CHAIN_KEY: chain,
        }
        return context

    def chain(self) -> ModelChain:
        return ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=["google/gemini-4-carbon", "z-ai/glm-5.2:free", "openrouter/free"],
            max_tokens=2048,
        )

    async def test_it_reads_the_chains_paid_models_and_keeps_a_failed_read(self) -> None:
        routes = FlexRoutes(enabled=True)
        routes.update({"x-ai/grok-4.7": ("xai/flex", "xai")})
        catalogue = MagicMock(spec=Catalogue)
        catalogue.endpoints = AsyncMock(return_value=CARBON)

        await bot._refresh_flex_routes(self.context(catalogue, routes, self.chain()))  # noqa: SLF001

        catalogue.endpoints.assert_awaited_once_with("google/gemini-4-carbon")
        assert routes.known() == {
            "google/gemini-4-carbon": ("google-ai-studio/flex", "google-ai-studio"),
            "x-ai/grok-4.7": ("xai/flex", "xai"),
        }

    async def test_an_unreachable_listing_keeps_what_was_known(self) -> None:
        routes = FlexRoutes(enabled=True)
        routes.update({"google/gemini-4-carbon": ("google-ai-studio/flex", "google-ai-studio")})
        catalogue = MagicMock(spec=Catalogue)
        catalogue.endpoints = AsyncMock(side_effect=CatalogueUnavailable("down"))

        await bot._refresh_flex_routes(self.context(catalogue, routes, self.chain()))  # noqa: SLF001

        assert "google/gemini-4-carbon" in routes.known()

    async def test_a_pinned_model_is_read_too(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, -100, "x-ai/grok-4.7")
            await preferences.pin_model(db, -200, "z-ai/glm-5.2:free")
        routes = FlexRoutes(enabled=True)
        catalogue = MagicMock(spec=Catalogue)
        catalogue.endpoints = AsyncMock(return_value=CARBON)
        context = self.context(catalogue, routes, self.chain())
        context.application.bot_data[chat_handler.DB_KEY] = database

        await bot._refresh_flex_routes(context)  # noqa: SLF001

        read = sorted(call.args[0] for call in catalogue.endpoints.await_args_list)
        assert read == ["google/gemini-4-carbon", "x-ai/grok-4.7"]

    def test_on_the_job_is_scheduled_and_the_routes_shared(self) -> None:
        """The chain must hold the very routes the job fills: as first deployed,
        the setting this replaced was built and never handed to the chain."""
        app = bot.build(make_settings(llm_prefer_flex=True))
        routes = app.bot_data[chat_handler.FLEX_KEY]
        assert isinstance(routes, FlexRoutes) and routes.enabled
        chain = app.bot_data[chat_handler.CHAIN_KEY]
        assert chain._flex is routes  # noqa: SLF001
        assert chain.for_chat(7).led_by(chain.primary)._flex is routes  # noqa: SLF001
        assert app.job_queue is not None
        assert any("flex" in (job.name or "") for job in app.job_queue.jobs())

    def test_off_by_default_nothing_is_read(self) -> None:
        app = bot.build(make_settings())
        assert not app.bot_data[chat_handler.FLEX_KEY].enabled
        assert app.job_queue is not None
        assert not any("flex" in (job.name or "") for job in app.job_queue.jobs())


class TestTheCatalogueReadsEndpoints:
    @respx.mock
    async def test_it_lists_a_models_endpoints(self) -> None:
        respx.get("https://openrouter.ai/api/v1/models/google/gemini-4-carbon/endpoints").mock(
            return_value=httpx.Response(200, json={"data": {"endpoints": CARBON}})
        )
        catalogue = Catalogue("k", max_input_price=4, max_output_price=10)

        assert await catalogue.endpoints("google/gemini-4-carbon") == CARBON
