"""The catalogue, its three gates, and the unit conversion that guards them.

No live call: respx only. The shapes here are the ones the real API returned
on 2026-09-02, checked against it before this module was written.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from gptbot.llm.catalogue import (
    CATALOGUE_SORT,
    DEFAULT_LIMIT,
    LISTING_LIMIT,
    PER_MILLION,
    Catalogue,
    offerable,
    reasoning_is_affordable,
    refusal,
    to_model,
)
from gptbot.llm.client import BASE_URL
from gptbot.llm.errors import CatalogueUnavailable

MODELS_URL = f"{BASE_URL}/models"


def entry(
    model_id: str = "vendor/model",
    *,
    prompt: str = "0.0000005",
    completion: str = "0.000002",
    outputs: list[str] | None = None,
    inputs: list[str] | None = None,
    reasoning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One catalogue entry, priced per single token as the API prices them."""
    body: dict[str, Any] = {
        "id": model_id,
        "name": model_id.split("/")[-1],
        "context_length": 200000,
        "pricing": {"prompt": prompt, "completion": completion},
        "architecture": {
            "input_modalities": inputs if inputs is not None else ["text"],
            "output_modalities": outputs if outputs is not None else ["text"],
        },
    }
    if reasoning is not None:
        body["reasoning"] = reasoning
    return body


class TestTheUnitConversion:
    """max_price is dollars per MTok, pricing.prompt is dollars per token.

    A factor of a million apart. Crossed, the filter admits everything or
    nothing and looks like it is working either way.
    """

    def test_a_per_token_price_becomes_per_million(self) -> None:
        model = to_model(entry(prompt="0.00000075", completion="0.00000375"))
        assert model.input_price == pytest.approx(0.75)
        assert model.output_price == pytest.approx(3.75)

    def test_the_factor_is_a_million(self) -> None:
        assert PER_MILLION == 1_000_000

    def test_a_free_model_prices_at_zero_both_ways(self) -> None:
        model = to_model(entry(prompt="0", completion="0"))
        assert model.is_free
        assert model.price_label() == "free"

    def test_an_unreadable_price_is_treated_as_unaffordable(self) -> None:
        """Not as free. A price this bot cannot read is not one it may spend."""
        assert not offerable(entry(prompt="whoops"), max_input=2.0, max_output=5.0)


class TestTheGates:
    def test_a_model_within_both_ceilings_is_offerable(self) -> None:
        assert offerable(entry(), max_input=2.0, max_output=5.0)

    def test_an_expensive_input_is_refused(self) -> None:
        assert not offerable(entry(prompt="0.000003"), max_input=2.0, max_output=5.0)

    def test_an_expensive_output_is_refused(self) -> None:
        assert not offerable(entry(completion="0.000006"), max_input=2.0, max_output=5.0)

    def test_a_price_exactly_on_the_ceiling_is_allowed(self) -> None:
        assert offerable(entry(prompt="0.000002"), max_input=2.0, max_output=5.0)

    def test_a_model_that_cannot_output_text_is_refused(self) -> None:
        """The catalogue otherwise returns embedding, rerank and image models."""
        assert not offerable(entry(outputs=["image"]), max_input=2.0, max_output=5.0)


class TestRoutersPricedAtMinusOne:
    """OpenRouter's routers list their price as -1: it depends on the route.

    Five of them on 2026-09-22 (openrouter/auto, auto-beta, fusion, pareto-code,
    bodybuilder). Read as a number, -1 is cheaper than any ceiling. The menu
    never showed them only because they have no intelligence score; a pin
    typed by ID reaches them, and a router can route to anything.
    """

    def test_a_negative_price_is_refused(self) -> None:
        assert not offerable(
            entry("openrouter/auto", prompt="-1", completion="-1"), max_input=4.0, max_output=10.0
        )

    def test_one_negative_side_is_enough(self) -> None:
        assert not offerable(entry(completion="-1"), max_input=4.0, max_output=10.0)

    def test_a_price_that_is_not_a_number_is_refused(self) -> None:
        """float("nan") parses, and NaN compares false against every ceiling."""
        assert not offerable(entry(prompt="nan"), max_input=4.0, max_output=10.0)

    def test_a_free_router_is_untouched(self) -> None:
        """openrouter/free prices at zero, not -1, and it is in the shipped chain."""
        assert offerable(
            entry("openrouter/free", prompt="0", completion="0"), max_input=4.0, max_output=10.0
        )


class TestEveryRefusalSaysWhy:
    """A pin typed by ID gets told which gate stopped it, not just no."""

    def reason(self, body: dict[str, Any]) -> str | None:
        return refusal(body, max_input=4.0, max_output=10.0)

    def test_an_offerable_model_has_no_reason(self) -> None:
        assert self.reason(entry()) is None

    def test_a_batch_twin_says_batch(self) -> None:
        assert "Batch API" in (self.reason(entry("vendor/model:batch")) or "")

    def test_a_model_without_text_output_says_so(self) -> None:
        assert "text" in (self.reason(entry(outputs=["image"])) or "")

    def test_an_expensive_model_names_its_price_and_the_limit(self) -> None:
        """So the person can see how far over it is, and change the setting if they mean to."""
        reason = self.reason(entry(prompt="0.000004", completion="0.00002")) or ""
        assert "$4.00/$20.00" in reason
        assert "$4.00/$10.00" in reason

    def test_a_router_says_its_price_varies(self) -> None:
        assert "routes" in (self.reason(entry(prompt="-1", completion="-1")) or "")

    def test_mandatory_expensive_reasoning_says_so(self) -> None:
        body = entry(reasoning={"mandatory": True, "supported_efforts": ["high"]})
        assert "reasoning" in (self.reason(body) or "")

    @pytest.mark.parametrize(
        "body",
        [
            entry(),
            entry("vendor/model:batch"),
            entry(outputs=["image"]),
            entry(prompt="0.00001"),
            entry(prompt="-1"),
            entry(reasoning={"mandatory": True}),
        ],
    )
    def test_offerable_is_exactly_no_refusal(self, body: dict[str, Any]) -> None:
        """One set of gates, so the menu and the typed path cannot drift apart."""
        assert offerable(body, max_input=4.0, max_output=10.0) is (self.reason(body) is None)


class TestTheReasoningGate:
    """Insurance against a model that did not exist when it was written.

    Measured on the live listing 2026-09-02: 49 of the top 50 carried a
    reasoning block and not one was mandatory without a cheap effort. By
    2026-09-22 it was dropping moonshotai/kimi-k2.7-code, mandatory with no
    efforts listed.
    """

    def test_no_reasoning_block_passes(self) -> None:
        """One of the top 50 has none. Not describing reasoning is not forcing it."""
        assert reasoning_is_affordable(entry())

    def test_optional_reasoning_passes_whatever_it_supports(self) -> None:
        assert reasoning_is_affordable(
            entry(reasoning={"mandatory": False, "supported_efforts": ["high"]})
        )

    def test_mandatory_reasoning_with_low_passes(self) -> None:
        assert reasoning_is_affordable(
            entry(reasoning={"mandatory": True, "supported_efforts": ["high", "low"]})
        )

    def test_mandatory_reasoning_with_minimal_passes(self) -> None:
        assert reasoning_is_affordable(
            entry(reasoning={"mandatory": True, "supported_efforts": ["minimal"]})
        )

    def test_mandatory_reasoning_with_only_expensive_efforts_is_refused(self) -> None:
        """The bill would be invisible until it arrived. 1.2 measured it at 84%."""
        assert not reasoning_is_affordable(
            entry(reasoning={"mandatory": True, "supported_efforts": ["high", "max"]})
        )

    def test_mandatory_reasoning_that_says_nothing_about_efforts_is_refused(self) -> None:
        """The entire question is whether it can be turned down. No answer is a no."""
        assert not reasoning_is_affordable(entry(reasoning={"mandatory": True}))

    def test_the_gate_composes_with_the_others(self) -> None:
        assert not offerable(
            entry(reasoning={"mandatory": True, "supported_efforts": ["high"]}),
            max_input=2.0,
            max_output=5.0,
        )


class TestReadingTheCatalogue:
    def make(self, client: httpx.AsyncClient) -> Catalogue:
        return Catalogue("k", max_input_price=2.0, max_output_price=5.0, client=client)

    @respx.mock
    async def test_it_sorts_by_intelligence_and_filters_server_side(self) -> None:
        route = respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [entry()]})
        )

        async with httpx.AsyncClient() as client:
            await self.make(client).offerings()

        params = route.calls[0].request.url.params
        # Popularity sorted the cheap flash models to the top, which is not
        # what someone opening this menu is choosing between.
        assert params["sort"] == "intelligence-high-to-low"
        assert params["output_modalities"] == "text"
        # Dollars per million, matching the API's units and not the response's.
        assert float(params["max_price"]) == 2.0
        assert float(params["max_output_price"]) == 5.0
        # The whole ranked list, not fifty: the gates run after the server
        # counts, and asking for fifty showed thirty-five.
        assert params["limit"] == LISTING_LIMIT

    @respx.mock
    async def test_the_menu_holds_fifty_after_the_gates(self) -> None:
        """Counted after :batch twins are dropped, not before, and in rank order.

        Measured 2026-09-22: fifty requested, fourteen of them :batch and one
        refused on reasoning, so the menu showed thirty-five.
        """
        ranked = []
        for rank in range(80):
            ranked += [entry(f"m/{rank}"), entry(f"m/{rank}:batch")]
        respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json={"data": ranked}))

        async with httpx.AsyncClient() as client:
            models = await self.make(client).offerings()

        assert [m.id for m in models] == [f"m/{rank}" for rank in range(DEFAULT_LIMIT)]

    @respx.mock
    async def test_fewer_than_fifty_offerable_shows_them_all(self) -> None:
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(
                200, json={"data": [entry("a/one"), entry("a/one:batch"), entry("a/two")]}
            )
        )

        async with httpx.AsyncClient() as client:
            models = await self.make(client).offerings()

        assert [m.id for m in models] == ["a/one", "a/two"]

    @respx.mock
    async def test_entries_failing_a_gate_are_dropped(self) -> None:
        """The query filters too, so this catches a parameter that stops working."""
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        entry("good/one"),
                        entry("bad/expensive", prompt="0.00001"),
                        entry("bad/image", outputs=["image"]),
                        entry(
                            "bad/reasoning",
                            reasoning={"mandatory": True, "supported_efforts": ["high"]},
                        ),
                    ]
                },
            )
        )

        async with httpx.AsyncClient() as client:
            models = await self.make(client).offerings()

        assert [m.id for m in models] == ["good/one"]

    @respx.mock
    async def test_vision_capability_is_read_from_the_entry(self) -> None:
        """For a catalogue pin this replaces LLM_VISION_MODELS, which lists chain entries."""
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(
                200,
                json={"data": [entry("sees/things", inputs=["text", "image"]), entry("text/only")]},
            )
        )

        async with httpx.AsyncClient() as client:
            models = await self.make(client).offerings()

        assert [m.accepts_images for m in models] == [True, False]

    @respx.mock
    async def test_a_second_call_within_the_hour_does_not_refetch(self) -> None:
        """Paging a keyboard must not cost a request per page."""
        route = respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [entry()]})
        )

        async with httpx.AsyncClient() as client:
            catalogue = self.make(client)
            await catalogue.offerings()
            await catalogue.offerings()

        assert route.call_count == 1

    @respx.mock
    async def test_the_cache_expires(self) -> None:
        clock = [1000.0]
        route = respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [entry()]})
        )

        async with httpx.AsyncClient() as client:
            catalogue = Catalogue(
                "k",
                max_input_price=2.0,
                max_output_price=5.0,
                client=client,
                now=lambda: clock[0],
            )
            await catalogue.offerings()
            clock[0] += 3601
            await catalogue.offerings()

        assert route.call_count == 2

    @respx.mock
    async def test_a_failure_is_typed_not_an_empty_list(self) -> None:
        """ "The catalogue is down" and "nothing qualifies" are different sentences."""
        respx.get(MODELS_URL).mock(return_value=httpx.Response(500, json={"error": "boom"}))

        async with httpx.AsyncClient() as client:
            with pytest.raises(CatalogueUnavailable):
                await self.make(client).offerings()

    @respx.mock
    async def test_a_timeout_is_typed_too(self) -> None:
        respx.get(MODELS_URL).mock(side_effect=httpx.ConnectTimeout("slow"))

        async with httpx.AsyncClient() as client:
            with pytest.raises(CatalogueUnavailable):
                await self.make(client).offerings()


class TestLookingUpOneModel:
    """One model by ID, from the whole catalogue rather than the menu's fifty.

    The menu ranks by intelligence index, and OpenRouter sorts every unscored
    model below every scored one: measured 2026-09-22, unscored models began at
    111th. A new release has no score, so the menu cannot show it.
    """

    def make(self, client: httpx.AsyncClient, now: Any = None) -> Catalogue:
        if now is None:
            return Catalogue("k", max_input_price=4.0, max_output_price=10.0, client=client)
        return Catalogue("k", max_input_price=4.0, max_output_price=10.0, client=client, now=now)

    @respx.mock
    async def test_it_reads_the_whole_listing_not_the_ranked_menu(self) -> None:
        route = respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [entry("new/release")]})
        )

        async with httpx.AsyncClient() as client:
            found = await self.make(client).lookup("new/release")

        assert found.model is not None and found.model.id == "new/release"
        params = route.calls[0].request.url.params
        # No sort, which is what buries a new model, and no price filter: the
        # gates are applied per entry, so a refusal can say which one.
        assert "sort" not in params
        assert "max_price" not in params
        assert params["output_modalities"] == "text"
        assert params["limit"] == LISTING_LIMIT

    @respx.mock
    async def test_a_model_the_menu_does_not_show_is_still_found(self) -> None:
        """The failure this exists for: the menu's fifty is not the catalogue."""
        respx.get(MODELS_URL, params__contains={"sort": CATALOGUE_SORT}).mock(
            return_value=httpx.Response(200, json={"data": [entry("ranked/model")]})
        )
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(
                200, json={"data": [entry("ranked/model"), entry("new/release")]}
            )
        )

        async with httpx.AsyncClient() as client:
            catalogue = self.make(client)
            menu = await catalogue.offerings()
            found = await catalogue.lookup("new/release")

        assert [m.id for m in menu] == ["ranked/model"]
        assert found.model is not None

    @respx.mock
    async def test_a_listed_model_failing_a_gate_says_which(self) -> None:
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(
                200, json={"data": [entry("pricey/one", prompt="0.000004", completion="0.00002")]}
            )
        )

        async with httpx.AsyncClient() as client:
            found = await self.make(client).lookup("pricey/one")

        assert found.model is None
        assert "$4.00/$20.00" in (found.refused or "")

    @respx.mock
    async def test_an_unlisted_model_is_neither_found_nor_refused(self) -> None:
        """Not listed and listed-but-refused are different things to tell someone."""
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [entry("some/model")]})
        )

        async with httpx.AsyncClient() as client:
            found = await self.make(client).lookup("typo/modle")

        assert found.model is None
        assert found.refused is None

    @respx.mock
    async def test_case_is_ignored_and_the_catalogues_spelling_is_kept(self) -> None:
        """A phone keyboard capitalises; the stored pin must match the listing."""
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [entry("z-ai/glm-5.3-flashx")]})
        )

        async with httpx.AsyncClient() as client:
            found = await self.make(client).lookup("  Z-ai/GLM-5.3-FlashX ")

        assert found.model is not None and found.model.id == "z-ai/glm-5.3-flashx"

    @respx.mock
    async def test_a_second_lookup_within_the_hour_does_not_refetch(self) -> None:
        route = respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [entry()]})
        )

        async with httpx.AsyncClient() as client:
            catalogue = self.make(client)
            await catalogue.lookup("vendor/model")
            await catalogue.model_by_id("vendor/model")

        assert route.call_count == 1

    @respx.mock
    async def test_the_listing_expires(self) -> None:
        clock = [1000.0]
        route = respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [entry()]})
        )

        async with httpx.AsyncClient() as client:
            catalogue = self.make(client, now=lambda: clock[0])
            await catalogue.lookup("vendor/model")
            clock[0] += 3601
            await catalogue.lookup("vendor/model")

        assert route.call_count == 2

    @respx.mock
    async def test_the_hourly_tool_refresh_keeps_the_listing_warm(self) -> None:
        """Same request, so a pinned chat's turn need not wait on a listing."""
        route = respx.get(MODELS_URL).mock(
            return_value=httpx.Response(200, json={"data": [entry()]})
        )

        async with httpx.AsyncClient() as client:
            catalogue = self.make(client)
            await catalogue.refresh_tool_models()
            await catalogue.lookup("vendor/model")

        assert route.call_count == 1

    @respx.mock
    async def test_a_failure_is_typed_not_not_listed(self) -> None:
        respx.get(MODELS_URL).mock(return_value=httpx.Response(503))

        async with httpx.AsyncClient() as client:
            with pytest.raises(CatalogueUnavailable):
                await self.make(client).lookup("vendor/model")

    @respx.mock
    async def test_model_by_id_offers_nothing_a_gate_refuses(self) -> None:
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(
                200, json={"data": [entry("openrouter/auto", prompt="-1", completion="-1")]}
            )
        )

        async with httpx.AsyncClient() as client:
            assert await self.make(client).model_by_id("openrouter/auto") is None


class TestBatchVariantsAreExcluded:
    """OpenRouter lists ":batch" twins of many models. None of them work here.

    Measured 2026-09-02: google/gemini-3.8-flash:batch returns HTTP 404, "This
    model is only available through the Batch API", while its parent answered
    in 1.3 seconds. They are also cheaper than the model they duplicate, so
    sorted by anything they land above it and read as the better pick.
    """

    def test_a_batch_variant_is_not_offerable(self) -> None:
        assert not offerable(entry("openai/gpt-5.6-sol:batch"), max_input=4.0, max_output=10.0)

    def test_its_parent_still_is(self) -> None:
        assert offerable(entry("openai/gpt-5.6-sol"), max_input=4.0, max_output=10.0)

    def test_a_free_suffix_is_untouched(self) -> None:
        """Only :batch. :free models are the backbone of the chain."""
        assert offerable(entry("minimax/minimax-m3:free"), max_input=4.0, max_output=10.0)

    @respx.mock
    async def test_they_are_dropped_from_the_listing(self) -> None:
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        entry("vendor/model"),
                        entry("vendor/model:batch"),
                    ]
                },
            )
        )

        async with httpx.AsyncClient() as client:
            models = await self.make(client).offerings()

        assert [m.id for m in models] == ["vendor/model"]

    def make(self, client: httpx.AsyncClient) -> Catalogue:
        return Catalogue("k", max_input_price=4.0, max_output_price=10.0, client=client)
