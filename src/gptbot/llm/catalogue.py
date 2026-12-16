"""The OpenRouter model catalogue, filtered to what this bot may offer.

A catalogue read is not a generation: it costs nothing and draws on no
free-pool capacity, which is why /modellist can page through several hundred
models (372 at the default ceilings, 2026-09-15) without spending anything. It
is the one call in this package that does not bill.

Everything here is a view over what the API returns. Nothing is hardcoded: the
ceilings come from settings and the rest is whatever OpenRouter says today.
"""

from __future__ import annotations

import math
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any

import httpx

from gptbot.llm.claude import ClaudeClient
from gptbot.llm.client import BASE_URL, Completion, OpenRouterClient
from gptbot.llm.errors import (
    CatalogueUnavailable,
    EmptyCompletion,
    LLMBadRequest,
    LLMCreditExhausted,
    LLMError,
    LLMPaymentRequired,
    LLMRateLimited,
)
from gptbot.llm.search import SEARCH_TOOL, supports_tools
from gptbot.log import get_logger

log = get_logger(__name__)

# The catalogue prices per single token; max_price and max_output_price take
# dollars per million. A factor of a million apart, and crossing them yields a
# filter that admits everything or nothing while looking like it works.
PER_MILLION = 1_000_000

# What /modellist offers, ranked by Artificial Analysis' intelligence index
# rather than by how much traffic a model got. Popularity sorted the cheap
# flash models to the top, which is not what someone opening this menu is
# choosing between. Fifty is what fits a paged keyboard without a second
# request per page, counted after the gates: see Catalogue.offerings.
CATALOGUE_SORT = "intelligence-high-to-low"
DEFAULT_LIMIT = 50

# OpenRouter lists ":batch" variants of many models. They are not callable
# here: measured 2026-09-02, google/gemini-3.8-flash:batch returns HTTP 404,
# "This model is only available through the Batch API", while its parent
# answered in 1.3s. They also duplicate their parent in the list, at a lower
# price, which makes them the more attractive of the two to pick. The smoke
# test would refuse one anyway, but only after a tap and a confusing "it did
# not answer" about a model that was never callable.
UNCALLABLE_SUFFIX = ":batch"

# The listing does not move meaningfully within an hour, and paging through a
# keyboard must not re-fetch.
CACHE_TTL_SECONDS = 3600.0

# The whole text-output catalogue in one page. The endpoint pages at 500 by
# default (see scripts/probe.py), and there were 444 text models on 2026-09-22.
LISTING_LIMIT = "1000"

# Efforts that keep reasoning cheap enough to be worth offering. A model whose
# reasoning is mandatory and offers neither is one whose bill the user cannot
# see before it arrives: 1.2 measured unseen reasoning at 84% of a completion.
CHEAP_EFFORTS = frozenset({"low", "minimal"})


@dataclass(frozen=True)
class CatalogueModel:
    """One offerable model, reduced to what a menu and a pin actually need."""

    id: str
    name: str
    input_price: float
    output_price: float
    context_length: int | None
    accepts_images: bool

    @property
    def is_free(self) -> bool:
        return self.input_price == 0.0 and self.output_price == 0.0

    def price_label(self) -> str:
        """Per million tokens, which is how everyone quotes these."""
        if self.is_free:
            return "free"
        return f"${self.input_price:.2f}/${self.output_price:.2f}"


@dataclass(frozen=True)
class Lookup:
    """What the catalogue says about one model ID.

    `model` set: it clears every gate and may be pinned. `refused` set: it is
    listed and a gate stops it, and this says which. Neither: not listed.
    """

    model: CatalogueModel | None = None
    refused: str | None = None


def _price(pricing: dict[str, Any], field: str) -> float:
    try:
        return float(pricing.get(field) or 0.0) * PER_MILLION
    except TypeError, ValueError:
        # A price this bot cannot read is not a price it may spend against.
        return float("inf")


def reasoning_is_affordable(entry: dict[str, Any]) -> bool:
    """Whether this model's reasoning can be turned down, or is off by default.

    An entry with no reasoning block at all passes: a model that does not
    describe reasoning is not one that forces it. Measured 2026-09-02, 49 of
    the top 50 carried the block and none was mandatory without a cheap
    effort, so this gate excluded nothing when it was written. By 2026-09-22 it
    was dropping `moonshotai/kimi-k2.7-code`, mandatory reasoning with no
    efforts listed at all.
    """
    reasoning = entry.get("reasoning")
    if not isinstance(reasoning, dict) or not reasoning.get("mandatory"):
        return True

    efforts = reasoning.get("supported_efforts")
    if not isinstance(efforts, list):
        # Mandatory reasoning and no statement of what can be asked for. Not
        # offerable: the whole question is whether it can be turned down.
        return False
    return bool(CHEAP_EFFORTS & {str(effort) for effort in efforts})


def refusal(entry: dict[str, Any], *, max_input: float, max_output: float) -> str | None:
    """Why this bot may not offer `entry`, or None if it may.

    Every gate lives here once, so the menu and a pin typed by ID cannot
    disagree about what is allowed. The reason is a clause written for a chat,
    to follow "cannot be pinned here:", and it names no URL.
    """
    if str(entry.get("id", "")).endswith(UNCALLABLE_SUFFIX):
        return "it is only available through the Batch API, which this bot cannot call"

    architecture = entry.get("architecture") or {}
    outputs = architecture.get("output_modalities") or []
    if "text" not in outputs:
        return "it does not reply in text"

    pricing = entry.get("pricing") or {}
    input_price, output_price = _price(pricing, "prompt"), _price(pricing, "completion")
    # Negative is not cheap. OpenRouter's routers (openrouter/auto, fusion and
    # three more, listed 2026-09-22) price at -1 because the bill depends on
    # which model they route to, which can be anything. Read as a number, -1
    # clears every ceiling, and a router pinned that way could land a turn on
    # a model priced far above the limit it was admitted under.
    if not (math.isfinite(input_price) and math.isfinite(output_price)):
        return "its price could not be read"
    if input_price < 0 or output_price < 0:
        return "its price depends on which model it routes to, so no limit can hold it"
    if input_price > max_input or output_price > max_output:
        return (
            f"it costs ${input_price:.2f}/${output_price:.2f} per million tokens, over this "
            f"bot's limit of ${max_input:.2f}/${max_output:.2f}"
        )

    if not reasoning_is_affordable(entry):
        return "its reasoning cannot be turned down, so its cost cannot be kept in check"
    return None


def offerable(entry: dict[str, Any], *, max_input: float, max_output: float) -> bool:
    """The gates, applied to one catalogue entry. See `refusal` for each one.

    Price and output modality are also applied server side by the menu's
    query, so this is the belt to that braces: it catches a filter parameter
    that stops being honoured, and it is the only check that runs on a cached
    entry or on the whole listing, which carries no price filter at all.
    """
    return refusal(entry, max_input=max_input, max_output=max_output) is None


def to_model(entry: dict[str, Any]) -> CatalogueModel:
    pricing = entry.get("pricing") or {}
    architecture = entry.get("architecture") or {}
    return CatalogueModel(
        id=str(entry["id"]),
        name=str(entry.get("name") or entry["id"]),
        input_price=_price(pricing, "prompt"),
        output_price=_price(pricing, "completion"),
        context_length=entry.get("context_length"),
        accepts_images="image" in (architecture.get("input_modalities") or []),
    )


class Catalogue:
    """Reads the model list, and remembers it for an hour.

    One instance for the life of the process, sharing the bot's HTTP client.
    """

    def __init__(
        self,
        api_key: str,
        *,
        max_input_price: float,
        max_output_price: float,
        client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
        now: Any = time.monotonic,
    ) -> None:
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._max_input = max_input_price
        self._max_output = max_output_price
        self._client = client
        self._timeout = timeout
        self._now = now
        self._cached: list[CatalogueModel] = []
        self._expires_at = 0.0
        self._free_ids: set[str] | None = None
        self._free_expires_at = 0.0
        # Every text-output model, keyed by id, for any question about one
        # model: a pin typed by ID, a stored pin being validated, whether a
        # pinned model reads images. Never the menu's fifty. See `lookup`.
        self._listing: dict[str, dict[str, Any]] | None = None
        self._listing_expires_at = 0.0
        # Which models can call functions, and so be offered search. Refreshed
        # by a background job rather than on a turn, so a reply never waits on
        # a listing. Empty until the first read lands: nothing searches yet.
        self._tool_ids: frozenset[str] = frozenset()
        # Models that list file input, read by the same job (Phase 25).
        self._file_ids: frozenset[str] = frozenset()

    async def _get(self, params: dict[str, str]) -> list[dict[str, Any]]:
        """One catalogue request. Costs nothing: a listing is not a generation."""
        client = self._client or httpx.AsyncClient(timeout=self._timeout)
        try:
            response = await client.get(f"{BASE_URL}/models", headers=self._headers, params=params)
            response.raise_for_status()
            data = response.json().get("data") or []
        except (httpx.HTTPError, ValueError) as exc:
            raise CatalogueUnavailable(
                f"could not read the catalogue: {type(exc).__name__}"
            ) from exc
        finally:
            if self._client is None:
                await client.aclose()
        return [entry for entry in data if isinstance(entry, dict)]

    async def offerings(self, *, limit: int = DEFAULT_LIMIT) -> list[CatalogueModel]:
        """The `limit` most capable models that clear all the gates, best first.

        `limit` counts models that cleared, not entries requested. The server
        counts before the gates run: asked for fifty on 2026-09-22 it returned
        fourteen :batch twins and one model failing the reasoning gate among
        them, so the menu showed thirty-five. So this reads the whole ranked
        list and keeps the first `limit` that clear, in the server's order.
        That measured 600 KB and 0.16s against 0.10s for fifty, at most once an
        hour; the fiftieth model that cleared sat 70th in the raw ranking.

        Raises CatalogueUnavailable rather than returning an empty list, so a
        caller can say "the catalogue is down" instead of "nothing qualifies",
        which are different sentences and only one of them is true.
        """
        if self._cached and self._now() < self._expires_at:
            return list(self._cached)

        params = {
            "sort": CATALOGUE_SORT,
            "limit": LISTING_LIMIT,
            # Server side, so the bot does no pricing maths. Dollars per
            # million here; the response prices per token. See PER_MILLION.
            "max_price": str(self._max_input),
            "max_output_price": str(self._max_output),
            "output_modalities": "text",
        }

        entries = await self._get(params)

        cleared = [
            to_model(entry)
            for entry in entries
            if offerable(entry, max_input=self._max_input, max_output=self._max_output)
        ]
        models = cleared[:limit]
        log.info(
            "catalogue_read",
            returned=len(entries),
            offerable=len(cleared),
            rejected=len(entries) - len(cleared),
            shown=len(models),
            max_input_price=self._max_input,
            max_output_price=self._max_output,
        )

        self._cached = models
        self._expires_at = self._now() + CACHE_TTL_SECONDS
        return list(models)

    async def free_model_ids(self) -> set[str]:
        """Every model OpenRouter currently charges nothing for.

        Its own query, priced at zero on both sides, rather than a scan of
        offerings: the free entries the chain uses are not necessarily in the
        week's fifty most used, and asking the API is cheaper and more honest
        than inferring free-ness from a name. A ":free" suffix is a convention,
        not a guarantee, and `openrouter/free` carries no suffix at all.
        """
        if self._free_ids is not None and self._now() < self._free_expires_at:
            return set(self._free_ids)

        entries = await self._get(
            {
                "max_price": "0",
                "max_output_price": "0",
                "output_modalities": "text",
                "limit": "1000",
            }
        )
        ids = {str(entry["id"]) for entry in entries if "id" in entry}
        log.info("catalogue_free_models_read", count=len(ids))
        self._free_ids = ids
        self._free_expires_at = self._now() + CACHE_TTL_SECONDS
        return set(ids)

    async def _read_listing(self) -> dict[str, dict[str, Any]]:
        """Every text-output model, keyed by id, remembered for an hour.

        No sort and no price filter: this is the whole catalogue, and the
        gates are applied per entry by `lookup`. A failure raises and leaves
        the previous listing in place.
        """
        entries = await self._get({"output_modalities": "text", "limit": LISTING_LIMIT})
        self._listing = {str(entry["id"]): entry for entry in entries if "id" in entry}
        self._listing_expires_at = self._now() + CACHE_TTL_SECONDS
        return self._listing

    async def lookup(self, model_id: str) -> Lookup:
        """What the catalogue says about one model, by its exact ID.

        Asked of the whole listing, not the menu's fifty. The menu ranks by
        Artificial Analysis' intelligence index, and OpenRouter sorts every
        unscored model below every scored one: measured 2026-09-22, unscored
        models began at 111th of the 370 inside the default ceilings. A new
        release has no score yet, so however capable it is the menu cannot
        reach it, and a check against the menu would refuse it too.

        Case is ignored, and a model found carries the catalogue's own
        spelling of its ID. Raises CatalogueUnavailable rather than answering
        "not listed", which would be a different and untrue sentence.
        """
        listing = self._listing
        if listing is None or self._now() >= self._listing_expires_at:
            listing = await self._read_listing()

        wanted = model_id.strip()
        entry = listing.get(wanted)
        if entry is None:
            folded = wanted.casefold()
            entry = next((e for key, e in listing.items() if key.casefold() == folded), None)
        if entry is None:
            return Lookup()

        reason = refusal(entry, max_input=self._max_input, max_output=self._max_output)
        return Lookup(refused=reason) if reason is not None else Lookup(model=to_model(entry))

    async def model_by_id(self, model_id: str) -> CatalogueModel | None:
        """One offerable model by id, or None if it is not on offer.

        Validates a stored pin, and answers capability questions about it that
        no setting describes: LLM_VISION_MODELS lists chain entries, and a
        catalogue pin is in no chain. From the whole listing, like `lookup`,
        because a pin typed by ID is usually one the menu cannot show.
        """
        return (await self.lookup(model_id)).model

    def cached(self) -> list[CatalogueModel]:
        """Whatever was last read, fresh or not. Empty before the first read."""
        return list(self._cached)

    async def refresh_tool_models(self) -> frozenset[str]:
        """Re-read which models can call functions, and remember the answer.

        Search is offered only to those. Called on a schedule, never from a
        turn. The whole text-output listing in one request, because the models
        in the chain are not necessarily among the fifty the menu shows, and
        the configured primary is in no menu at all. A failure raises and
        leaves the previous answer in place: a listing that blinked is no
        evidence a model lost the ability.

        It is the same request `lookup` reads, so it refreshes that listing
        too: with search on, a turn in a chat pinned from the catalogue checks
        its pin against a listing this job keeps warm, and never waits on one.
        """
        listing = await self._read_listing()
        ids = frozenset(model_id for model_id, entry in listing.items() if supports_tools(entry))
        files = frozenset(model_id for model_id, entry in listing.items() if accepts_files(entry))
        log.info("tool_models_read", count=len(ids), listed=len(listing), file_models=len(files))
        self._tool_ids = ids
        self._file_ids = files
        return ids

    def listing(self) -> dict[str, dict[str, Any]]:
        """The whole text-output listing as last read, by ID. Empty before the first."""
        return dict(self._listing or {})

    def tool_models(self) -> frozenset[str]:
        """The last answer refresh_tool_models got. Empty before the first."""
        return self._tool_ids

    def file_models(self) -> frozenset[str]:
        """Models that list file input, from the same read. Empty before the first.

        Which of them get a PDF whole rather than its text (Phase 25).
        """
        return self._file_ids

    async def endpoints(self, model_id: str) -> list[dict[str, Any]]:
        """Every endpoint OpenRouter lists for one model, each with its tag and pricing.

        Free, like the listing: not a generation. Read for flex tiers
        (llm/flex.py) by a scheduled job, never on a turn. Raises
        CatalogueUnavailable on any failure, so the caller keeps what it had.
        """
        client = self._client or httpx.AsyncClient(timeout=self._timeout)
        try:
            response = await client.get(
                f"{BASE_URL}/models/{model_id}/endpoints", headers=self._headers
            )
            response.raise_for_status()
            data = response.json().get("data") or {}
            listed = data.get("endpoints") if isinstance(data, dict) else None
        except (httpx.HTTPError, ValueError) as exc:
            raise CatalogueUnavailable(f"could not read endpoints: {type(exc).__name__}") from exc
        finally:
            if self._client is None:
                await client.aclose()
        return [entry for entry in listed or [] if isinstance(entry, dict)]


def accepts_files(entry: dict[str, Any]) -> bool:
    """Whether a catalogue entry lists file input, which is how a PDF is read whole."""
    architecture = entry.get("architecture")
    modalities = architecture.get("input_modalities") if isinstance(architecture, dict) else None
    return isinstance(modalities, list) and "file" in modalities


# One short call, at the max_tokens floor, to find out whether a model this bot
# has never used actually answers. make probe no longer covers what a user can
# pick, so the pin covers itself.
SMOKE_PROMPT = "Say OK."


@dataclass(frozen=True)
class Smoke:
    """What a smoke test found: `failure` None if the model answered, and what it cost."""

    failure: str | None
    completion: Completion | None = None


async def smoke_test(client: OpenRouterClient, model: str, *, max_tokens: int = 600) -> Smoke:
    """Whether `model` answers, and if not why, in a sentence, with the answer's usage.

    Being listed, free and priced does not make a model callable: 1.6 records
    `thinkingmachines/inkling:free` as listed, free, and returning 403 to this
    bot on access grounds the catalogue says nothing about. A few cents here is
    cheaper than discovering it mid-conversation.

    The reason is written for a chat, so it names no URL and no traceback.
    The completion rides along so the caller can record what it cost.
    """
    return await _smoke(
        client.complete(
            [model],
            [{"role": "user", "content": SMOKE_PROMPT}],
            max_tokens=max_tokens,
            reasoning_effort="low",
        )
    )


async def smoke_test_claude(client: ClaudeClient, model: str, *, max_tokens: int = 600) -> Smoke:
    """The same for a Claude model: listed by the API is not proof this key may call it.

    Sent as a reply is, tools, fallbacks, effort and thinking included, so a
    model that refuses any of them is found here. Otherwise the chain would
    hand every turn on and the pin would look as if it worked. Offering the
    search function brings the link and code tools a reply would carry.
    """
    return await _smoke(
        client.complete(
            model,
            [{"role": "user", "content": SMOKE_PROMPT}],
            max_tokens=max_tokens,
            effort="low",
            tools=[SEARCH_TOOL],
        )
    )


async def _smoke(call: Awaitable[Completion]) -> Smoke:
    try:
        completion = await call
    except EmptyCompletion:
        return Smoke("it answered with no content")
    except LLMRateLimited:
        return Smoke("it is rate limited right now, so I could not check it")
    except LLMBadRequest:
        return Smoke("this bot cannot call it")
    except LLMPaymentRequired, LLMCreditExhausted:
        return Smoke("there is not enough credit to call it right now")
    except LLMError:
        return Smoke("it did not answer")
    return Smoke(None, completion)
