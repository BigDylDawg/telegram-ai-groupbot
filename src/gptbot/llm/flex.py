"""Flex tiers: the same model, from the same provider, cheaper and lower priority.

Probed 2026-11-24 (scripts/probe.py::check_flex_tier): gemini-4-carbon on
Google AI Studio's flex endpoint cost half its standard endpoint, $0.0068 a
call against $0.0113 with a function offered, first text in 2.4s against 3.1s.
Both tiers doubled on 2026-12-01, so the ratio holds and the figures do not.
OpenRouter lists a model's endpoints with a tag each, a tier last
("google-ai-studio/flex"), and `provider.order` with those tags asks for them
first, falling back to every other endpoint, so a flex capacity error is a
normal-price answer rather than a failure. The same day, a flex order sent
with a models array of carbon and a free model was served by carbon on flex,
and one naming no endpoint of the free models in the array changed nothing.

Not every flex endpoint is the same model. Of the models this bot had used,
GLM 5.3's only flex endpoint was a four-bit copy on a third-party host while
most of its others were not, so a flex endpoint is taken only when its own
provider also serves the standard tier and it is quantised no lower than the
model's other endpoints (`flex_order`). `service_tier: "flex"` on every
request was the other way to do this, and was not taken: by OpenRouter's docs
it falls back only to endpoints priced at or below flex, so a capacity error
would fail the request rather than reach the standard endpoint.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from gptbot.llm.errors import CatalogueUnavailable
from gptbot.log import get_logger

if TYPE_CHECKING:
    from gptbot.llm.catalogue import Catalogue

log = get_logger(__name__)

FLEX_SUFFIX = "/flex"

# Bits per weight, roughly. "unknown" is what the first-party providers list
# (every Google endpoint did), so it ranks with full precision: ranking it low
# would refuse the very endpoints this exists for.
_FULL = 16
_PRECISION = {
    "fp32": 32,
    "bf16": _FULL,
    "fp16": _FULL,
    "unknown": _FULL,
    "fp8": 8,
    "int8": 8,
    "fp6": 6,
    "fp4": 4,
    "nvfp4": 4,
    "mxfp4": 4,
    "int4": 4,
}


def _precision(endpoint: Mapping[str, Any]) -> int:
    quantization = endpoint.get("quantization")
    if not isinstance(quantization, str) or not quantization:
        return _FULL
    return _PRECISION.get(quantization.lower(), _FULL)


def flex_order(endpoints: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    """The `provider.order` that asks for a model's flex endpoints first, or () for none.

    A flex endpoint counts when the same tag without "/flex" is also listed,
    the same provider serving the standard tier, and it is quantised no lower
    than the best of the model's other endpoints. The order is those flex tags,
    then their standard twins, so a flex capacity error stays with the provider
    that holds the chat's cache before OpenRouter tries anything else.
    """
    listed = [
        endpoint
        for endpoint in endpoints
        if isinstance(endpoint, Mapping) and isinstance(endpoint.get("tag"), str)
    ]
    standard = {
        str(endpoint["tag"]): endpoint
        for endpoint in listed
        if not str(endpoint["tag"]).endswith(FLEX_SUFFIX)
    }
    if not standard:
        return ()
    best = max(_precision(endpoint) for endpoint in standard.values())
    flex: list[str] = []
    twins: list[str] = []
    for endpoint in listed:
        tag = str(endpoint["tag"])
        if not tag.endswith(FLEX_SUFFIX):
            continue
        twin = tag.removesuffix(FLEX_SUFFIX)
        if twin in standard and _precision(endpoint) >= best and tag not in flex:
            flex.append(tag)
            twins.append(twin)
    return (*flex, *dict.fromkeys(twins)) if flex else ()


def wants_endpoints(model: str) -> bool:
    """Whether a model's endpoints are worth reading: free models and routers have no tier."""
    return not (model.endswith(":free") or model.startswith(("openrouter/", "anthropic:")))


class FlexRoutes:
    """Each model's flex order, shared by every view of the chain and kept by a job.

    Off unless LLM_PREFER_FLEX is set, and empty until the first read lands:
    until then every request routes as it always did.
    """

    def __init__(self, *, enabled: bool) -> None:
        self.enabled = enabled
        self._orders: dict[str, tuple[str, ...]] = {}

    def update(self, orders: Mapping[str, tuple[str, ...]]) -> None:
        """Replace what is known about the models read; the rest is kept."""
        for model, order in orders.items():
            if order:
                self._orders[model] = order
            else:
                self._orders.pop(model, None)

    def known(self) -> dict[str, tuple[str, ...]]:
        return dict(self._orders)

    def order_for(self, models: Sequence[str]) -> tuple[str, ...]:
        """The provider order for a request over `models`, or () when none has a flex tier.

        A models array can hold several models, and one order rides on the
        request, so it carries every listed model's tags in the array's order.
        A tag names one model's endpoint and means nothing to the others.
        """
        if not self.enabled:
            return ()
        tags: dict[str, None] = {}
        for model in models:
            for tag in self._orders.get(model, ()):
                tags.setdefault(tag, None)
        return tuple(tags)


async def read_routes(
    catalogue: Catalogue, routes: FlexRoutes, models: Iterable[str]
) -> tuple[int, int]:
    """Read each model's endpoints and keep its flex order: (models read, reads failed).

    Free models, routers and Claude are skipped. A model whose read fails
    keeps what was known about it: a listing that blinked is no evidence a
    tier went away.
    """
    orders: dict[str, tuple[str, ...]] = {}
    failed = 0
    for model in sorted({model for model in models if wants_endpoints(model)}):
        try:
            orders[model] = flex_order(await catalogue.endpoints(model))
        except CatalogueUnavailable:
            failed += 1
    routes.update(orders)
    return len(orders), failed


# Reads started from a pin, held so the event loop does not drop them mid-run.
_PENDING: set[asyncio.Task[None]] = set()


def read_soon(catalogue: Catalogue, routes: FlexRoutes, model: str) -> None:
    """Read one newly pinned model's flex tier in the background.

    Without it a pin waited up to an hour, for the job, before its first
    reply could go flex. In the background because the pin confirmation must
    not wait on a listing. Nothing happens when flex is off.
    """
    if not routes.enabled or not wants_endpoints(model):
        return

    async def read() -> None:
        _, failed = await read_routes(catalogue, routes, [model])
        log.info(
            "flex_route_read", model=model, flex=list(routes.known().get(model, ())), failed=failed
        )

    task = asyncio.get_running_loop().create_task(read())
    _PENDING.add(task)
    task.add_done_callback(_PENDING.discard)
