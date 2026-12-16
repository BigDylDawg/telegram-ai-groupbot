"""Where a slow or off-flex reply's time went, from OpenRouter's own record.

With LLM_PREFER_FLEX on, about 93% of carbon replies were served on flex and
reached first text in a median of about 7 seconds (2026-11-25 to 12-02). The
few that fell to the standard tier waited 17 to 35 seconds, and the bot could
not tell a slow flex refusal from a slow standard endpoint: `elapsed_ms` is
one number for the whole walk. `GET /generation` lists every upstream
attempt with its provider, status, latency and routed tier, and bills
nothing, so a reply worth explaining is looked up in the background and
logged as `generation_stats`. Measurement only: nothing here changes routing.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from gptbot.llm.errors import LLMError
from gptbot.log import get_logger

log = get_logger(__name__)

# First text later than this is worth explaining. Flex text turns took a
# median of about 7 seconds; the ones that fell through took 17 and more.
SLOW_FIRST_TEXT_MS = 12_000

# When to ask, in seconds after the reply. OpenRouter's docs do not say when
# a record appears, so a 404 is taken as not yet and asked again.
DELAYS: tuple[float, ...] = (3.0, 10.0, 30.0)

Sleeper = Callable[[float], Awaitable[None]]


class GenerationReader(Protocol):
    async def generation(self, generation_id: str) -> dict[str, Any] | None: ...


def reason_to_look(
    *, flex_preferred: bool, provider: str | None, first_text_ms: int | None
) -> str | None:
    """Why this reply is worth looking up, or None when it is not.

    "left_flex" when flex was asked for and something else served it; "slow"
    when the first text took longer than SLOW_FIRST_TEXT_MS.
    """
    if flex_preferred and not (provider or "").endswith("/flex"):
        return "left_flex"
    if first_text_ms is not None and first_text_ms > SLOW_FIRST_TEXT_MS:
        return "slow"
    return None


def summary(data: dict[str, Any]) -> dict[str, Any]:
    """The fields worth a log line: timings and the walk, never content or IDs."""
    attempts = [
        {
            "provider": entry.get("provider_name"),
            "status": entry.get("status"),
            "latency_ms": entry.get("latency"),
            "tier": entry.get("routed_service_tier"),
        }
        for entry in data.get("provider_responses") or []
        if isinstance(entry, dict)
    ]
    return {
        "latency_ms": data.get("latency"),
        "generation_ms": data.get("generation_time"),
        "provider": data.get("provider_name"),
        "service_tier": data.get("service_tier"),
        "attempts": attempts,
    }


async def look_up(
    client: GenerationReader,
    generation_id: str,
    *,
    reason: str,
    model: str | None,
    first_text_ms: int | None,
    sleep: Sleeper = asyncio.sleep,
) -> None:
    """Log one generation's record once it exists. Never raises."""
    for delay in DELAYS:
        await sleep(delay)
        try:
            data = await client.generation(generation_id)
        except LLMError as exc:
            log.info("generation_stats_unread", reason=reason, error=str(exc)[:200])
            return
        if data is not None:
            log.info(
                "generation_stats",
                reason=reason,
                model=model,
                first_text_ms=first_text_ms,
                **summary(data),
            )
            return
    log.info("generation_stats_unread", reason=reason, error="not recorded")


# Held so a running look-up is not collected before it finishes.
_RUNNING: set[asyncio.Task[None]] = set()


def look_up_later(
    client: GenerationReader,
    generation_id: str,
    *,
    reason: str,
    model: str | None,
    first_text_ms: int | None,
) -> None:
    """Start `look_up` in the background, off the reply's path."""
    task = asyncio.create_task(
        look_up(
            client,
            generation_id,
            reason=reason,
            model=model,
            first_text_ms=first_text_ms,
        )
    )
    _RUNNING.add(task)
    task.add_done_callback(_RUNNING.discard)
