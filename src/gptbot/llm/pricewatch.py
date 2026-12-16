"""Noticing when a model the bot reaches is repriced or leaves the listing.

`google/gemini-4-carbon` doubled on 2026-12-01, flex and standard alike, and
nothing in the bot said so: it showed as a bill. `z-ai/glm-5.2:free` left the
free tier two months before anyone noticed. Both were in the OpenRouter
listing the hourly catalogue job already reads, so this compares that same
listing with the last one, for the configured chain's OpenRouter entries and
every stored pin, and logs `model_repriced`, `chain_model_unlisted` and
`chain_model_relisted`. The owner's weekly summary lists the week's changes.

No request of its own and nothing on a turn. A Claude entry is never in the
listing and is never watched. A price change made only to one endpoint (the
flex tier alone) does not move the listing's price, so it is not seen here.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Mapping
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from gptbot.db import prices
from gptbot.db.prices import Seen
from gptbot.db.session import Database
from gptbot.llm.providers import is_claude
from gptbot.log import get_logger

log = get_logger(__name__)

# Reads in a row that must miss a model before it counts as gone: a listing
# that blinked once is no evidence a model left.
UNLISTED_AFTER = 2

REPRICED = "repriced"
UNLISTED = "unlisted"
RELISTED = "relisted"

PER_MILLION = 1_000_000


def raw_prices(entry: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """The listing's prompt and completion prices, as written."""
    pricing = entry.get("pricing")
    if not isinstance(pricing, dict):
        return None, None
    prompt, completion = pricing.get("prompt"), pricing.get("completion")
    return (
        None if prompt is None else str(prompt),
        None if completion is None else str(completion),
    )


def observe(previous: Seen | None, entry: Mapping[str, Any] | None) -> tuple[Seen, str | None]:
    """The model's new state and what changed, if anything.

    A model seen for the first time is recorded and nothing is said: there is
    nothing to compare with. A price that was never read is no baseline either.
    """
    if entry is None:
        missed = (previous.missed if previous is not None else 0) + 1
        was_listed = previous.listed if previous is not None else True
        prompt = previous.prompt if previous is not None else None
        completion = previous.completion if previous is not None else None
        if was_listed and missed >= UNLISTED_AFTER:
            return Seen(prompt, completion, listed=False, missed=missed), UNLISTED
        return Seen(prompt, completion, listed=was_listed, missed=missed), None

    prompt, completion = raw_prices(entry)
    now = Seen(prompt, completion)
    if previous is None:
        return now, None
    if not previous.listed:
        return now, RELISTED
    had_prices = previous.prompt is not None or previous.completion is not None
    if had_prices and (previous.prompt, previous.completion) != (prompt, completion):
        return now, REPRICED
    return now, None


def per_million(price: str | None) -> str:
    """One price as people quote it, or "?" when it is not a plain price."""
    try:
        value = float(price) if price is not None else None
    except ValueError:
        value = None
    if value is None or value < 0:
        return "?"
    return f"${value * PER_MILLION:.2f}"


def price_pair(prompt: str | None, completion: str | None) -> str:
    return f"{per_million(prompt)}/{per_million(completion)}"


def watched(chain: Collection[str], pins: Collection[str]) -> set[str]:
    """Every OpenRouter model the bot can reach: the chain and every stored pin."""
    return {model for model in (*chain, *pins) if model and not is_claude(model)}


async def watch(
    database: Database,
    listing: Mapping[str, Mapping[str, Any]],
    models: Collection[str],
    now: dt.datetime,
) -> None:
    """Compare `listing` with what was last seen, record it, log changes. Never raises."""
    try:
        async with database.session() as db:
            known = await prices.known(db)
            for model in sorted(models):
                previous = known.get(model)
                state, change = observe(previous, listing.get(model))
                await prices.save(db, model, state, change=change, previous=previous, now=now)
                if change == REPRICED and previous is not None:
                    log.warning(
                        "model_repriced",
                        model=model,
                        was=price_pair(previous.prompt, previous.completion),
                        now=price_pair(state.prompt, state.completion),
                    )
                elif change == UNLISTED:
                    log.warning("chain_model_unlisted", model=model, missed=state.missed)
                elif change == RELISTED:
                    log.info(
                        "chain_model_relisted",
                        model=model,
                        now=price_pair(state.prompt, state.completion),
                    )
    except SQLAlchemyError as exc:
        log.warning("price_watch_failed", error=str(exc)[:200])
