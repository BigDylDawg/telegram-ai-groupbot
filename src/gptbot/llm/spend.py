"""The monthly spend wall.

One global budget across every chat, counting every paid completion including
the configured primary: one account, one card, one number. Past it the bot
serves from the free chain and says when it resets, rather than refusing the
turn. A refusal would convert a spend limit into an outage for a chat that had
a working free chain the whole time, and 1.3 establishes the free chain as a
complete service rather than a degraded one.
"""

from __future__ import annotations

import calendar
import datetime as dt
from dataclasses import dataclass, field

from gptbot.llm.catalogue import Catalogue
from gptbot.llm.errors import CatalogueUnavailable
from gptbot.llm.providers import is_claude
from gptbot.log import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Wall:
    """Where this month's spend stands against the budget."""

    spent: float
    limit: float

    @property
    def enabled(self) -> bool:
        """A limit of zero or less disables the wall rather than blocking everything."""
        return self.limit > 0

    @property
    def reached(self) -> bool:
        return self.enabled and self.spent >= self.limit

    @property
    def remaining(self) -> float:
        return max(self.limit - self.spent, 0.0)

    def resets_at(self, now: dt.datetime | None = None) -> dt.datetime:
        """Midnight UTC on the first of next month."""
        moment = now or dt.datetime.now(tz=dt.UTC)
        days = calendar.monthrange(moment.year, moment.month)[1]
        first = moment.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        return first + dt.timedelta(days=days)

    def describe_reset(self, now: dt.datetime | None = None) -> str:
        """When the budget lifts, in words a person can act on."""
        moment = now or dt.datetime.now(tz=dt.UTC)
        days = max((self.resets_at(moment) - moment).days, 0)
        if days == 0:
            return "It resets tomorrow."
        if days == 1:
            return "It resets in a day."
        return f"It resets in {days} days."


async def free_entries(chain: list[str], catalogue: Catalogue) -> tuple[list[str], str]:
    """Which of `chain` costs no cash, and how that was decided.

    Asks the catalogue, which is the only authority on what a model costs
    today. When it cannot be reached, falls back to the shape .env has always
    had (a paid primary over free fallbacks) by dropping the head, and says so
    in the returned reason so the log records an assumption as an assumption.

    A Claude entry always counts (Phase 17): it is paid from the subscription's
    credit, not from the cash this budget caps, so past the cash wall it still
    answers, and its own wall is the API refusing once the credit is gone.
    """
    try:
        free = await catalogue.free_model_ids()
    except CatalogueUnavailable:
        log.warning(
            "budget_free_chain_assumed",
            detail="catalogue unreachable, assuming everything below the primary is free",
        )
        return [m for i, m in enumerate(chain) if i > 0 or is_claude(m)], "assumed"

    return [model for model in chain if model in free or is_claude(model)], "catalogue"


# How long Claude is skipped after a refusal for spent credit that named no
# time. The credit returns with the subscription's payment, at no stated hour,
# so a wall to the reset day could outlast it; an hour costs one fast, unbilled
# refusal an hour while it lasts.
CREDIT_RECHECK = dt.timedelta(hours=1)


@dataclass
class CreditWall:
    """Whether the Claude API is refusing for spent credit, and until when.

    One per process, shared by every view of the chain, because a turn that
    learns the credit is gone has learned it for every chat. Held in memory
    only: a restart forgets it, and the first refused call, which is fast and
    unbilled, sets it again.
    """

    until: dt.datetime | None = None

    def stands(self, now: dt.datetime | None = None) -> bool:
        moment = now or dt.datetime.now(tz=dt.UTC)
        return self.until is not None and moment < self.until

    def raise_until(self, until: dt.datetime | None, now: dt.datetime | None = None) -> dt.datetime:
        """Stand the wall until `until`, or for CREDIT_RECHECK when none was given."""
        moment = now or dt.datetime.now(tz=dt.UTC)
        self.until = until if until is not None and until > moment else moment + CREDIT_RECHECK
        return self.until

    def resets_in(self, now: dt.datetime | None = None) -> float:
        """Seconds until the wall comes down, zero when it is not standing."""
        moment = now or dt.datetime.now(tz=dt.UTC)
        if self.until is None:
            return 0.0
        return max((self.until - moment).total_seconds(), 0.0)


# How long a model is skipped after OpenRouter refused to pay for it. Nothing
# says when the account will be topped up, so this is how long after a top-up
# its models can stay away, against one fast, unbilled refusal an hour.
FUNDS_RECHECK = dt.timedelta(hours=1)


@dataclass
class FundsWall:
    """Which OpenRouter models the account cannot pay for, and until when to skip them.

    By model, each by its own refusal: a balance too small for a paid model
    still runs a free one, until it goes negative. Shared by every view of the
    chain and held in memory only, like CreditWall. A refusal depends on the
    size of the request too, which is not kept: a smaller one that would have
    fitted is skipped with the rest, and the next entry answers it.
    """

    until: dict[str, dt.datetime] = field(default_factory=dict)

    def stands(self, model: str, now: dt.datetime | None = None) -> bool:
        moment = now or dt.datetime.now(tz=dt.UTC)
        until = self.until.get(model)
        return until is not None and moment < until

    def refuse(self, model: str, now: dt.datetime | None = None) -> dt.datetime:
        """Skip `model` for FUNDS_RECHECK from now."""
        until = (now or dt.datetime.now(tz=dt.UTC)) + FUNDS_RECHECK
        self.until[model] = until
        return until

    def resets_in(self, model: str, now: dt.datetime | None = None) -> float:
        """Seconds until `model` is asked again, zero when it is not skipped."""
        moment = now or dt.datetime.now(tz=dt.UTC)
        until = self.until.get(model)
        return 0.0 if until is None else max((until - moment).total_seconds(), 0.0)

    def standing(self, now: dt.datetime | None = None) -> dict[str, dt.datetime]:
        """The models skipped right now, and until when."""
        return {model: until for model, until in self.until.items() if self.stands(model, now)}


def credit_cycle_start(reset_day: int, now: dt.datetime | None = None) -> dt.datetime:
    """Midnight UTC on the most recent `reset_day`, when this cycle's credit arrived.

    The subscription's billing day, not the first of the month the cash budget
    counts from. Day 1 to 28, so every month has one.
    """
    moment = now or dt.datetime.now(tz=dt.UTC)
    this_month = moment.replace(day=reset_day, hour=0, minute=0, second=0, microsecond=0)
    if this_month <= moment:
        return this_month
    year, month = (moment.year - 1, 12) if moment.month == 1 else (moment.year, moment.month - 1)
    return this_month.replace(year=year, month=month)


def next_credit_refresh(reset_day: int, now: dt.datetime | None = None) -> dt.datetime:
    """Midnight UTC on the next `reset_day`, when the next cycle's credit arrives."""
    start = credit_cycle_start(reset_day, now)
    year, month = (start.year + 1, 1) if start.month == 12 else (start.year, start.month + 1)
    return start.replace(year=year, month=month)
