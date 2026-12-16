"""Recording and summarising what the bot has spent."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from sqlalchemy import case, func, not_, select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import REPLY, UsageKind, UsageRecord
from gptbot.llm.providers import CLAUDE_PREFIX


@dataclass(frozen=True)
class Summary:
    replies: int
    prompt_tokens: int
    completion_tokens: int
    models: dict[str, int]
    since: dt.datetime | None
    # Cache reads, and the prompt tokens of the replies where they were
    # measured: rows from before migration 0016, and estimated ones, count in
    # neither, so the rate is never diluted by replies nobody measured.
    cached_tokens: int = 0
    cache_measured_tokens: int = 0
    cache_since: dt.datetime | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_rate(self) -> float | None:
        """Share of measured prompt tokens read from cache, or None if none were measured."""
        if not self.cache_measured_tokens:
            return None
        return self.cached_tokens / self.cache_measured_tokens


async def record(
    session: AsyncSession,
    *,
    chat_id: int,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    streamed: bool,
    cost: float | None = None,
    cached_tokens: int | None = None,
    cache_write_tokens: int | None = None,
    provider: str | None = None,
    kind: UsageKind = REPLY,
    web_searches: int | None = None,
    pdf: bool | None = None,
    link_read: bool | None = None,
) -> None:
    """Record one billed completion. `kind` says what it was; see UsageRecord."""
    session.add(
        UsageRecord(
            chat_id=chat_id,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost=cost,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            provider=provider,
            kind=kind,
            streamed=streamed,
            web_searches=web_searches,
            pdf=pdf,
            link_read=link_read,
        )
    )


async def summarise(session: AsyncSession, chat_id: int) -> Summary:
    """Totals for one chat, plus which models actually served it.

    Replies only. Reading a /remind request is a billed completion and the
    budget counts it, but counting it here would make setting a reminder look
    like the bot answering, and put the parsing model in the "served by" table.
    """
    measured = UsageRecord.cached_tokens.is_not(None)
    totals = (
        await session.execute(
            select(
                func.count(UsageRecord.id),
                func.coalesce(func.sum(UsageRecord.prompt_tokens), 0),
                func.coalesce(func.sum(UsageRecord.completion_tokens), 0),
                func.min(UsageRecord.created_at),
                func.coalesce(func.sum(UsageRecord.cached_tokens), 0),
                func.coalesce(func.sum(case((measured, UsageRecord.prompt_tokens), else_=0)), 0),
                func.min(case((measured, UsageRecord.created_at))),
            ).where(UsageRecord.chat_id == chat_id, UsageRecord.kind == REPLY)
        )
    ).one()

    by_model = (
        await session.execute(
            select(UsageRecord.model, func.count(UsageRecord.id))
            .where(UsageRecord.chat_id == chat_id, UsageRecord.kind == REPLY)
            .group_by(UsageRecord.model)
            .order_by(func.count(UsageRecord.id).desc())
        )
    ).all()

    return Summary(
        replies=int(totals[0] or 0),
        prompt_tokens=int(totals[1] or 0),
        completion_tokens=int(totals[2] or 0),
        models={str(model): int(count) for model, count in by_model},
        since=totals[3],
        cached_tokens=int(totals[4] or 0),
        cache_measured_tokens=int(totals[5] or 0),
        cache_since=totals[6],
    )


def month_start(now: dt.datetime | None = None) -> dt.datetime:
    """First instant of the current calendar month, UTC.

    A calendar month rather than a rolling 30 days, so "the budget resets on
    the 1st" is something a person can hold in their head and check against a
    bill, which is also monthly.
    """
    moment = now or dt.datetime.now(tz=dt.UTC)
    return moment.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


async def month_to_date_cost(session: AsyncSession, now: dt.datetime | None = None) -> float:
    """What every chat has spent this calendar month, in USD.

    Deliberately not per chat: one account, one card, one number. Rows with a
    null cost are ignored rather than counted as zero, so a month spanning the
    0004 migration reports what was measured instead of claiming the rest was
    free.

    Every kind counts, unlike `summarise`: a completion that read a /remind
    request was billed like any other, and a budget that cannot see spend
    cannot cap it.

    Cash only (Phase 17). A Claude row was paid from the subscription's credit,
    not the cash this budget caps, so it is left out here and summed by
    `credit_spent_since` instead. Which rows those are is read from the model's
    `anthropic:` prefix, so no migration was needed.
    """
    return await cash_spent_since(session, month_start(now))


async def cash_spent_since(session: AsyncSession, since: dt.datetime) -> float:
    """What every chat has spent in cash since `since`, in USD: Claude rows left out.

    The arithmetic of `month_to_date_cost` over any start, which the owner's
    weekly summary (Phase 35) reads for its week.
    """
    total = (
        await session.execute(
            select(func.coalesce(func.sum(UsageRecord.cost), 0.0)).where(
                UsageRecord.created_at >= since,
                not_(UsageRecord.model.startswith(CLAUDE_PREFIX, autoescape=True)),
            )
        )
    ).scalar()
    return float(total or 0.0)


async def credit_spent_since(session: AsyncSession, since: dt.datetime) -> float:
    """What Claude entries have cost since `since`, in USD, across every chat.

    Priced by the Claude client's rate table, since the API returns no cost.
    For /stats against the monthly credit; nothing enforces it, because the
    API refusing once the credit is gone is the real limit.
    """
    total = (
        await session.execute(
            select(func.coalesce(func.sum(UsageRecord.cost), 0.0)).where(
                UsageRecord.created_at >= since,
                UsageRecord.model.startswith(CLAUDE_PREFIX, autoescape=True),
            )
        )
    ).scalar()
    return float(total or 0.0)


async def last_claude_use(session: AsyncSession) -> dt.datetime | None:
    """When a Claude entry last completed anything, in any chat, or None.

    A row is written only for a request that was billed, `failed` ones
    included, so this is the latest proof the credit was there. The credit notices read it to say
    Claude is back.
    """
    latest = (
        await session.execute(
            select(func.max(UsageRecord.created_at)).where(
                UsageRecord.model.startswith(CLAUDE_PREFIX, autoescape=True)
            )
        )
    ).scalar()
    return latest if isinstance(latest, dt.datetime) else None


async def last_model(session: AsyncSession, chat_id: int) -> str | None:
    """Which model served the most recent reply in this chat.

    Replies only, or setting a reminder would make /model report the model
    that read the request as the one that last answered the chat.
    """
    result = await session.execute(
        select(UsageRecord.model)
        .where(UsageRecord.chat_id == chat_id, UsageRecord.kind == REPLY)
        .order_by(UsageRecord.id.desc())
        .limit(1)
    )
    return result.scalars().first()


async def count_since(
    session: AsyncSession, *, chat_id: int, kind: UsageKind, since: dt.datetime
) -> int:
    """How many completions of `kind` this chat has had since `since` (UTC)."""
    result = await session.execute(
        select(func.count(UsageRecord.id)).where(
            UsageRecord.chat_id == chat_id,
            UsageRecord.kind == kind,
            UsageRecord.created_at >= since,
        )
    )
    return int(result.scalar() or 0)


async def last_at(session: AsyncSession, *, chat_id: int, kind: UsageKind) -> dt.datetime | None:
    """When this chat last had a completion of `kind`, in UTC, or None."""
    result = await session.execute(
        select(func.max(UsageRecord.created_at)).where(
            UsageRecord.chat_id == chat_id, UsageRecord.kind == kind
        )
    )
    latest = result.scalar()
    if latest is None:
        return None
    # SQLite hands it back naive; it was stored as UTC.
    return latest.replace(tzinfo=dt.UTC) if latest.tzinfo is None else latest.astimezone(dt.UTC)
