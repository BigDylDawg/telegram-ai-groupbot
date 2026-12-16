"""The price watch's baseline (llm/pricewatch.py, migration 0032)."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import ModelPrice


@dataclass(frozen=True)
class Seen:
    """What the listing last said about one model."""

    prompt: str | None
    completion: str | None
    listed: bool = True
    missed: int = 0


async def known(session: AsyncSession) -> dict[str, Seen]:
    """What was last seen of every watched model, by ID."""
    rows = (await session.execute(select(ModelPrice))).scalars().all()
    return {
        row.model: Seen(row.prompt, row.completion, listed=row.listed, missed=row.missed)
        for row in rows
    }


async def save(
    session: AsyncSession,
    model: str,
    state: Seen,
    *,
    change: str | None,
    previous: Seen | None,
    now: dt.datetime,
) -> None:
    """Record one model's state, and its change when there is one."""
    row = await session.get(ModelPrice, model)
    if row is None:
        row = ModelPrice(model=model)
        session.add(row)
    row.prompt, row.completion = state.prompt, state.completion
    row.listed, row.missed = state.listed, state.missed
    row.checked_at = now
    if change is not None:
        row.change, row.changed_at = change, now
        row.was_prompt = previous.prompt if previous is not None else None
        row.was_completion = previous.completion if previous is not None else None
    await session.flush()


async def changes_between(
    session: AsyncSession, since: dt.datetime, until: dt.datetime
) -> list[ModelPrice]:
    """Models whose latest change came between `since` and `until`, newest first.

    Compared in SQL: SQLite hands a stored time back without its offset.
    """
    rows = await session.execute(
        select(ModelPrice)
        .where(ModelPrice.changed_at >= since, ModelPrice.changed_at <= until)
        .order_by(ModelPrice.changed_at.desc(), ModelPrice.model)
    )
    return list(rows.scalars().all())
