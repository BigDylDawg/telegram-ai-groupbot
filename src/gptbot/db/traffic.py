"""Counted group traffic, one row per chat per UTC day.

Written by the flush job from core/traffic.py's counter and read by /stats.
Counts only: no text and no user ID ever reaches this table.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import ChatTraffic


@dataclass(frozen=True)
class DayTraffic:
    messages: int
    characters: int
    lulls: int


async def add(
    session: AsyncSession,
    *,
    chat_id: int,
    day: dt.date,
    messages: int,
    characters: int,
    lulls: int,
) -> None:
    """Add to a chat's day, creating the row the first time."""
    row = await session.get(ChatTraffic, (chat_id, day))
    if row is None:
        session.add(
            ChatTraffic(
                chat_id=chat_id, day=day, messages=messages, characters=characters, lulls=lulls
            )
        )
        return
    row.messages += messages
    row.characters += characters
    row.lulls += lulls


async def by_day(
    session: AsyncSession, *, since: dt.date, chat_id: int | None = None
) -> dict[dt.date, DayTraffic]:
    """Each day from `since` that has any traffic. `chat_id` None sums every chat."""
    query = (
        select(
            ChatTraffic.day,
            func.sum(ChatTraffic.messages),
            func.sum(ChatTraffic.characters),
            func.sum(ChatTraffic.lulls),
        )
        .where(ChatTraffic.day >= since)
        .group_by(ChatTraffic.day)
    )
    if chat_id is not None:
        query = query.where(ChatTraffic.chat_id == chat_id)
    result = await session.execute(query)
    return {
        day: DayTraffic(messages=int(m or 0), characters=int(c or 0), lulls=int(n or 0))
        for day, m, c, n in result.all()
    }
