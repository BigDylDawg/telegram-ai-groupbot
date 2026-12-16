"""Reminders waiting to be sent.

A row exists only while a reminder is pending: it is deleted once sent, once
cancelled, or once it cannot be delivered. So the table stays small, and a
restart loses nothing, because the delivery job reads it rather than keeping
timers in memory.
"""

from __future__ import annotations

import datetime as dt

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import Reminder


def utc(value: dt.datetime) -> dt.datetime:
    """A stored time as an aware UTC datetime. SQLite hands them back naive."""
    return value.replace(tzinfo=dt.UTC) if value.tzinfo is None else value.astimezone(dt.UTC)


async def add(
    session: AsyncSession,
    *,
    chat_id: int,
    user_id: int | None,
    name: str | None,
    text: str,
    due_at: dt.datetime,
    telegram_message_id: int | None,
    repeat: str | None = None,
    timezone: str | None = None,
    anchor_at: dt.datetime | None = None,
    ends_at: dt.datetime | None = None,
) -> Reminder:
    """Store a reminder. Every time is converted to UTC before it is written.

    SQLite drops an offset without converting, and due() compares as text, so
    a time stored in any other zone would fire hours early or late.
    """
    record = Reminder(
        chat_id=chat_id,
        user_id=user_id,
        name=name,
        text=text,
        due_at=utc(due_at),
        telegram_message_id=telegram_message_id,
        repeat=repeat,
        timezone=timezone,
        anchor_at=None if anchor_at is None else utc(anchor_at),
        ends_at=None if ends_at is None else utc(ends_at),
    )
    session.add(record)
    # Flushed so the caller has an ID for the cancel button before the commit.
    await session.flush()
    return record


async def pending_count(session: AsyncSession, chat_id: int) -> int:
    result = await session.execute(
        select(func.count(Reminder.id)).where(Reminder.chat_id == chat_id)
    )
    return int(result.scalar() or 0)


async def for_chat(session: AsyncSession, chat_id: int) -> list[Reminder]:
    """This chat's pending reminders, soonest first."""
    result = await session.execute(
        select(Reminder).where(Reminder.chat_id == chat_id).order_by(Reminder.due_at, Reminder.id)
    )
    return list(result.scalars().all())


async def get(session: AsyncSession, reminder_id: int) -> Reminder | None:
    return await session.get(Reminder, reminder_id)


async def delete(session: AsyncSession, reminder_id: int) -> bool:
    """Remove a reminder. False if it had already gone."""
    record = await session.get(Reminder, reminder_id)
    if record is None:
        return False
    await session.delete(record)
    return True


async def reschedule(session: AsyncSession, reminder_id: int, due_at: dt.datetime) -> bool:
    """Move a series to its next time, in UTC. False if it was cancelled meanwhile."""
    record = await session.get(Reminder, reminder_id)
    if record is None:
        return False
    record.due_at = utc(due_at)
    return True


async def due(session: AsyncSession, now: dt.datetime, *, limit: int) -> list[Reminder]:
    """Reminders whose time has come, across every chat, oldest first.

    `now` must be UTC: times are stored as UTC wall clock, and SQLite compares
    them as text.
    """
    result = await session.execute(
        select(Reminder)
        .where(Reminder.due_at <= now)
        .order_by(Reminder.due_at, Reminder.id)
        .limit(limit)
    )
    return list(result.scalars().all())
