"""RSVPs and their answers (Phase 37, PROJECT_PLAN.md 5.22).

Rows only: what an RSVP looks like is chat/rsvp.py, and the command, the taps
and the close job are handlers/rsvp.py. Answers are deleted explicitly with
their RSVP, since SQLite enforces no foreign keys in this database.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, cast

from sqlalchemy import CursorResult, or_, select
from sqlalchemy import delete as sql_delete
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import Rsvp, RsvpAnswer, RsvpChoice
from gptbot.db.reminders import utc


def _count(result: object) -> int:
    return cast(CursorResult[Any], result).rowcount or 0


async def add(
    session: AsyncSession,
    *,
    chat_id: int,
    title: str,
    created_by: int | None,
    deadline_at: dt.datetime | None,
) -> Rsvp:
    # UTC before it is written: SQLite drops an offset, and due_to_close
    # compares as text, as reminders do.
    record = Rsvp(
        chat_id=chat_id,
        title=title,
        created_by=created_by,
        deadline_at=None if deadline_at is None else utc(deadline_at),
    )
    session.add(record)
    # Flushed so the buttons can carry its ID before the message is sent.
    await session.flush()
    return record


async def get(session: AsyncSession, rsvp_id: int) -> Rsvp | None:
    return await session.get(Rsvp, rsvp_id)


async def set_message(session: AsyncSession, rsvp_id: int, message_id: int) -> None:
    record = await session.get(Rsvp, rsvp_id)
    if record is not None:
        record.telegram_message_id = message_id


async def delete(session: AsyncSession, rsvp_id: int) -> None:
    """The RSVP and every answer to it."""
    await session.execute(sql_delete(RsvpAnswer).where(RsvpAnswer.rsvp_id == rsvp_id))
    await session.execute(sql_delete(Rsvp).where(Rsvp.id == rsvp_id))


async def answers(session: AsyncSession, rsvp_id: int) -> list[RsvpAnswer]:
    """Every answer, in the order people first gave one."""
    result = await session.execute(
        select(RsvpAnswer)
        .where(RsvpAnswer.rsvp_id == rsvp_id)
        .order_by(RsvpAnswer.answered_at, RsvpAnswer.user_id)
    )
    return list(result.scalars().all())


async def answer(
    session: AsyncSession,
    rsvp: Rsvp,
    *,
    user_id: int,
    name: str,
    choice: RsvpChoice,
) -> RsvpChoice | None:
    """Record a tap. The same choice again takes the answer back. Returns what stands.

    A change of mind keeps the person's place in the list, so a tap does not
    send them to the end of it.
    """
    existing = await session.get(RsvpAnswer, (rsvp.id, user_id))
    if existing is not None and existing.choice == choice:
        await session.delete(existing)
        return None
    if existing is not None:
        existing.choice = choice
        existing.name = name
        return choice
    session.add(
        RsvpAnswer(rsvp_id=rsvp.id, user_id=user_id, chat_id=rsvp.chat_id, name=name, choice=choice)
    )
    return choice


async def due_to_close(session: AsyncSession, now: dt.datetime, *, limit: int) -> list[Rsvp]:
    """Open RSVPs whose deadline has passed, oldest deadline first."""
    result = await session.execute(
        select(Rsvp)
        .where(Rsvp.closed_at.is_(None), Rsvp.deadline_at.is_not(None), Rsvp.deadline_at <= now)
        .order_by(Rsvp.deadline_at)
        .limit(limit)
    )
    return list(result.scalars().all())


async def mark_closed(session: AsyncSession, rsvp_id: int, when: dt.datetime) -> None:
    record = await session.get(Rsvp, rsvp_id)
    if record is not None:
        record.closed_at = when


async def purge(session: AsyncSession, *, before: dt.datetime) -> int:
    """Delete every RSVP made before `before`, with its answers. Returns how many went.

    One whose deadline is later than `before` waits for it, so it still
    closes with its count; a deadline is at most a year off.
    """
    expired = (
        Rsvp.created_at < before,
        or_(Rsvp.deadline_at.is_(None), Rsvp.deadline_at < before),
    )
    old = select(Rsvp.id).where(*expired)
    await session.execute(sql_delete(RsvpAnswer).where(RsvpAnswer.rsvp_id.in_(old)))
    return _count(await session.execute(sql_delete(Rsvp).where(*expired)))


async def forget_person(session: AsyncSession, chat_id: int, user_id: int) -> int:
    """Delete someone's answers in this chat (/forgetme, /optout). Returns how many."""
    return _count(
        await session.execute(
            sql_delete(RsvpAnswer).where(
                RsvpAnswer.chat_id == chat_id, RsvpAnswer.user_id == user_id
            )
        )
    )
