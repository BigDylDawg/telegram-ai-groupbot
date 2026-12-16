"""Members' birthdays, per chat (Phase 38, PROJECT_PLAN.md 5.23).

Rows only: reading a date and wording the greeting are chat/birthdays.py, the
commands and the greeting job handlers/birthdays.py. Kept until deleted: the
hourly purge and /reset leave this table alone.
"""

from __future__ import annotations

from typing import Any, cast

from sqlalchemy import CursorResult, select
from sqlalchemy import delete as sql_delete
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import Birthday


def _count(result: object) -> int:
    return cast(CursorResult[Any], result).rowcount or 0


async def get(session: AsyncSession, chat_id: int, user_id: int) -> Birthday | None:
    result = await session.execute(
        select(Birthday).where(Birthday.chat_id == chat_id, Birthday.user_id == user_id)
    )
    return result.scalar_one_or_none()


async def set_birthday(
    session: AsyncSession,
    *,
    chat_id: int,
    user_id: int,
    name: str,
    month: int,
    day: int,
    set_by: int | None,
    greeted_year: int | None = None,
) -> Birthday:
    """Set or change someone's birthday here.

    `greeted_year`, when given, marks that year greeted already (a date set on
    the day itself). Otherwise a changed date may be greeted this year, and an
    unchanged one keeps what it had.
    """
    record = await get(session, chat_id, user_id)
    if record is None:
        record = Birthday(chat_id=chat_id, user_id=user_id)
        session.add(record)
    elif (record.month, record.day) != (month, day):
        record.greeted_year = None
    if greeted_year is not None:
        record.greeted_year = greeted_year
    record.name = name
    record.month = month
    record.day = day
    record.set_by = set_by
    return record


async def remove(session: AsyncSession, chat_id: int, user_id: int) -> bool:
    """Delete someone's birthday here (/birthday off, /forgetme, /optout). True if one went."""
    result = await session.execute(
        sql_delete(Birthday).where(Birthday.chat_id == chat_id, Birthday.user_id == user_id)
    )
    return _count(result) > 0


async def for_chat(session: AsyncSession, chat_id: int) -> list[Birthday]:
    result = await session.execute(
        select(Birthday).where(Birthday.chat_id == chat_id).order_by(Birthday.month, Birthday.day)
    )
    return list(result.scalars().all())


async def chats(session: AsyncSession) -> list[int]:
    """Every chat with at least one birthday kept."""
    result = await session.execute(select(Birthday.chat_id).distinct())
    return [int(chat) for chat in result.scalars().all()]


async def mark_greeted(session: AsyncSession, birthday_id: int, year: int) -> None:
    record = await session.get(Birthday, birthday_id)
    if record is not None:
        record.greeted_year = year
