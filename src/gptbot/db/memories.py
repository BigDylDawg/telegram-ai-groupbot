"""Facts about people, per chat: kept with /remember.

A fact lives until someone deletes it, with /memory or /forgetme. /reset leaves
it alone, because it clears the conversation and a fact is not conversation.
"""

from __future__ import annotations

from typing import Any, cast

from sqlalchemy import CursorResult, select
from sqlalchemy import delete as sql_delete
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import Memory


async def add(
    session: AsyncSession, *, chat_id: int, user_id: int, name: str | None, text: str
) -> Memory:
    record = Memory(chat_id=chat_id, user_id=user_id, name=name, text=text)
    session.add(record)
    # Flushed so the caller has an ID before the commit.
    await session.flush()
    return record


async def for_chat(session: AsyncSession, chat_id: int) -> list[Memory]:
    """Every fact kept in this chat, oldest first."""
    result = await session.execute(
        select(Memory).where(Memory.chat_id == chat_id).order_by(Memory.id)
    )
    return list(result.scalars().all())


async def get(session: AsyncSession, memory_id: int) -> Memory | None:
    return await session.get(Memory, memory_id)


async def delete(session: AsyncSession, memory_id: int) -> bool:
    """Remove one fact. False if it had already gone."""
    record = await session.get(Memory, memory_id)
    if record is None:
        return False
    await session.delete(record)
    return True


async def delete_for_user(session: AsyncSession, chat_id: int, user_id: int) -> int:
    """Remove everything this person asked to keep in this chat. Returns how many."""
    result = await session.execute(
        sql_delete(Memory).where(Memory.chat_id == chat_id, Memory.user_id == user_id)
    )
    return cast(CursorResult[Any], result).rowcount or 0
