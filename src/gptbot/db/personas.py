"""Characters saved in a chat with /persona (Phase 52, PROJECT_PLAN.md 5.40).

Rows only: what a character may be is chat/persona.py, the command and its
buttons handlers/personas.py. Kept until deleted: the hourly purge and /reset
leave this table alone.
"""

from __future__ import annotations

from typing import Any, cast

from sqlalchemy import CursorResult, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.chat.persona import saved_id, saved_key
from gptbot.db import preferences
from gptbot.db.models import SavedPersona


async def for_chat(session: AsyncSession, chat_id: int) -> list[SavedPersona]:
    """Every character saved in this chat, oldest first."""
    result = await session.execute(
        select(SavedPersona).where(SavedPersona.chat_id == chat_id).order_by(SavedPersona.id)
    )
    return list(result.scalars().all())


async def by_key(session: AsyncSession, chat_id: int, key: str | None) -> SavedPersona | None:
    """The character a stored or tapped key names, only if it was saved in this chat."""
    row_id = saved_id(key)
    record = await session.get(SavedPersona, row_id) if row_id is not None else None
    return record if record is not None and record.chat_id == chat_id else None


async def save(
    session: AsyncSession,
    *,
    chat_id: int,
    user_id: int | None,
    name: str,
    card: str,
    text: str,
    over: SavedPersona | None = None,
) -> SavedPersona:
    """Keep a character, in place of `over` when it is a new version of one.

    A new version keeps its row, so a chat already on it carries on with it,
    and keeps whose it is.
    """
    if over is not None:
        over.name, over.card, over.text = name, card, text
        return over
    record = SavedPersona(chat_id=chat_id, user_id=user_id, name=name, card=card, text=text)
    session.add(record)
    # Flushed so the caller has the key to put it in force before the commit.
    await session.flush()
    return record


async def delete(session: AsyncSession, record: SavedPersona) -> None:
    """Delete a character, and take the chat off it if it was the one in force."""
    if await preferences.get_persona(session, record.chat_id) == saved_key(record.id):
        await preferences.set_persona(session, record.chat_id, None)
    await session.delete(record)


async def forget_person(session: AsyncSession, chat_id: int, user_id: int) -> int:
    """Forget who saved the characters `user_id` did. Returns how many.

    The characters stay: they are the chat's, and say nothing about the person.
    """
    result = await session.execute(
        update(SavedPersona)
        .where(SavedPersona.chat_id == chat_id, SavedPersona.user_id == user_id)
        .values(user_id=None)
    )
    return cast(CursorResult[Any], result).rowcount or 0
