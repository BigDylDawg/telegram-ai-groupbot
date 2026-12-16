"""A chat's quote book: lines saved with /quote (Phase 30).

Kept until someone deletes them, the owner's choice: nothing here is called by
the hourly purge or by /reset. What a quote looks like, and which one a search
finds, lives in chat/quotes.py; this module only reads and writes rows.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, cast

from sqlalchemy import CursorResult, select, update
from sqlalchemy import delete as sql_delete
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import ChatOptOut, Quote


async def add(
    session: AsyncSession,
    *,
    chat_id: int,
    speaker_id: int,
    name: str | None,
    username: str | None,
    text: str,
    saved_by: int | None,
    telegram_message_id: int | None,
    said_at: dt.datetime,
) -> Quote:
    record = Quote(
        chat_id=chat_id,
        speaker_id=speaker_id,
        name=name,
        username=username,
        text=text,
        saved_by=saved_by,
        telegram_message_id=telegram_message_id,
        said_at=said_at,
    )
    session.add(record)
    # Flushed so the caller has an ID for the Delete button before the commit.
    await session.flush()
    return record


async def for_chat(session: AsyncSession, chat_id: int) -> list[Quote]:
    """Every quote in this chat's book, oldest first, leaving out anyone opted out.

    An /optout deletes that person's quotes, so this only matters for a row
    that raced one. Searched in Python: a book holds hundreds of short lines,
    which an index would add triggers and scrubbing to save nothing on.
    """
    opted_out = select(ChatOptOut.user_id).where(ChatOptOut.chat_id == chat_id)
    result = await session.execute(
        select(Quote)
        .where(Quote.chat_id == chat_id, Quote.speaker_id.not_in(opted_out))
        .order_by(Quote.id)
    )
    return list(result.scalars().all())


async def get(session: AsyncSession, quote_id: int) -> Quote | None:
    return await session.get(Quote, quote_id)


async def mark_shown(session: AsyncSession, quote_id: int, when: dt.datetime) -> None:
    """Note that the book just posted this one, so the next picks avoid it."""
    await session.execute(update(Quote).where(Quote.id == quote_id).values(shown_at=when))


async def delete(session: AsyncSession, quote_id: int) -> bool:
    """Remove one quote. False if it had already gone."""
    record = await session.get(Quote, quote_id)
    if record is None:
        return False
    await session.delete(record)
    return True


async def forget_person(session: AsyncSession, chat_id: int, user_id: int) -> int:
    """Delete every quote of `user_id` in this chat, and forget them as a saver.

    For /forgetme and /optout. The quotes they said go; the ones they saved of
    other people stay, since those words are someone else's, but no longer
    carry their ID. Returns how many quotes were deleted.
    """
    result = await session.execute(
        sql_delete(Quote).where(Quote.chat_id == chat_id, Quote.speaker_id == user_id)
    )
    await session.execute(
        update(Quote)
        .where(Quote.chat_id == chat_id, Quote.saved_by == user_id)
        .values(saved_by=None)
    )
    return cast(CursorResult[Any], result).rowcount or 0
