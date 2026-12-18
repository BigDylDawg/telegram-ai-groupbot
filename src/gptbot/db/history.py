"""Reading and writing conversation history."""

from __future__ import annotations

import datetime as dt
from typing import Any, cast

from sqlalchemy import CursorResult, delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db import recall
from gptbot.db.models import Role, StoredMessage
from gptbot.llm import drawing

# Hard ceiling on rows pulled per turn. The token budget is meant to bite
# first, and at the default one a window of ordinary chat is roughly 190 rows,
# so this leaves several times the headroom it needs. It exists for the
# pathological chat of thousands of one word messages, which would otherwise
# load the whole table to throw nearly all of it away. Raise it alongside
# LLM_HISTORY_TOKEN_BUDGET: below what the budget can afford, this silently
# becomes the real limit and a larger budget buys nothing.
MAX_ROWS = 800


async def append(
    session: AsyncSession,
    *,
    chat_id: int,
    role: Role,
    content: str,
    speaker: str | None = None,
    telegram_message_id: int | None = None,
    model: str | None = None,
    voice: str | None = None,
) -> StoredMessage:
    record = StoredMessage(
        chat_id=chat_id,
        role=role,
        content=content,
        speaker=speaker,
        telegram_message_id=telegram_message_id,
        model=model,
        voice=voice,
    )
    session.add(record)
    return record


async def recent(session: AsyncSession, chat_id: int, limit: int = MAX_ROWS) -> list[StoredMessage]:
    """The most recent messages for a chat, oldest first.

    Selected newest-first so the index serves the limit, then reversed, because
    the model needs them in chronological order.
    """
    result = await session.execute(
        select(StoredMessage)
        .where(StoredMessage.chat_id == chat_id)
        .order_by(StoredMessage.id.desc())
        .limit(limit)
    )
    return list(reversed(result.scalars().all()))


async def find_by_telegram_id(
    session: AsyncSession, chat_id: int, telegram_message_id: int
) -> StoredMessage | None:
    """Look up a stored message by the Telegram ID a reply quotes."""
    result = await session.execute(
        select(StoredMessage).where(
            StoredMessage.chat_id == chat_id,
            StoredMessage.telegram_message_id == telegram_message_id,
        )
    )
    return result.scalars().first()


async def replace_reply(
    session: AsyncSession, message_id: int, content: str, *, model: str | None, voice: str | None
) -> bool:
    """Swap a stored bot reply for a retried one. False if there is no such reply.

    In place rather than delete and append: the row keeps its ID, so the order
    of the conversation and the start of the history window stay exactly where
    they were. Refuses a person's message, which is never a reply.
    """
    record = await session.get(StoredMessage, message_id)
    if record is None or record.role != "assistant":
        return False
    record.content = content
    record.model = model
    record.voice = voice
    # The old reply's words, out of the recall index as well as the row.
    await recall.scrub(session)
    return True


async def settle_drawing(
    session: AsyncSession, chat_id: int, telegram_message_id: int, note: str
) -> bool:
    """Say on a stored question what became of the picture it asked for. False if it is gone.

    In place, so its ID and the history window stay where they were, and the
    recall index is scrubbed as for any rewrite.
    """
    record = await find_by_telegram_id(session, chat_id, telegram_message_id)
    if record is None or record.role != "user":
        return False
    record.content = drawing.settled(record.content, note)
    await recall.scrub(session)
    return True


async def purge(session: AsyncSession, *, before: dt.datetime) -> int:
    """Delete every chat's messages from before `before`. Returns how many went.

    By time alone, so a question can go one pass before its answer. That is
    harmless: trimming already starts a window on a reply whenever it cuts
    between the two, and the answer, written seconds later, goes next pass.
    No index on time: the table only ever holds the retention window, so the
    hourly scan stays small.

    Scrubs the recall index every time, whether or not anything went: it is
    the backstop for any other deletion that did not.
    """
    result = await session.execute(delete(StoredMessage).where(StoredMessage.created_at < before))
    await recall.scrub(session)
    return cast(CursorResult[Any], result).rowcount or 0


async def clear(session: AsyncSession, chat_id: int) -> int:
    """Forget a chat's history. Returns how many messages were removed."""
    result = await session.execute(delete(StoredMessage).where(StoredMessage.chat_id == chat_id))
    await recall.scrub(session)
    # A DELETE returns CursorResult, which carries rowcount. The base Result
    # protocol does not, hence the narrowing rather than a bare attribute read.
    return cast(CursorResult[Any], result).rowcount or 0


async def last_from(
    session: AsyncSession, chat_id: int, user_id: int, *, since: dt.datetime, until: dt.datetime
) -> dt.datetime | None:
    """When this person last sent the bot a message here between `since` and `until`, UTC.

    For /catchup, which starts where someone last spoke: a message to the bot
    is not kept as chatter, but it is them being present. The speaker column
    is narrowed in SQL to the two ways an ID ends ("id 7," and "id 7)"), so
    "id 71" never crowds the real one out of the limit, then matched exactly
    on its ID.
    """
    result = await session.execute(
        select(StoredMessage.speaker, StoredMessage.created_at)
        .where(
            StoredMessage.chat_id == chat_id,
            StoredMessage.role == "user",
            StoredMessage.created_at >= since,
            StoredMessage.created_at <= until,
            or_(
                StoredMessage.speaker.contains(f"id {user_id},", autoescape=True),
                StoredMessage.speaker.contains(f"id {user_id})", autoescape=True),
            ),
        )
        .order_by(StoredMessage.created_at.desc())
        .limit(20)
    )
    for speaker, created_at in result.all():
        if recall.speaker_id(speaker) == user_id:
            at = cast(dt.datetime, created_at)
            # SQLite hands it back naive; it was stored as UTC.
            return at.replace(tzinfo=dt.UTC) if at.tzinfo is None else at
    return None
