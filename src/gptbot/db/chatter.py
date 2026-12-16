"""Group messages kept as context in a chat that has /monitor on, and who opted out.

Every deletion here exists for a promise made to the people in the chat: the
purge keeps the window and the cap, /monitor off and /optout delete at once,
and the purge sweeps anything those missed. See chat/chatter.py for the
window and handlers/monitor.py for the commands.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import CursorResult, and_, exists, func, select
from sqlalchemy import delete as sql_delete
from sqlalchemy import update as sql_update
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import ChatOptOut, ChatPreference, Chatter


def _rowcount(result: object) -> int:
    # A DELETE or UPDATE returns CursorResult, which carries rowcount; see
    # history.clear.
    return cast(CursorResult[Any], result).rowcount or 0


async def add(
    session: AsyncSession,
    *,
    chat_id: int,
    user_id: int,
    speaker: str,
    text: str,
    telegram_message_id: int,
    created_at: dt.datetime,
) -> None:
    session.add(
        Chatter(
            chat_id=chat_id,
            user_id=user_id,
            speaker=speaker,
            text=text,
            telegram_message_id=telegram_message_id,
            created_at=created_at,
        )
    )


async def edit(session: AsyncSession, chat_id: int, telegram_message_id: int, text: str) -> int:
    """Replace a kept message's text after an edit. Returns how many rows changed.

    No check of the switch or the opt-out: turning monitoring off and opting out
    both delete the rows, so only a row that should exist can match.
    """
    result = await session.execute(
        sql_update(Chatter)
        .where(Chatter.chat_id == chat_id, Chatter.telegram_message_id == telegram_message_id)
        .values(text=text)
    )
    return _rowcount(result)


async def recent(session: AsyncSession, chat_id: int, *, limit: int) -> list[Chatter]:
    """The newest `limit` kept messages in this chat, oldest first."""
    result = await session.execute(
        select(Chatter).where(Chatter.chat_id == chat_id).order_by(Chatter.id.desc()).limit(limit)
    )
    return list(reversed(result.scalars().all()))


async def delete(session: AsyncSession, row_id: int) -> None:
    """Remove one kept message, as a chime moves it into history."""
    await session.execute(sql_delete(Chatter).where(Chatter.id == row_id))


async def forget_person(session: AsyncSession, chat_id: int, user_id: int) -> int:
    """Delete everything kept from this person in this chat. Returns how many."""
    result = await session.execute(
        sql_delete(Chatter).where(Chatter.chat_id == chat_id, Chatter.user_id == user_id)
    )
    return _rowcount(result)


async def clear_chat(session: AsyncSession, chat_id: int) -> int:
    """Delete everything kept in this chat, for /monitor off. Returns how many."""
    result = await session.execute(sql_delete(Chatter).where(Chatter.chat_id == chat_id))
    return _rowcount(result)


async def opted_out(session: AsyncSession, chat_id: int, user_id: int) -> bool:
    return await session.get(ChatOptOut, (chat_id, user_id)) is not None


async def opt_out(session: AsyncSession, chat_id: int, user_id: int) -> bool:
    """Record an opt-out. False if they had already opted out here."""
    if await opted_out(session, chat_id, user_id):
        return False
    session.add(ChatOptOut(chat_id=chat_id, user_id=user_id))
    return True


async def opt_in(session: AsyncSession, chat_id: int, user_id: int) -> bool:
    """Withdraw an opt-out. False if there was none."""
    row = await session.get(ChatOptOut, (chat_id, user_id))
    if row is None:
        return False
    await session.delete(row)
    return True


@dataclass(frozen=True)
class Purged:
    """What one purge removed, by the promise that removed it."""

    aged: int
    over_cap: int
    unwatched: int
    opted_out: int

    @property
    def total(self) -> int:
        return self.aged + self.over_cap + self.unwatched + self.opted_out


async def purge(session: AsyncSession, *, before: dt.datetime, keep_rows: int) -> Purged:
    """Delete what the chat was promised would not be kept.

    Rows older than `before`, all but the newest `keep_rows` in each chat, and
    two things that should already be gone: rows in a chat no longer monitored
    and rows from someone who opted out. Those two are deleted at once by the
    commands; the purge catches whatever a failed or concurrent write left.
    """
    aged = _rowcount(await session.execute(sql_delete(Chatter).where(Chatter.created_at < before)))

    over_cap = 0
    crowded = await session.execute(
        select(Chatter.chat_id).group_by(Chatter.chat_id).having(func.count() > keep_rows)
    )
    for chat_id in crowded.scalars().all():
        cutoff = await session.execute(
            select(Chatter.id)
            .where(Chatter.chat_id == chat_id)
            .order_by(Chatter.id.desc())
            .offset(keep_rows - 1)
            .limit(1)
        )
        oldest_kept = cutoff.scalar_one()
        over_cap += _rowcount(
            await session.execute(
                sql_delete(Chatter).where(Chatter.chat_id == chat_id, Chatter.id < oldest_kept)
            )
        )

    monitored = select(ChatPreference.chat_id).where(ChatPreference.watch.is_(True))
    unwatched = _rowcount(
        await session.execute(sql_delete(Chatter).where(Chatter.chat_id.not_in(monitored)))
    )

    out = exists().where(
        and_(ChatOptOut.chat_id == Chatter.chat_id, ChatOptOut.user_id == Chatter.user_id)
    )
    opted = _rowcount(await session.execute(sql_delete(Chatter).where(out)))

    return Purged(aged=aged, over_cap=over_cap, unwatched=unwatched, opted_out=opted)
