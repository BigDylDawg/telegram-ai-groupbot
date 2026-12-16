"""Reading what a /wrapped recap counts (Phase 34). The counting is chat/wrapped.py.

Reads only: rows the bot already keeps for other reasons. Never `chatter`,
which is promised 24 hours, and never a message's text: only when it was sent
and who sent it.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import exists, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db import notes
from gptbot.db.models import ChatOptOut, Memory, Quote, Reminder, StoredMessage, UsageRecord
from gptbot.db.notes import Note

# A day's note each; a 90 day window holds at most 90.
NOTES_LIMIT = 200


@dataclass(frozen=True)
class Records:
    """What the database holds for one chat within the window, as `read` returns it."""

    since: dt.datetime
    now: dt.datetime
    # Whether the chat has any message or usage row from before `since`: if
    # not, its history begins inside the window and the recap says from when.
    began_before: bool
    # (when, speaker label) for every message someone sent the bot.
    messages: Sequence[tuple[dt.datetime, str | None]] = ()
    # (when, kind) for every usage row.
    usage: Sequence[tuple[dt.datetime, str]] = ()
    notes: Sequence[Note] = ()
    # (author's ID, author's name) for each fact kept in the window.
    facts: Sequence[tuple[int, str | None]] = ()
    # (setter's ID, setter's name) for each reminder still waiting.
    reminders: Sequence[tuple[int | None, str | None]] = ()
    # (speaker's ID, speaker's name) for each line saved to the quote book in
    # the window, by when it was saved. Never the line itself.
    quotes: Sequence[tuple[int, str | None]] = ()
    # Whoever a chat owner opted out here: named in no award.
    left_out: frozenset[int] = frozenset()


async def read(
    session: AsyncSession, chat_id: int, *, since: dt.datetime, now: dt.datetime
) -> Records:
    """Everything a recap of `chat_id` from `since` to `now` is counted from.

    A query each, of two columns: a 90 day window in a busy chat is a few
    thousand rows.
    """
    messages = (
        await session.execute(
            select(StoredMessage.created_at, StoredMessage.speaker)
            .where(
                StoredMessage.chat_id == chat_id,
                StoredMessage.role == "user",
                StoredMessage.created_at >= since,
            )
            .order_by(StoredMessage.id)
        )
    ).all()
    usage = (
        await session.execute(
            select(UsageRecord.created_at, UsageRecord.kind)
            .where(UsageRecord.chat_id == chat_id, UsageRecord.created_at >= since)
            .order_by(UsageRecord.id)
        )
    ).all()
    began_before = bool(
        (
            await session.execute(
                select(
                    or_(
                        exists().where(
                            StoredMessage.chat_id == chat_id, StoredMessage.created_at < since
                        ),
                        exists().where(
                            UsageRecord.chat_id == chat_id, UsageRecord.created_at < since
                        ),
                    )
                )
            )
        ).scalar()
    )
    noted = await notes.search(
        session, chat_id, [], since=since.date(), until=now.date(), limit=NOTES_LIMIT
    )
    facts = (
        await session.execute(
            select(Memory.user_id, Memory.name)
            .where(Memory.chat_id == chat_id, Memory.created_at >= since)
            .order_by(Memory.id)
        )
    ).all()
    reminders = (
        await session.execute(
            select(Reminder.user_id, Reminder.name)
            .where(Reminder.chat_id == chat_id, Reminder.created_at >= since)
            .order_by(Reminder.id)
        )
    ).all()
    quoted = (
        await session.execute(
            select(Quote.speaker_id, Quote.name)
            .where(Quote.chat_id == chat_id, Quote.created_at >= since)
            .order_by(Quote.id)
        )
    ).all()
    left_out = frozenset(
        (
            await session.execute(select(ChatOptOut.user_id).where(ChatOptOut.chat_id == chat_id))
        ).scalars()
    )
    return Records(
        since=since,
        now=now,
        began_before=began_before,
        messages=[(when, speaker) for when, speaker in messages],
        usage=[(when, str(kind)) for when, kind in usage],
        notes=noted,
        facts=[(int(user), name) for user, name in facts],
        reminders=[(None if user is None else int(user), name) for user, name in reminders],
        quotes=[(int(speaker), name) for speaker, name in quoted],
        left_out=left_out,
    )
