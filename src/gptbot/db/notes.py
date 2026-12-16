"""Daily notes of what a chat discussed: stored, searched, and forgotten (Phase 23).

What a note says and how one is written is chat/notes.py and handlers/notes.py.
The index is FTS5, contentless like messages_fts, kept in step by triggers
migration 0023 creates, and scrubbed by db/recall.py `scrub`, which optimises
both indexes after anything is deleted.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import CursorResult, delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db import recall
from gptbot.db.models import DailyNote, StoredMessage

# Created by migration 0023; here for Database.create_all, and checked equal by
# test_migrate.py.
SCHEMA: tuple[str, ...] = (
    "CREATE VIRTUAL TABLE notes_fts USING fts5("
    "body, content='', contentless_delete=1, "
    "tokenize='porter unicode61 remove_diacritics 2')",
    "INSERT INTO notes_fts(notes_fts, rank) VALUES ('secure-delete', 1)",
    "CREATE TRIGGER notes_fts_insert AFTER INSERT ON daily_notes BEGIN "
    "INSERT INTO notes_fts(rowid, body) VALUES (new.id, new.text); END",
    "CREATE TRIGGER notes_fts_delete AFTER DELETE ON daily_notes BEGIN "
    "DELETE FROM notes_fts WHERE rowid = old.id; END",
)

# Notes a turn can carry at most: each is a few lines.
CANDIDATES = 4


@dataclass(frozen=True)
class Note:
    day: dt.date
    text: str


async def add(session: AsyncSession, chat_id: int, day: dt.date, text_: str) -> None:
    session.add(DailyNote(chat_id=chat_id, day=day, text=text_))


async def chats_to_note(session: AsyncSession, day: dt.date, *, min_messages: int) -> list[int]:
    """Chats with at least `min_messages` stored that UTC day and no note for it yet."""
    start = dt.datetime.combine(day, dt.time(), tzinfo=dt.UTC)
    end = start + dt.timedelta(days=1)
    noted = select(DailyNote.chat_id).where(DailyNote.day == day)
    rows = await session.execute(
        select(StoredMessage.chat_id)
        .where(
            StoredMessage.created_at >= start,
            StoredMessage.created_at < end,
            StoredMessage.chat_id.not_in(noted),
        )
        .group_by(StoredMessage.chat_id)
        .having(func.count(StoredMessage.id) >= min_messages)
    )
    return [int(chat_id) for chat_id in rows.scalars()]


async def day_rows(session: AsyncSession, chat_id: int, day: dt.date) -> list[StoredMessage]:
    """The chat's stored conversation for one UTC day, oldest first."""
    start = dt.datetime.combine(day, dt.time(), tzinfo=dt.UTC)
    result = await session.execute(
        select(StoredMessage)
        .where(
            StoredMessage.chat_id == chat_id,
            StoredMessage.created_at >= start,
            StoredMessage.created_at < start + dt.timedelta(days=1),
        )
        .order_by(StoredMessage.id)
    )
    return list(result.scalars())


async def search(
    session: AsyncSession,
    chat_id: int,
    words: Sequence[str],
    *,
    since: dt.date | None = None,
    until: dt.date | None = None,
    before_day: dt.date | None = None,
    limit: int = CANDIDATES,
) -> list[Note]:
    """This chat's notes matching any of `words`, best first; or a period's, newest first.

    Any one word, unlike conversation's two: a note is a handful of topic
    words, written to be found. `before_day` leaves out that day and later.
    """
    if not words and since is None and until is None:
        return []
    # "-" marks a day the model found nothing worth noting. Left out in the
    # query, never after: filtered after the LIMIT, a run of quiet days would
    # fill every candidate and hide the real notes behind them.
    bound = "AND n.text != '-' "
    values: dict[str, Any] = {"chat_id": chat_id, "limit": limit}
    for name, value, op in (
        ("since", since, ">="),
        ("until", until, "<="),
        ("before_day", before_day, "<"),
    ):
        if value is not None:
            bound += f"AND n.day {op} :{name} "
            values[name] = value.isoformat()
    # `bound` is only the fixed clauses above, every value a bound parameter.
    if words:
        values["expression"] = " OR ".join('"' + w.replace('"', '""') + '"' for w in words)
        query = (
            "SELECT n.day, n.text FROM notes_fts JOIN daily_notes AS n ON n.id = notes_fts.rowid "  # noqa: S608
            f"WHERE notes_fts MATCH :expression AND n.chat_id = :chat_id {bound}"
            "ORDER BY bm25(notes_fts) LIMIT :limit"
        )
    else:
        query = (
            "SELECT n.day, n.text FROM daily_notes AS n WHERE n.chat_id = :chat_id "  # noqa: S608
            f"{bound}ORDER BY n.day DESC LIMIT :limit"
        )
    rows = (await session.execute(text(query), values)).all()
    return [Note(day=dt.date.fromisoformat(str(day)[:10]), text=str(body)) for day, body in rows]


async def forget_speaker(session: AsyncSession, chat_id: int, user_id: int) -> int:
    """Delete this chat's notes for every day `user_id` spoke. Returns how many went.

    The owner's choice (2026-11-24): a note is told to name nobody, but could
    still describe what one person said, so /forgetme and /optout take every
    note of a day that person was in, enforced here rather than trusted to the
    prompt. Their days are read from their stored messages, which those
    commands leave in place.
    """
    rows = await session.execute(
        select(StoredMessage.speaker, StoredMessage.created_at).where(
            StoredMessage.chat_id == chat_id, StoredMessage.role == "user"
        )
    )
    days = {
        created.astimezone(dt.UTC).date() if created.tzinfo else created.date()
        for speaker, created in rows
        if recall.speaker_id(speaker) == user_id
    }
    if not days:
        return 0
    result = await session.execute(
        delete(DailyNote).where(DailyNote.chat_id == chat_id, DailyNote.day.in_(days))
    )
    await recall.scrub(session)
    return cast(CursorResult[Any], result).rowcount or 0


async def purge(session: AsyncSession, *, before: dt.date) -> int:
    """Delete every chat's notes for days before `before`, with the conversation they summarise."""
    result = await session.execute(delete(DailyNote).where(DailyNote.day < before))
    await recall.scrub(session)
    return cast(CursorResult[Any], result).rowcount or 0


async def clear(session: AsyncSession, chat_id: int) -> int:
    """Delete a chat's notes, as /reset deletes its conversation."""
    result = await session.execute(delete(DailyNote).where(DailyNote.chat_id == chat_id))
    await recall.scrub(session)
    return cast(CursorResult[Any], result).rowcount or 0
