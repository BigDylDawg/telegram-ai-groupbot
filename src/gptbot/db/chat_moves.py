"""Following a group that becomes a supergroup (PROJECT_PLAN.md 5.19).

Telegram gives the supergroup a new chat ID, and everything this bot keeps per
chat is keyed by the old one, so `move` carries every row across in one
transaction and records the move in `chat_migrations`.

Which tables: every mapped table with a `chat_id` column, read from the
models, so a table added later moves without anyone remembering to list it.
`test_chat_moves.py` names them all, so a new one is still looked at once
for its own Telegram message IDs.

Rows keep their own IDs: an UPDATE of `chat_id`, never a delete and insert,
so the recall index (keyed by row ID, and fed by a trigger that fires only on
`content`) stays in step. `recall.scrub` runs after anyway, as after anything
that rewrites conversation.

Telegram message IDs do not carry across: the old group's messages stay in
the old chat, under its own numbering, and the supergroup counts from its
own. So a stored `telegram_message_id` that is nullable (a stored message, a
reminder's anchor, a quote) is cleared, and a reminder then fires without
replying to anything. Kept group messages (`chatter`) require one, so theirs
are negated: never equal to a supergroup message's, so an edit or a chime
never matches one, and below all of them, so they still read as older.

A key the supergroup already holds (its own preferences, an opt-out, a day's
traffic or note) wins, and the old row is dropped: rows under the new ID can
only have been written after the upgrade, which makes them the newer word.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

from sqlalchemy import CursorResult, Table, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db import recall
from gptbot.db.models import Base, ChatMigration


def per_chat_tables() -> list[Table]:
    """Every mapped table keyed by chat, in dependency order."""
    return [
        table
        for table in Base.metadata.sorted_tables
        if "chat_id" in table.c and table.name != ChatMigration.__tablename__
    ]


@dataclass(frozen=True)
class Moved:
    """What one move carried across, by table: counts only."""

    rows: dict[str, int] = field(default_factory=dict)
    # Rows left under the old ID because the new one already held their key.
    dropped: dict[str, int] = field(default_factory=dict)


def _count(result: object) -> int:
    return cast(CursorResult[Any], result).rowcount or 0


async def move(session: AsyncSession, old: int, new: int) -> Moved | None:
    """Move every row of chat `old` to chat `new`, and record it. None if already moved.

    Telegram sends the migration twice, once in each chat, in either order,
    so the second finds the record and changes nothing.
    """
    if old == new or await session.get(ChatMigration, old) is not None:
        return None
    rows: dict[str, int] = {}
    dropped: dict[str, int] = {}
    for table in per_chat_tables():
        values: dict[str, Any] = {"chat_id": new}
        if "telegram_message_id" in table.c:
            column = table.c.telegram_message_id
            values["telegram_message_id"] = None if column.nullable else -func.abs(column)
        moved = await session.execute(
            update(table)
            .where(table.c.chat_id == old)
            .values(**values)
            .prefix_with("OR IGNORE", dialect="sqlite")
        )
        if count := _count(moved):
            rows[table.name] = count
        # Whatever OR IGNORE left behind: a key the supergroup already holds.
        left = await session.execute(delete(table).where(table.c.chat_id == old))
        if count := _count(left):
            dropped[table.name] = count
    session.add(ChatMigration(old_chat_id=old, new_chat_id=new))
    await recall.scrub(session)
    return Moved(rows=rows, dropped=dropped)


async def recorded(session: AsyncSession) -> list[tuple[int, int]]:
    """Every move made, as (old ID, new ID), oldest first."""
    result = await session.execute(
        select(ChatMigration.old_chat_id, ChatMigration.new_chat_id).order_by(
            ChatMigration.migrated_at
        )
    )
    return [(int(old), int(new)) for old, new in result.all()]
