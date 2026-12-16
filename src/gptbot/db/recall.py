"""Searching stored conversation for a turn (Phase 15, PROJECT_PLAN.md 5.7).

The index is FTS5, contentless, kept in step with `messages` by triggers that
migration 0017 creates, and scrubbed by `scrub` after anything is deleted.
What is searched for, and how a find reads on a turn, is chat/recall.py.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import ChatOptOut, StoredMessage

# More than will ever be sent, because some turn out to be inside the window
# already, and a turn that recalls a topic often discussed today would
# otherwise find only today's.
CANDIDATES = 40

# The most of one person's messages read before choosing which to show.
SAID_ROWS = 2000


def _body(row: str) -> str:
    """What is indexed for a row: a person's own words, or the bot's reply.

    A user row loses its attribution prefix, and any quote line before it, so
    a question naming someone does not match everything they ever said.
    """
    return f"""CASE
        WHEN {row}.role != 'user' OR {row}.speaker IS NULL THEN {row}.content
        WHEN substr({row}.content, 1, length({row}.speaker) + 2) = {row}.speaker || ': '
            THEN substr({row}.content, length({row}.speaker) + 3)
        WHEN instr({row}.content, char(10) || {row}.speaker || ': ') > 0
            THEN substr(
                {row}.content,
                instr({row}.content, char(10) || {row}.speaker || ': ')
                    + length({row}.speaker) + 3
            )
        ELSE {row}.content
    END"""


# The same statements as migration 0017, for Database.create_all, which tests
# use instead of migrating. test_migrate.py checks the two agree. secure-delete
# is on but is not enough by itself: see `scrub`.
SCHEMA: tuple[str, ...] = (
    "CREATE VIRTUAL TABLE messages_fts USING fts5("
    "body, content='', contentless_delete=1, "
    "tokenize='porter unicode61 remove_diacritics 2')",
    "INSERT INTO messages_fts(messages_fts, rank) VALUES ('secure-delete', 1)",
    "CREATE TRIGGER messages_fts_insert AFTER INSERT ON messages BEGIN "
    f"INSERT INTO messages_fts(rowid, body) VALUES (new.id, {_body('new')}); END",
    "CREATE TRIGGER messages_fts_delete AFTER DELETE ON messages BEGIN "
    "DELETE FROM messages_fts WHERE rowid = old.id; END",
    "CREATE TRIGGER messages_fts_update AFTER UPDATE OF content ON messages BEGIN "
    "DELETE FROM messages_fts WHERE rowid = old.id; "
    f"INSERT INTO messages_fts(rowid, body) VALUES (new.id, {_body('new')}); END",
)


@dataclass(frozen=True)
class Exchange:
    """A recalled question and the reply it got, oldest first.

    One row when the other half is gone or never existed: a reply whose
    question fell to /reset between them, or a row from before replies were
    paired. Ranked by the search, so a list of these is best first.
    """

    rows: tuple[StoredMessage, ...]

    @property
    def last_id(self) -> int:
        return self.rows[-1].id


async def scrub(session: AsyncSession) -> None:
    """Rewrite the index without anything deleted from it.

    The triggers make a deleted message unfindable at once, but not gone: FTS5
    marks the row deleted and keeps what it said in the index's own data until
    segments happen to merge, and secure-delete did not change that. Measured
    2026-09-23 on SQLite 3.46: a word said only in a deleted message was still
    in messages_fts_data after the delete, and gone after 'optimize', which
    took 11 ms over 3,000 messages. So whatever deletes or rewrites
    conversation calls this after, and the hourly retention purge always does,
    as the backstop for anything that forgot.
    """
    await session.flush()
    await session.execute(text("INSERT INTO messages_fts(messages_fts) VALUES ('optimize')"))
    # The daily notes' index (Phase 23) holds the same kind of words and is
    # scrubbed on every pass for the same reason.
    await session.execute(text("INSERT INTO notes_fts(notes_fts) VALUES ('optimize')"))


def match_expression(words: Sequence[str]) -> str:
    """An FTS5 query for a row holding any two of `words`, or the one there is.

    Two, because one shared word is how an unrelated conversation from weeks
    ago gets in. In the query rather than filtered after, so the LIMIT counts
    only rows that qualify: filtered after, rows matching one word filled the
    candidates first. Eight words at most make 28 pairs.

    Each word is quoted, which makes it a plain string to FTS5: nothing a user
    types can become an operator, a column filter or a prefix query. The
    words come from chat/recall.py `terms`, which has no quotes to escape,
    but they are doubled anyway so that stays true if that changes.
    """
    quoted = ['"' + word.replace('"', '""') + '"' for word in words]
    if len(quoted) == 1:
        return quoted[0]
    return " OR ".join(f"({a} AND {b})" for a, b in combinations(quoted, 2))


_SPEAKER_ID = re.compile(r"(?:\(|, )id (\d+)[,)]")


def speaker_id(speaker: str | None) -> int | None:
    """The Telegram ID inside a stored attribution, "Name (@h, id 7, ...)"."""
    found = _SPEAKER_ID.search(speaker or "")
    return int(found.group(1)) if found else None


async def speakers(session: AsyncSession, chat_id: int) -> list[str]:
    """Every attribution stored in this chat, newest last, but for anyone opted out.

    One person has several over time: a name, a role or a handle changes.
    """
    labels = (
        await session.execute(
            select(StoredMessage.speaker)
            .where(StoredMessage.chat_id == chat_id, StoredMessage.speaker.is_not(None))
            .group_by(StoredMessage.speaker)
            .order_by(func.max(StoredMessage.id))
        )
    ).scalars()
    opted_out = await _opted_out(session, chat_id)
    return [label for label in labels if label and speaker_id(label) not in opted_out]


async def said_by(
    session: AsyncSession,
    chat_id: int,
    labels: Sequence[str],
    *,
    before: int | None = None,
    since: dt.date | None = None,
    until: dt.date | None = None,
) -> list[StoredMessage]:
    """What was said under any of `labels` (from `speakers`), oldest first, bounded as search is."""
    wanted = select(StoredMessage).where(
        StoredMessage.chat_id == chat_id,
        StoredMessage.role == "user",
        StoredMessage.speaker.in_(list(labels)),
    )
    if before is not None:
        wanted = wanted.where(StoredMessage.id < before)
    if since is not None:
        wanted = wanted.where(StoredMessage.created_at >= _midnight(since))
    if until is not None:
        wanted = wanted.where(StoredMessage.created_at < _midnight(until + dt.timedelta(days=1)))
    newest = wanted.order_by(StoredMessage.id.desc()).limit(SAID_ROWS)
    return list(reversed((await session.execute(newest)).scalars().all()))


def _midnight(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(), tzinfo=dt.UTC)


async def _opted_out(session: AsyncSession, chat_id: int) -> set[int | None]:
    return set(
        (
            await session.execute(select(ChatOptOut.user_id).where(ChatOptOut.chat_id == chat_id))
        ).scalars()
    )


async def search(
    session: AsyncSession,
    chat_id: int,
    words: Sequence[str],
    *,
    before: int | None = None,
    since: dt.date | None = None,
    until: dt.date | None = None,
    labels: Sequence[str] = (),
    limit: int = CANDIDATES,
) -> list[Exchange]:
    """This chat's stored exchanges matching `words`, best first.

    `since` and `until` bound the days searched, both inclusive, in UTC: the
    model's search_history asks for a period ("last month") as often as for
    words (Phase 22). With no words and a period, the newest exchanges of that
    period come back, newest first.

    `labels` keeps to messages under those attributions (from `speakers`), in
    the query rather than after it, so the LIMIT counts only their rows.

    `before` leaves out that row ID and everything after it: the history
    window's first row, since what the window carries is already in front of
    the model, or /retry's question, which is already stored.

    Nobody opted out in the chat is recalled. Their messages to the bot stay
    conversation, but a chime copies a message from someone who never
    addressed the bot into history, and /optout does not reach it there.
    """
    if not words and since is None and until is None:
        return []
    bound = "AND m.id < :before " if before is not None else ""
    # Stored times are UTC text, so a day compares as a string prefix.
    if since is not None:
        bound += "AND m.created_at >= :since "
    if until is not None:
        bound += "AND m.created_at < :until "
    values: dict[str, Any] = {
        "chat_id": chat_id,
        "before": before,
        "limit": limit,
        "since": since.isoformat() if since else None,
        "until": (until + dt.timedelta(days=1)).isoformat() if until else None,
    }
    if labels:
        names = {f"label{index}": label for index, label in enumerate(labels)}
        bound += f"AND m.speaker IN ({', '.join(f':{name}' for name in names)}) "
        values |= names
    if words:
        query = (
            "SELECT m.id FROM messages_fts JOIN messages AS m ON m.id = messages_fts.rowid "
            "WHERE messages_fts MATCH :expression AND m.chat_id = :chat_id "
            f"{bound}ORDER BY bm25(messages_fts) LIMIT :limit"
        )
        values["expression"] = match_expression(words)
    else:
        query = (
            "SELECT m.id FROM messages AS m WHERE m.chat_id = :chat_id "
            f"{bound}ORDER BY m.id DESC LIMIT :limit"
        )
    ranked = [int(row_id) for row_id in (await session.execute(text(query), values)).scalars()]
    if not ranked:
        return []
    opted_out = await _opted_out(session, chat_id)

    # An exchange's two rows are written in one transaction, so they are
    # adjacent IDs; the chat and the roles are checked rather than assumed.
    wanted = {row_id + step for row_id in ranked for step in (-1, 0, 1)}
    rows = {
        row.id: row
        for row in (
            await session.execute(
                select(StoredMessage).where(
                    StoredMessage.chat_id == chat_id, StoredMessage.id.in_(wanted)
                )
            )
        ).scalars()
    }

    exchanges: list[Exchange] = []
    taken: set[int] = set()
    for row_id in ranked:
        hit = rows.get(row_id)
        if hit is None:
            continue
        pair: tuple[StoredMessage, ...]
        if hit.role == "user":
            reply = rows.get(row_id + 1)
            pair = (hit, reply) if reply is not None and reply.role == "assistant" else (hit,)
        else:
            asked = rows.get(row_id - 1)
            pair = (asked, hit) if asked is not None and asked.role == "user" else (hit,)
        pair = tuple(row for row in pair if before is None or row.id < before)
        if not pair or any(row.id in taken for row in pair):
            continue
        if any(speaker_id(row.speaker) in opted_out for row in pair if row.role == "user"):
            continue
        taken.update(row.id for row in pair)
        exchanges.append(Exchange(rows=pair))
    return exchanges
