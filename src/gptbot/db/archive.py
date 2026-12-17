"""A group's messages kept for good, and searching them (Phase 51, PROJECT_PLAN.md 5.39).

Apart from `messages`, which is what was said to the bot and is deleted after
HISTORY_KEEP_DAYS, and from `chatter`, which is the last day. Filled from a
Telegram export (gptbot/archive_load.py) and as people write, in a chat on
ARCHIVE_CHAT_IDS alone. What a find looks like on a turn is chat/archive.py.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import CursorResult, Table, and_, func, or_, select, text
from sqlalchemy import delete as sql_delete
from sqlalchemy import update as sql_update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import ArchivedMessage, ArchiveForgotten, ChatOptOut, StoredMessage
from gptbot.db.recall import match_expression
from gptbot.db.reminders import utc

# Created by migration 0035; here for Database.create_all, and checked equal by
# test_migrate.py.
SCHEMA: tuple[str, ...] = (
    "CREATE VIRTUAL TABLE archive_fts USING fts5("
    "body, content='', contentless_delete=1, "
    "tokenize='porter unicode61 remove_diacritics 2')",
    "INSERT INTO archive_fts(archive_fts, rank) VALUES ('secure-delete', 1)",
    "CREATE TRIGGER archive_fts_insert AFTER INSERT ON archive BEGIN "
    "INSERT INTO archive_fts(rowid, body) VALUES (new.id, new.text); END",
    "CREATE TRIGGER archive_fts_delete AFTER DELETE ON archive BEGIN "
    "DELETE FROM archive_fts WHERE rowid = old.id; END",
    "CREATE TRIGGER archive_fts_update AFTER UPDATE OF text ON archive BEGIN "
    "DELETE FROM archive_fts WHERE rowid = old.id; "
    "INSERT INTO archive_fts(rowid, body) VALUES (new.id, new.text); END",
)

# Matches ranked before any are chosen, and how many get their surroundings read.
CANDIDATES = 40
PASSAGES = 14

# A look back over longer than this reads more, so that a year is more than a
# dozen moments of it.
LONG = dt.timedelta(days=45)
LONG_PASSAGES = 45
# A look back over more messages than this has whole conversations read for it.
READ_FROM = 150
# One reading: about 20,000 tokens. A message is clipped, and its time and name
# take some room too.
PART_CHARS = 50_000
READ_CLIP = 300
LINE_CHARS = 16
# A longer conversation is taken in pieces, or the longest would never fit.
PIECE = 150
# The time is cut into this many parts, each with an equal share of what is read.
SLICES = 12
# A moment is picked by a message a person would want quoted: not a pasted wall.
QUOTABLE_CHARS = 300

# What is read around a match. Chat messages are short, so a
# match alone rarely says anything.
BEFORE, AFTER = 3, 5
AROUND = dt.timedelta(minutes=15)

# A message shorter than this says nothing about a person or a period.
TELLING_CHARS = 25


@dataclass(frozen=True)
class Passage:
    """A match with the messages around it, oldest first."""

    rows: tuple[ArchivedMessage, ...]
    # The row that matched: what a receipt links to.
    match: ArchivedMessage


@dataclass(frozen=True)
class Matches:
    """What a search found: passages best first, and how much matched in all."""

    passages: tuple[Passage, ...] = ()
    count: int = 0
    first: dt.datetime | None = None
    last: dt.datetime | None = None
    # Moments from a period rather than matches for words.
    period: bool = False


@dataclass(frozen=True)
class Part:
    """Whole conversations from one part of a period, oldest first."""

    conversations: tuple[tuple[ArchivedMessage, ...], ...]


@dataclass(frozen=True)
class Tally:
    """How many messages hold something, by person and by year, and when it began and ended."""

    total: int
    people: tuple[tuple[int, int], ...] = ()
    years: tuple[tuple[str, int], ...] = ()
    first: dt.datetime | None = None
    last: dt.datetime | None = None


@dataclass(frozen=True)
class Silence:
    """The time between two messages in a row from one person."""

    user_id: int
    after: dt.datetime
    until: dt.datetime


def _count(result: object) -> int:
    return cast(CursorResult[Any], result).rowcount or 0


async def add(session: AsyncSession, rows: Iterable[dict[str, Any]]) -> int:
    """Keep messages, leaving out any already kept. Returns how many were new."""
    values = list(rows)
    if not values:
        return 0
    # The table, not the mapped class: the ORM's bulk insert reports no count.
    table = cast(Table, ArchivedMessage.__table__)
    done = await session.execute(insert(table).on_conflict_do_nothing(), values)
    return _count(done)


async def edit(session: AsyncSession, chat_id: int, telegram_message_id: int, words: str) -> int:
    """Carry an edit into the kept copy. Only a message still kept can match."""
    return _count(
        await session.execute(
            sql_update(ArchivedMessage)
            .where(
                ArchivedMessage.chat_id == chat_id,
                ArchivedMessage.telegram_message_id == telegram_message_id,
            )
            .values(text=words)
        )
    )


async def forget_person(
    session: AsyncSession, chat_id: int, user_id: int, *, now: dt.datetime
) -> int:
    """Delete everything kept from this person here, and stop an export restoring it."""
    removed = _count(
        await session.execute(
            sql_delete(ArchivedMessage).where(
                ArchivedMessage.chat_id == chat_id, ArchivedMessage.user_id == user_id
            )
        )
    )
    await session.execute(
        insert(ArchiveForgotten)
        .values(chat_id=chat_id, user_id=user_id, forgotten_at=now)
        .on_conflict_do_update(index_elements=["chat_id", "user_id"], set_={"forgotten_at": now})
    )
    if removed:
        await scrub(session)
    return removed


async def scrub(session: AsyncSession) -> None:
    """Rewrite the index without what was deleted from it; see recall.scrub."""
    await session.flush()
    await session.execute(text("INSERT INTO archive_fts(archive_fts) VALUES ('optimize')"))


async def unwanted(session: AsyncSession, chat_id: int) -> dict[int, dt.datetime | None]:
    """Whose messages an export may not bring back: up to when, or None for all of them."""
    forgotten = await session.execute(
        select(ArchiveForgotten.user_id, ArchiveForgotten.forgotten_at).where(
            ArchiveForgotten.chat_id == chat_id
        )
    )
    found: dict[int, dt.datetime | None] = {user: utc(at) for user, at in forgotten.all()}
    return found | dict.fromkeys(await _opted_out(session, chat_id))


async def first_kept(session: AsyncSession, chat_id: int) -> dt.datetime | None:
    """When the oldest message kept here was sent: how far back a search looks."""
    first = await session.scalar(
        select(func.min(ArchivedMessage.sent_at)).where(ArchivedMessage.chat_id == chat_id)
    )
    return utc(first) if first is not None else None


async def people(session: AsyncSession, chat_id: int) -> list[str]:
    """Each person's latest attribution here, but for anyone opted out.

    The latest alone: reading every one a person has had means reading every
    message, half a second over years of them.
    """
    out = await _opted_out(session, chat_id)
    latest = (
        select(ArchivedMessage.user_id, func.max(ArchivedMessage.sent_at).label("at"))
        .where(ArchivedMessage.chat_id == chat_id)
        .group_by(ArchivedMessage.user_id)
        .subquery()
    )
    found = await session.execute(
        select(ArchivedMessage.user_id, func.max(ArchivedMessage.speaker))
        .join(
            latest,
            and_(
                ArchivedMessage.user_id == latest.c.user_id,
                ArchivedMessage.sent_at == latest.c.at,
            ),
        )
        .where(ArchivedMessage.chat_id == chat_id)
        .group_by(ArchivedMessage.user_id)
    )
    return [speaker for user, speaker in found.all() if user not in out]


async def _opted_out(session: AsyncSession, chat_id: int) -> set[int]:
    rows = await session.execute(select(ChatOptOut.user_id).where(ChatOptOut.chat_id == chat_id))
    return set(rows.scalars())


def _midnight(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(), tzinfo=dt.UTC)


def _stored(moment: dt.datetime) -> str:
    """A UTC time as SQLite holds it, so a comparison in plain SQL is like for like."""
    return f"{utc(moment):%Y-%m-%d %H:%M:%S.%f}"


def _bounds(
    chat_id: int,
    users: Sequence[int],
    since: dt.date | None,
    until: dt.date | None,
    before: dt.datetime,
) -> tuple[str, dict[str, Any]]:
    """The WHERE every search shares, over `archive AS a`, and its values."""
    last = _midnight(until + dt.timedelta(days=1)) if until is not None else before
    where = "a.chat_id = :chat_id AND a.sent_at < :before"
    values: dict[str, Any] = {"chat_id": chat_id, "before": _stored(min(last, utc(before)))}
    if since is not None:
        where += " AND a.sent_at >= :since"
        values["since"] = _stored(_midnight(since))
    if users:
        names = {f"user{index}": user for index, user in enumerate(users)}
        where += f" AND a.user_id IN ({', '.join(f':{name}' for name in names)})"
        values |= names
    return where, values


async def search(
    session: AsyncSession,
    chat_id: int,
    words: Sequence[str],
    *,
    before: dt.datetime,
    users: Sequence[int] = (),
    since: dt.date | None = None,
    until: dt.date | None = None,
) -> Matches:
    """Messages matching two of `words`, or any one when no message has two, best first.

    The earliest and the latest match lead the rest: "when did we first" is
    asked as often as "what did we say about", and neither is a good match for
    its words. With no words, moments from all over the period instead, so "what
    went on in March 2021" is more than its last hour. What is still in `messages`
    is left to the search of those.
    """
    where, values = _bounds(chat_id, users, since, until, before)
    if not words:
        if since is None and until is None and not users:
            return Matches()
        return await _spread(session, chat_id, where, values)
    # CROSS JOIN is SQLite's way to fix the order: the index first. Left to
    # choose, it walked the whole chat and asked the index about each message,
    # 46 seconds over a few hundred thousand against a few hundredths of one.
    source = "archive_fts CROSS JOIN archive AS a ON a.id = archive_fts.rowid"
    for expression in (match_expression(words), " OR ".join(f'"{word}"' for word in words)):
        asked = values | {"expression": expression}
        matching = f"archive_fts MATCH :expression AND {where}"
        figures = "count(*), min(a.sent_at), max(a.sent_at)"
        counting = f"SELECT {figures} FROM {source} WHERE {matching}"  # noqa: S608
        count, first, last = (await session.execute(text(counting), asked)).one()
        if count:
            break
    else:
        return Matches()
    ranked = [
        int(row)
        for query in (
            f"SELECT a.id FROM {source} WHERE {matching} ORDER BY a.sent_at LIMIT 1",  # noqa: S608
            f"SELECT a.id FROM {source} WHERE {matching} ORDER BY a.sent_at DESC LIMIT 1",  # noqa: S608
            f"SELECT a.id FROM {source} WHERE {matching} "  # noqa: S608
            f"ORDER BY bm25(archive_fts) LIMIT {CANDIDATES}",
        )
        for row in (await session.execute(text(query), asked)).scalars()
    ]
    return Matches(
        passages=await _passages(session, chat_id, list(dict.fromkeys(ranked)), before),
        count=int(count),
        first=dt.datetime.fromisoformat(first).replace(tzinfo=dt.UTC),
        last=dt.datetime.fromisoformat(last).replace(tzinfo=dt.UTC),
    )


async def _spread(
    session: AsyncSession, chat_id: int, where: str, values: dict[str, Any]
) -> Matches:
    """Moments over everything `where` allows, shared out over the time and the people."""
    rows = [
        (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
        for row in (
            await session.execute(
                text(
                    "SELECT a.id, a.user_id, unixepoch(a.sent_at), length(a.text) "  # noqa: S608
                    f"FROM archive AS a WHERE {where} ORDER BY a.sent_at, a.id"
                ),
                values,
            )
        ).all()
    ]
    if not rows:
        return Matches()
    first, last = (dt.datetime.fromtimestamp(rows[end][2], tz=dt.UTC) for end in (0, -1))
    count = LONG_PASSAGES if last - first > LONG else PASSAGES
    # A thread, since a busy year is a hundred thousand rows to go through.
    ids = await asyncio.to_thread(moments, rows, count)
    return Matches(
        passages=await _passages(
            session, chat_id, ids, dt.datetime.fromisoformat(values["before"]), count
        ),
        count=len(rows),
        first=first,
        last=last,
        period=True,
    )


async def conversations(
    session: AsyncSession,
    chat_id: int,
    *,
    before: dt.datetime,
    since: dt.date | None,
    until: dt.date | None,
) -> tuple[Part, ...]:
    """The conversations to read whole, in up to SLICES parts; none when little was said."""
    where, values = _bounds(chat_id, (), since, until, before)
    out = await _opted_out(session, chat_id)
    if out:
        where += f" AND a.user_id NOT IN ({', '.join(str(int(user)) for user in out)})"
    found = await session.execute(
        text(
            "SELECT a.id, a.user_id, unixepoch(a.sent_at), length(a.text) "  # noqa: S608
            f"FROM archive AS a WHERE {where} ORDER BY a.sent_at, a.id"
        ),
        values,
    )
    rows = [(int(row[0]), int(row[1]), int(row[2]), int(row[3])) for row in found]
    if len(rows) < READ_FROM:
        return ()
    parts = []
    for chosen in await asyncio.to_thread(readings, rows):
        wanted = [one for said in chosen for one in said]
        kept: dict[int, ArchivedMessage] = {}
        # SQLite takes a limited number of values in one statement.
        for start in range(0, len(wanted), 500):
            batch = select(ArchivedMessage).where(
                ArchivedMessage.id.in_(wanted[start : start + 500])
            )
            kept |= {row.id: row for row in (await session.execute(batch)).scalars()}
        parts.append(
            Part(tuple(tuple(kept[one] for one in said if one in kept) for said in chosen))
        )
    return tuple(parts)


def readings(rows: Sequence[tuple[int, int, int, int]]) -> list[list[list[int]]]:
    """Which messages to read, by part and conversation: (id, user, second, length), oldest first.

    When it all fits, the parts are equal in size and everything is read. When
    it does not they are equal in time, so a busy December is not the year, and
    each takes the conversations with the most people and the most said.
    """

    def size(said: Sequence[tuple[int, int, int, int]]) -> int:
        return sum(min(row[3], READ_CLIP) + LINE_CHARS for row in said)

    pieces: list[list[tuple[int, int, int, int]]] = []
    for row in rows:
        last = pieces[-1] if pieces else None
        if last is None or row[2] - last[-1][2] > AROUND.total_seconds() or len(last) == PIECE:
            pieces.append([row])
        else:
            last.append(row)
    total = size(rows)
    # Nine tenths full, since a conversation is not split to fill a part.
    count = math.ceil(total / (PART_CHARS * 0.9))
    whole = count <= SLICES
    count = min(count, SLICES)
    start, span = rows[0][2], max(rows[-1][2] - rows[0][2], 1)
    slices: list[list[list[tuple[int, int, int, int]]]] = [[] for _ in range(count)]
    passed = 0
    for said in pieces:
        share = passed * count // total if whole else (said[0][2] - start) * count // span
        slices[min(count - 1, share)].append(said)
        passed += size(said)
    chosen: list[list[list[int]]] = []
    for part in slices:
        # Everything, or what fits: a part that is all read may run a little over.
        room, taken = (total if whole else PART_CHARS), []
        for said in sorted(part, key=lambda one: -len({row[1] for row in one}) * len(one)):
            if (needed := size(said)) <= room:
                room -= needed
                taken.append(said)
        taken.sort(key=lambda said: said[0][2])
        if taken:
            chosen.append([[row[0] for row in said] for said in taken])
    return chosen


def moments(rows: Sequence[tuple[int, int, int, int]], count: int) -> list[int]:
    """The messages to read around, best first: (id, user, second, length), oldest first.

    Evenly spaced messages made a year out of whoever wrote most (2026-12-17).
    Here the time is cut into SLICES, and each gives in turn its conversation
    with the most people in it, entered at a message from whoever has been
    picked least so far. Taking turns means a cut at any size is still the
    whole time.
    """
    start, span = rows[0][2], max(rows[-1][2] - rows[0][2], 1)
    slices: list[list[list[tuple[int, int, int, int]]]] = [[] for _ in range(SLICES)]
    previous: int | None = None
    for row in rows:
        here = slices[min(SLICES - 1, (row[2] - start) * SLICES // span)]
        if previous is None or row[2] - previous > AROUND.total_seconds() or not here:
            here.append([])
        here[-1].append(row)
        previous = row[2]
    for conversations in slices:
        conversations.sort(key=lambda said: (-len({row[1] for row in said}), -len(said)))
    picked: list[int] = []
    times: Counter[int] = Counter()
    for turn in range(count):
        before = len(picked)
        for conversations in slices:
            if turn >= len(conversations) or len(picked) == count:
                continue
            said = conversations[turn]
            quotable = [row for row in said if TELLING_CHARS <= row[3] <= QUOTABLE_CHARS] or said
            chosen = min(quotable, key=lambda row: (times[row[1]], -row[3]))
            times[chosen[1]] += 1
            picked.append(chosen[0])
        if len(picked) == before:
            break
    return picked


async def tally(
    session: AsyncSession,
    chat_id: int,
    expression: str | None,
    *,
    before: dt.datetime,
    users: Sequence[int] = (),
    since: dt.date | None = None,
    until: dt.date | None = None,
) -> Tally:
    """How many messages match an FTS5 `expression`, or how many there are with None."""
    where, values = _bounds(chat_id, users, since, until, before)
    source = "archive AS a"
    if expression is not None:
        source = "archive_fts CROSS JOIN archive AS a ON a.id = archive_fts.rowid"
        where = f"archive_fts MATCH :expression AND {where}"
        values["expression"] = expression
    rows = (
        await session.execute(
            text(
                "SELECT a.user_id, substr(a.sent_at, 1, 4) AS year, count(*), "  # noqa: S608
                "min(a.sent_at), max(a.sent_at) "
                f"FROM {source} WHERE {where} GROUP BY a.user_id, year"
            ),
            values,
        )
    ).all()
    out = await _opted_out(session, chat_id)
    people: Counter[int] = Counter()
    years: Counter[str] = Counter()
    ends: list[str] = []
    for user, year, count, earliest, latest in rows:
        if user not in out:
            people[int(user)] += int(count)
            years[str(year)] += int(count)
            ends += [str(earliest), str(latest)]
    return Tally(
        total=sum(people.values()),
        people=tuple(people.most_common()),
        years=tuple(sorted(years.items())),
        first=dt.datetime.fromisoformat(min(ends)).replace(tzinfo=dt.UTC) if ends else None,
        last=dt.datetime.fromisoformat(max(ends)).replace(tzinfo=dt.UTC) if ends else None,
    )


async def first_of(
    session: AsyncSession,
    chat_id: int,
    expression: str | None,
    *,
    before: dt.datetime,
    users: Sequence[int] = (),
) -> Passage | None:
    """The earliest message of all that matches, or that these people wrote, and what followed."""
    where, values = _bounds(chat_id, users, None, None, before)
    source = "archive AS a"
    if expression is not None:
        source = "archive_fts CROSS JOIN archive AS a ON a.id = archive_fts.rowid"
        where = f"archive_fts MATCH :expression AND {where}"
        values["expression"] = expression
    out = await _opted_out(session, chat_id)
    if out:
        where += f" AND a.user_id NOT IN ({', '.join(str(int(user)) for user in out)})"
    query = f"SELECT a.id FROM {source} WHERE {where} ORDER BY a.sent_at, a.id LIMIT 1"  # noqa: S608
    found = await session.scalar(text(query), values)
    hit = await session.get(ArchivedMessage, found) if found is not None else None
    if hit is None:
        return None
    rows = [row for row in await _around(session, hit, before) if row.user_id not in out]
    return Passage(rows=tuple(rows), match=hit)


async def silences(
    session: AsyncSession,
    chat_id: int,
    users: Sequence[int],
    *,
    before: dt.datetime,
    since: dt.date | None = None,
    until: dt.date | None = None,
    each: int = 1,
) -> list[Silence]:
    """Each of these people's `each` longest times between two messages, longest first."""
    found: list[Silence] = []
    for user in users:
        where, values = _bounds(chat_id, [user], since, until, before)
        rows = await session.execute(
            text(
                "SELECT earlier, at FROM (SELECT a.sent_at AS at, "  # noqa: S608
                "lag(a.sent_at) OVER (ORDER BY a.sent_at) AS earlier "
                f"FROM archive AS a WHERE {where}) WHERE earlier IS NOT NULL "
                f"ORDER BY julianday(at) - julianday(earlier) DESC LIMIT {int(each)}"
            ),
            values,
        )
        found += [
            Silence(
                user_id=user,
                after=dt.datetime.fromisoformat(earlier).replace(tzinfo=dt.UTC),
                until=dt.datetime.fromisoformat(at).replace(tzinfo=dt.UTC),
            )
            for earlier, at in rows.all()
        ]
    return sorted(found, key=lambda silence: silence.after - silence.until)


def evenly[T](items: Sequence[T], count: int) -> list[T]:
    """At most `count` of `items`, evenly over them all, the first and last included."""
    if len(items) <= count:
        return list(items)
    step = (len(items) - 1) / max(count - 1, 1)
    return [items[round(index * step)] for index in range(count)]


async def said_by(
    session: AsyncSession,
    chat_id: int,
    users: Sequence[int],
    *,
    before: dt.datetime,
    since: dt.date | None = None,
    until: dt.date | None = None,
    limit: int,
) -> tuple[list[ArchivedMessage], int]:
    """What these people wrote, evenly over the whole time, and how much there is of it."""
    where, values = _bounds(chat_id, users, since, until, before)
    telling = f"{where} AND length(a.text) >= {TELLING_CHARS}"
    ids = list(
        (
            await session.execute(
                text(f"SELECT a.id FROM archive AS a WHERE {telling} ORDER BY a.sent_at"),  # noqa: S608
                values,
            )
        ).scalars()
    )
    chosen = evenly(ids, limit)
    rows = await session.execute(
        select(ArchivedMessage)
        .where(ArchivedMessage.id.in_(chosen))
        .order_by(ArchivedMessage.sent_at, ArchivedMessage.id)
    )
    return list(rows.scalars()), len(ids)


async def _passages(
    session: AsyncSession,
    chat_id: int,
    ranked: Sequence[int],
    before: dt.datetime,
    limit: int = PASSAGES,
) -> tuple[Passage, ...]:
    """Each match with what was said around it, best first, none shown twice."""
    out = await _opted_out(session, chat_id)
    hits = {
        row.id: row
        for row in (
            await session.execute(select(ArchivedMessage).where(ArchivedMessage.id.in_(ranked)))
        ).scalars()
    }
    also_stored = set(
        (
            await session.execute(
                select(StoredMessage.telegram_message_id).where(
                    StoredMessage.chat_id == chat_id,
                    StoredMessage.telegram_message_id.in_(
                        [row.telegram_message_id for row in hits.values()]
                    ),
                )
            )
        ).scalars()
    )
    found: list[Passage] = []
    shown: set[int] = set()
    for row_id in ranked:
        hit = hits.get(row_id)
        if hit is None or hit.id in shown or hit.user_id in out:
            continue
        if hit.telegram_message_id in also_stored:
            continue
        rows = [row for row in await _around(session, hit, before) if row.user_id not in out]
        rows = [row for row in rows if row.id not in shown]
        shown.update(row.id for row in rows)
        found.append(Passage(rows=tuple(rows), match=hit))
        if len(found) == limit:
            break
    return tuple(found)


async def _around(
    session: AsyncSession, hit: ArchivedMessage, before: dt.datetime
) -> list[ArchivedMessage]:
    at, row = ArchivedMessage.sent_at, ArchivedMessage.id
    here = select(ArchivedMessage).where(ArchivedMessage.chat_id == hit.chat_id)
    sent = utc(hit.sent_at)
    # A second holds several messages, so the row ID settles their order.
    # Each bound is given outside the OR as well, which the index cannot use.
    earlier = await session.execute(
        here.where(at >= sent - AROUND, at <= sent, or_(at < sent, and_(at == sent, row < hit.id)))
        .order_by(at.desc(), row.desc())
        .limit(BEFORE)
    )
    later = await session.execute(
        here.where(
            at >= sent,
            at <= sent + AROUND,
            at < utc(before),
            or_(at > sent, and_(at == sent, row > hit.id)),
        )
        .order_by(at, row)
        .limit(AFTER)
    )
    return [*reversed(earlier.scalars().all()), hit, *later.scalars()]
