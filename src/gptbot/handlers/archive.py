"""Keeping a group's messages for good, and searching them for the model (Phase 51).

Only in a group on ARCHIVE_CHAT_IDS that is allowlisted as a whole and has
/monitor on. Imports nothing from handlers/chat.py, which imports this.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from telegram import Message

from gptbot.chat import archive as shown
from gptbot.chat import recall as recollection
from gptbot.chat.receipts import Receipts
from gptbot.core import identity
from gptbot.db import archive, chatter, preferences, recall, usage
from gptbot.db.models import LOOKBACK
from gptbot.db.session import Database
from gptbot.llm.history import HistoryRequest, HistorySearch
from gptbot.llm.lookback import Reader
from gptbot.log import get_logger

log = get_logger(__name__)

# ARCHIVE_CHAT_IDS, as a frozenset. A supergroup move swaps an ID in it.
ARCHIVE_CHATS_KEY = "archive_chat_ids"
# What reads whole conversations for a look back (llm/lookback.py), when one is set.
READER_KEY = "archive_reader"


def archived(bot_data: dict[str, Any], chat_id: int) -> bool:
    """Whether this chat's messages are kept for good."""
    chats = bot_data.get(ARCHIVE_CHATS_KEY)
    return isinstance(chats, frozenset) and chat_id in chats


def follow(bot_data: dict[str, Any], old: int, new: int) -> None:
    """Carry the setting across when a group becomes a supergroup (handlers/supergroup.py)."""
    chats = bot_data.get(ARCHIVE_CHATS_KEY)
    if isinstance(chats, frozenset) and old in chats:
        bot_data[ARCHIVE_CHATS_KEY] = (chats - {old}) | {new}


async def keep(message: Message, bot_data: dict[str, Any], database: object, text: str) -> None:
    """Keep one group message for good, if its chat does that. Never raises.

    The caller has checked that the group is allowlisted as a whole. Messages to the bot
    included, since its own copy of those is deleted after HISTORY_KEEP_DAYS.
    A failure is logged by its kind alone: the database's words quote the message.
    Not a bot's, and not what an inline bot wrote for someone.
    """
    user = message.from_user
    if not archived(bot_data, message.chat_id) or not isinstance(database, Database):
        return
    if user is None or user.is_bot or message.via_bot is not None:
        return
    words = shown.kept_text(text, forwarded=message.forward_origin is not None)
    if words is None:
        return
    try:
        async with database.session() as db:
            if not await preferences.watching(db, message.chat_id):
                return
            if await chatter.opted_out(db, message.chat_id, user.id):
                return
            await archive.add(
                db,
                [
                    {
                        "chat_id": message.chat_id,
                        "user_id": user.id,
                        "speaker": identity.brief(user),
                        "text": words,
                        "telegram_message_id": message.message_id,
                        "sent_at": message.date,
                    }
                ],
            )
    except SQLAlchemyError as exc:
        log.warning("archive_keep_failed", chat_id=message.chat_id, error=type(exc).__name__)


async def edited(message: Message, bot_data: dict[str, Any], database: object, text: str) -> None:
    """Carry an edit into the kept copy. Never raises: nobody asked the bot anything."""
    if not archived(bot_data, message.chat_id) or not isinstance(database, Database):
        return
    words = shown.kept_text(text, forwarded=message.forward_origin is not None)
    if words is None:
        return
    try:
        async with database.session() as db:
            await archive.edit(db, message.chat_id, message.message_id, words)
    except SQLAlchemyError as exc:
        log.warning("archive_edit_failed", chat_id=message.chat_id, error=type(exc).__name__)


def searcher(
    bot_data: dict[str, Any],
    database: Database,
    chat_id: int,
    *,
    before: dt.datetime,
    receipts: Receipts | None,
) -> HistorySearch | None:
    """The search of what this chat keeps for good, or None where it keeps nothing.

    `before` is when the question was sent, so it never finds itself. What
    the window or the chat's stored conversation holds is found there.
    """
    if not archived(bot_data, chat_id):
        return None

    async def counts(
        db: AsyncSession, request: HistoryRequest, words: list[str], users: list[int]
    ) -> list[str]:
        """The numbers someone may be asking for, whatever else was found.

        In the days asked about and then over all time: the model asks about
        the wrong year, and a none for it must not read as a none for ever.
        """
        lines = await tallies(db, request, words, users)
        if request.since or request.until:
            ever = replace(request, since=None, until=None)
            if words or users:
                lines += [shown.ALL_TIME, *await tallies(db, ever, words, users)]
        return lines

    async def tallies(
        db: AsyncSession, request: HistoryRequest, words: list[str], users: list[int]
    ) -> list[str]:
        called = shown.names(
            [*await recall.speakers(db, chat_id), *await archive.people(db, chat_id)]
        )
        since, until = request.since, request.until

        async def many(expression: str | None, whose: list[int]) -> archive.Tally:
            return await archive.tally(
                db, chat_id, expression, before=before, users=whose, since=since, until=until
            )

        # Asked what someone said, their use of a word; asked about a name
        # alone, everyone's use of it, beside how much they wrote.
        saying = users if request.person else []
        lines: list[str] = []
        most = shown.NAMED if len(words) == 1 else shown.NAMED_EACH
        for word in words:
            lines.append(
                shown.counted(
                    f'Messages with "{word}"', await many(f'"{word}"', saying), called, most=most
                )
            )
        phrased = recollection.plain_words(request.query)
        if words and len(phrased) > 1:
            # A phrase as asked for, common words and all.
            phrase = " ".join(phrased)
            together = await many(f'"{phrase}"', saying)
            if together.total:
                lines.append(
                    shown.counted(f'Messages with the phrase "{phrase}"', together, called)
                )
        if not words or users:
            everything = await many(None, users)
            lines.append(shown.counted("Messages in all", everything, called))
            # Over a few weeks who went quiet says nothing about anyone.
            whole = since is None or (until or before.date()) - since > archive.LONG
            if users or whole:
                asked = users or [user for user, _ in everything.people[: shown.NAMED]]
                gaps = await archive.silences(
                    db,
                    chat_id,
                    asked,
                    before=before,
                    since=since,
                    until=until,
                    each=3 if len(asked) == 1 else 1,
                )
                if gaps:
                    lines.append(shown.quiet(gaps, called))
        return lines

    async def look_back(
        parts: tuple[archive.Part, ...], called: dict[int, str], count: int
    ) -> tuple[str | None, bool]:
        """Notes on what happened in `parts`, and whether every part has some.

        Outside any database session, since it takes 10 to 20 seconds. One
        usage row for all of it, written whatever came of the notes.
        """
        reader = bot_data.get(READER_KEY)
        if not parts or not isinstance(reader, Reader):
            return None, False
        sent = [shown.transcript(part, called) for part in parts]
        written = await reader.read(sent)
        done = [completion for completion in written if completion is not None]
        read = sum(len(said) for part in parts for said in part.conversations)
        log.info(
            "archive_read",
            parts=len(parts),
            failed=len(parts) - len(done),
            cut_short=sum(one.finish_reason == "length" for one in done),
            messages=read,
            of=count,
            cost_usd=round(sum(one.cost or 0 for one in done), 4),
        )
        if done:
            try:
                async with database.session() as db:
                    await usage.record(
                        db,
                        chat_id=chat_id,
                        model=done[0].model or reader.model,
                        prompt_tokens=sum(one.prompt_tokens for one in done),
                        completion_tokens=sum(one.completion_tokens for one in done),
                        cost=(
                            sum(one.cost or 0 for one in done)
                            if any(one.cost is not None for one in done)
                            else None
                        ),
                        cached_tokens=sum(one.cached_tokens or 0 for one in done),
                        cache_write_tokens=sum(one.cache_write_tokens or 0 for one in done),
                        provider=done[0].provider,
                        streamed=False,
                        kind=LOOKBACK,
                    )
            except SQLAlchemyError as exc:
                log.warning("lookback_not_recorded", error=type(exc).__name__)
        lines = [
            shown.noted(one.text, cut=one.finish_reason == "length") if one is not None else []
            for one in written
        ]
        told = [(period, said) for (period, _), said in zip(sent, lines, strict=True)]
        return shown.notes_block(told, read=read, count=count), all(lines)

    async def search(request: HistoryRequest) -> str | None:
        words = recollection.terms(request.query) or recollection.plain_words(request.query)
        async with database.session() as db:
            first = await archive.first_kept(db, chat_id)
            if first is None:
                return None
            # Both, since an export names people without their handles.
            labels = [*await archive.people(db, chat_id), *await recall.speakers(db, chat_id)]
            meant = (
                recollection.labels_for(request.person, labels)
                if request.person
                else recollection.named_by(words, labels)
            )
            users = sorted({user for label in meant if (user := recall.speaker_id(label))})
            if request.person and not users:
                # A nickname nobody goes by here: look for it being said instead.
                words = recollection.terms(f"{request.person} {request.query}")
            theirs = bool(request.person and users)
            # What names them, not every word of a display name: "canoe" is still a
            # word to look for from a Robin who writes "Robin | Canoe Club" there.
            own = set(recollection.plain_words(request.person or ""))
            own |= {name.split()[0] for name in shown.names(meant).values() if name}
            topic = (
                [word for word in words if word not in {name.casefold() for name in own}]
                if theirs
                else words
            )
            # Asked what someone said, only theirs; asked about a name alone,
            # what they said as well as where they were mentioned.
            found = (
                await archive.search(
                    db,
                    chat_id,
                    topic,
                    before=before,
                    users=users if theirs else (),
                    since=request.since,
                    until=request.until,
                )
                if topic or not users
                else archive.Matches()
            )
            said = None
            if users and not (theirs and found.passages):
                rows, total = await archive.said_by(
                    db,
                    chat_id,
                    users,
                    before=before,
                    since=request.since,
                    until=request.until,
                    limit=shown.PERSON_ROWS,
                )
                room = shown.MENTIONED_TOKEN_CAP if found.passages else 0
                said = shown.said_block(rows, total, cap=shown.PERSON_TOKEN_CAP - room)
            numbers = await counts(db, request, topic, users)
            # A person's first, or a word's when the days asked for may miss it.
            openings: list[archive.Passage] = []
            asked = [f'"{word}"' for word in topic] if theirs or not users else []
            if (asked and (request.since or request.until)) or (users and not asked):
                for whose in [[user] for user in users[:3]] or [[]]:
                    opening = await archive.first_of(
                        db,
                        chat_id,
                        " AND ".join(asked) or None,
                        before=before,
                        users=whose,
                    )
                    openings += [opening] if opening is not None else []
            called = shown.names(labels)
            # A look back over everyone's messages, not one person's or a word's.
            parts = (
                await archive.conversations(
                    db, chat_id, before=before, since=request.since, until=request.until
                )
                if found.period and not users and READER_KEY in bot_data
                else ()
            )
        notes, all_read = await look_back(parts, called, found.count)
        long = not all_read and found.period and len(found.passages) > archive.PASSAGES
        cap = shown.LONG_TOKEN_CAP if long else shown.TOKEN_CAP
        start = receipts.next_number if receipts is not None else 1
        opened, first_marks = shown.firsts(openings, topic, start=start)
        passages, marks = shown.block(
            found,
            topic,
            start=start + len(first_marks),
            cap=shown.MENTIONED_TOKEN_CAP if said else cap,
        )
        if receipts is not None:
            receipts.add((*first_marks, *marks))
        # Counts, never a word of it.
        log.info(
            "archive_searched",
            person=bool(request.person),
            matched=found.count,
            passages=len(marks),
            said=bool(said),
        )
        pieces = [piece for piece in (said, passages) if piece]
        reach = shown.covered(
            first,
            limited=request.since is not None or request.until is not None,
            matched=bool(pieces),
        )
        told = shown.counts_block(numbers, limited=bool(request.since or request.until))
        blocks = [reach, told, opened, notes, *pieces, shown.TELLING if notes else None]
        return "\n".join(block for block in blocks if block)

    return search
