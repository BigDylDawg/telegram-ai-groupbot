"""Keeping a group's messages for good, and searching them for the model (Phase 51).

Only in a group on ARCHIVE_CHAT_IDS that is allowlisted as a whole and has
/monitor on. Imports nothing from handlers/chat.py, which imports this.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from telegram import Message

from gptbot.chat import archive as shown
from gptbot.chat import recall as recollection
from gptbot.chat.receipts import Receipts
from gptbot.core import identity
from gptbot.db import archive, chatter, preferences, recall
from gptbot.db.session import Database
from gptbot.llm.history import HistoryRequest, HistorySearch
from gptbot.log import get_logger

log = get_logger(__name__)

# ARCHIVE_CHAT_IDS, as a frozenset. A supergroup move swaps an ID in it.
ARCHIVE_CHATS_KEY = "archive_chat_ids"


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

    async def search(request: HistoryRequest) -> str | None:
        words = recollection.terms(request.query) if request.query else []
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
            own = recollection.names_in(meant)
            topic = [word for word in words if word not in own] if theirs else words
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
        passages, marks = shown.block(
            found,
            topic,
            start=receipts.next_number if receipts is not None else 1,
            cap=shown.MENTIONED_TOKEN_CAP if said else shown.TOKEN_CAP,
        )
        if receipts is not None:
            receipts.add(marks)
        # Counts, never a word of it.
        log.info(
            "archive_searched",
            person=bool(request.person),
            matched=found.count,
            passages=len(marks),
            said=bool(said),
        )
        parts = [part for part in (said, passages) if part]
        reach = shown.covered(
            first,
            limited=request.since is not None or request.until is not None,
            matched=bool(parts),
        )
        return "\n".join([reach, *parts])

    return search
