"""A group that becomes a supergroup keeps its bot (PROJECT_PLAN.md 5.19).

Telegram gives the supergroup a new chat ID and says so twice: a service
message in the old group carrying `migrate_to_chat_id`, and one in the new
supergroup carrying `migrate_from_chat_id`, in either order. Whichever comes
first moves every per-chat row to the new ID (db/chat_moves.py) and records
the move; the second finds the record and does nothing.

ALLOWED_CHAT_IDS still names the old ID until the owner edits it, so a
recorded move whose old ID is allowed allows the new one too (auth.follow_moves),
at once and again at every startup, and the owner is told once, in a plain
direct message, to update the setting. The old ID leaves the set the group
features read, since nothing can be sent there any more.

Thin like every handler. It never raises: the error handler replies to the
message it failed on, and this one is a service message in a chat that may
be gone.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

from sqlalchemy.exc import SQLAlchemyError
from telegram import Bot, Message, Update
from telegram.error import BadRequest, Forbidden, TelegramError
from telegram.ext import ContextTypes

from gptbot.auth import follow_moves
from gptbot.config import Settings
from gptbot.core.traffic import TrafficCounter
from gptbot.db import chat_moves
from gptbot.db.session import Database
from gptbot.handlers import archive
from gptbot.handlers.chat import (
    ALLOWED_CHATS_KEY,
    CLAUDE_KEY,
    DB_KEY,
    OWNER_KEY,
    TRAFFIC_KEY,
    albums_of,
)
from gptbot.llm.claude import ClaudeClient
from gptbot.log import get_logger

log = get_logger(__name__)

# The settings object the guard reads, so a move can widen its allowlist.
SETTINGS_KEY = "settings"

# Plain text, no parse mode: it must arrive whatever else is down.
OWNER_NOTE = (
    "A group I answer in was upgraded to a supergroup, so Telegram gave it a new chat "
    "ID: {new}, where it was {old}. I moved its history and settings to the new ID and "
    "keep answering there. Put {new} in ALLOWED_CHAT_IDS in place of {old} the next "
    "time you change the settings."
)


def moved_ids(message: Message | None) -> tuple[int, int] | None:
    """(old chat ID, new chat ID) from a migration service message, else None."""
    if message is None:
        return None
    if message.migrate_to_chat_id is not None:
        return message.chat_id, message.migrate_to_chat_id
    if message.migrate_from_chat_id is not None:
        return message.migrate_from_chat_id, message.chat_id
    return None


def old_chat_of(update: Update) -> int | None:
    """The chat the allowlist is checked against: the group this one was.

    The message in the new supergroup arrives before anything has allowed
    its ID, so it is judged by the group it came from.
    """
    ids = moved_ids(update.effective_message)
    return ids[0] if ids is not None else None


def follow(bot_data: dict[str, Any], moves: Iterable[tuple[int, int]]) -> set[int]:
    """Allow each new ID whose old one is allowed, and return the old IDs that were.

    The guard reads the settings' set; the group features read
    ALLOWED_CHATS_KEY, which loses the old IDs, since nothing can be sent to a
    group that became a supergroup.
    """
    settings = bot_data.get(SETTINGS_KEY)
    if not isinstance(settings, Settings):
        return set()
    moves = list(moves)
    listed = {old for old, _ in moves if old in settings.allowed_chat_ids}
    for old, new in moves:
        archive.follow(bot_data, old, new)
    # From the set as it stands, never rebuilt from the settings: those keep
    # every old ID the guard was given, and an earlier move's would come back.
    current = bot_data.get(ALLOWED_CHATS_KEY)
    groups = set(current) if isinstance(current, frozenset) else set(settings.allowed_chat_ids)
    groups.update(follow_moves(settings, moves))
    bot_data[ALLOWED_CHATS_KEY] = frozenset(groups - {old for old, _ in moves})
    return listed


async def follow_recorded(bot_data: dict[str, Any]) -> None:
    """At startup: allow every supergroup an allowed group became. Logged while still owed."""
    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        moves = await chat_moves.recorded(db)
    listed = follow(bot_data, moves)
    if listed:
        # Every startup until ALLOWED_CHAT_IDS is updated: the owner's reminder.
        log.info(
            "chat_migrations_followed",
            moves=[(old, new) for old, new in moves if old in listed],
        )


async def on_migrated(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Move a group's rows to its supergroup's ID, once, and tell the owner."""
    ids = moved_ids(update.effective_message)
    if ids is None:
        return
    old, new = ids
    bot_data = context.application.bot_data
    database = cast(Database, bot_data[DB_KEY])
    try:
        async with database.session() as db:
            moved = await chat_moves.move(db, old, new)
    except SQLAlchemyError as exc:
        log.error("chat_migration_failed", old_chat_id=old, new_chat_id=new, error=str(exc)[:200])
        return
    if moved is None:
        # The other chat's copy of the same news.
        log.info("chat_migration_seen", old_chat_id=old, new_chat_id=new)
        return
    listed = old in follow(bot_data, [(old, new)])
    counter = bot_data.get(TRAFFIC_KEY)
    if isinstance(counter, TrafficCounter):
        counter.move(old, new)
    claude = bot_data.get(CLAUDE_KEY)
    if isinstance(claude, ClaudeClient):
        claude.forget_chat(old)
    albums_of(bot_data).forget_chat(old)
    # Counts by table only, never a row.
    log.info(
        "chat_migrated",
        old_chat_id=old,
        new_chat_id=new,
        allowlisted=listed,
        rows=moved.rows,
        dropped=moved.dropped,
    )
    if listed:
        await _tell_owner(context.bot, bot_data, old, new)


async def _tell_owner(bot: Bot, bot_data: dict[str, Any], old: int, new: int) -> None:
    """A direct message to OWNER_USER_ID saying which ID to put in the settings."""
    owner = bot_data.get(OWNER_KEY)
    if not isinstance(owner, int):
        log.warning("chat_migrated_owner_unreached", new_chat_id=new, reason="no owner set")
        return
    try:
        await bot.send_message(chat_id=owner, text=OWNER_NOTE.format(old=old, new=new))
    except (BadRequest, Forbidden) as exc:
        # Forbidden: the owner never started the bot, which cannot write first.
        # BadRequest before NetworkError, which it subclasses.
        log.warning(
            "chat_migrated_owner_unreached",
            new_chat_id=new,
            reason=type(exc).__name__,
            error=str(exc)[:200],
        )
    except TelegramError as exc:
        # Anything else Telegram raises, RetryAfter and network faults included:
        # this runs once, and raising would reach the error handler, which
        # replies to the service message.
        log.warning(
            "chat_migrated_owner_unreached",
            new_chat_id=new,
            reason=type(exc).__name__,
            error=str(exc)[:200],
        )
