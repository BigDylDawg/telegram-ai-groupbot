"""/monitor, /optout, /optin, the purge job, and the notice to people who join.

Thin like every handler. The window lives in chat/chatter.py and the rows in
db/chatter.py.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, cast

from sqlalchemy.exc import SQLAlchemyError
from telegram import Message, Update
from telegram.constants import ChatType, ParseMode
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import chatter as window
from gptbot.core.identity import CHAT_OWNER_ROLES
from gptbot.core.reply import reply
from gptbot.db import (
    archive,
    birthdays,
    chatter,
    notes,
    personas,
    preferences,
    quotes,
    rsvps,
    workspaces,
)
from gptbot.db.session import Database
from gptbot.handlers.archive import archived
from gptbot.handlers.chat import CHATTER_PURGE_KEY, DB_KEY, albums_of, allowlisted_group
from gptbot.handlers.commands import owner_or_role
from gptbot.log import get_logger

log = get_logger(__name__)

# How often kept messages past the window or the cap are deleted, so the 24
# hours the announcement promises is 24 hours and a minute at most.
PURGE_INTERVAL_SECONDS = 60

_HOURS = int(window.KEEP_FOR.total_seconds() // 3600)

MONITORING_ON = f"""<b>Monitoring is on</b>

I now keep this chat's messages, not only the ones to me, so I can follow the \
conversation when someone asks me something. I still reply only when I am \
mentioned or replied to.

Kept: text and captions, with each sender's name and ID. No photos or files.
For how long: {_HOURS} hours, and at most the latest {window.KEEP_ROWS} messages.
Deleted messages: Telegram does not tell bots about deletions, so a deleted \
message stays until it ages out.

/forgetme  delete your kept messages and what I remember about you here
/optout  as a reply to someone: I stop keeping their messages (the bot's owner or \
the group's owner)
/monitor off  stop for everyone and delete what was kept (the bot's owner or the \
group's owner)"""
# Added to it in a chat that keeps its messages for good (Phase 51).
KEPT_FOR_GOOD = (
    "\n\nThis group also keeps every message for good, so I can look things up from long ago "
    "when asked. /forgetme deletes yours from that too."
)
MONITORING_OFF = (
    "<b>Monitoring is off</b>\n\n"
    "I see only messages addressed to me, and keep nothing else. The bot's owner or "
    "the group's owner can turn it on with /monitor on."
)
ALREADY_ON = "Monitoring is already on here. /monitor shows what that means."
TURNED_OFF = "Monitoring is off. I deleted the {removed} messages I had kept, and keep nothing new."
CHIME_OFF_TOO = " Chiming in is off too."
ARCHIVE_STAYS = (
    " The older messages this group keeps for good stay, and nothing new is added to them."
)
USAGE = "Send /monitor on or /monitor off, or just /monitor to see what it does."
DIRECT_CHAT = "Monitoring is for groups. In a direct chat every message is already for me."
NOT_ALLOWLISTED = "I can only monitor a group that is allowlisted as a whole."
NOT_ALLOWED = "Only the bot's owner or the group's owner can turn monitoring on or off."
UNAVAILABLE = "Monitoring is unavailable right now, so I keep nothing. The error has been logged."

# Opting someone out is an owner's call, made by replying to one of their
# messages; changed 2026-09-23 at the owner's request, when members could
# still opt themselves out.
OPTED_OUT = (
    "Done. I will not keep {name}'s messages in this chat, and I deleted the {removed} I "
    "had, and any unkept notes about them. What they send to me is still part of the "
    "conversation. /optin as a reply to them undoes this."
)
ALREADY_OUT = "{name} is already opted out here. /optin as a reply to them undoes it."
# Said after either, when the quote book held any of theirs (Phase 30).
QUOTES_GONE = " I also deleted {quotes} of their quotes from the quote book."
ARCHIVE_GONE = " I also deleted {kept:,} of their messages from the ones this group keeps for good."
OPTED_IN = "Done. When monitoring is on here, I keep {name}'s messages again."
NOT_OUT = "{name} was not opted out here."
NO_TARGET = "Reply to someone's message with /optout or /optin to choose whether I keep theirs."
NOT_A_PERSON = "That message is not from a person, so there is nothing to opt out."
OPT_NOT_ALLOWED = "Only the bot's owner or the group's owner can opt someone out or back in."
JOIN_NOTICE = (
    f"Welcome. This chat has /monitor on, so I keep the last {_HOURS} hours of its messages "
    "as context. Ask the bot's owner or the group's owner if you would rather I kept none "
    "of yours."
)
JOIN_NOTICE_KEPT = (
    "Welcome. This group keeps its messages for good, so I can look things up when someone "
    "asks. /forgetme deletes yours. Ask the bot's owner or the group's owner if you would "
    "rather I kept none."
)
NOTHING_IN_DIRECT = (
    "Nothing to opt out of here. I only keep messages in groups that turned on /monitor."
)


async def purge_chatter(context: object) -> None:
    """The job: delete kept messages the chat was promised would not be kept."""
    application = getattr(context, "application", None)
    database = application.bot_data.get(DB_KEY) if application else None
    if not isinstance(database, Database):
        return
    try:
        async with database.session() as db:
            purged = await chatter.purge(
                db, before=dt.datetime.now(tz=dt.UTC) - window.KEEP_FOR, keep_rows=window.KEEP_ROWS
            )
    except SQLAlchemyError as exc:
        # Retried on the next pass a minute later; logged loudly, because a
        # purge that keeps failing is a broken promise to the chat.
        log.warning("chatter_purge_failed", error=str(exc)[:200])
        return
    if purged.total:
        log.info(
            "chatter_purged",
            aged=purged.aged,
            over_cap=purged.over_cap,
            unwatched=purged.unwatched,
            opted_out=purged.opted_out,
        )


def _on_text(message: Message, bot_data: dict[str, Any]) -> str:
    return MONITORING_ON + (KEPT_FOR_GOOD if archived(bot_data, message.chat_id) else "")


async def monitor_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show whether this group is monitored, or switch it: /monitor on, /monitor off.

    Anyone may ask; only the bot's owner or the group's owner may switch, and
    only in a group allowlisted as a whole. Off deletes what was kept at once.
    """
    message = update.effective_message
    if message is None:
        return
    if message.chat.type == ChatType.PRIVATE:
        await reply(message, DIRECT_CHAT)
        return

    bot_data = context.application.bot_data
    database = cast(Database, bot_data[DB_KEY])
    argument = " ".join(context.args or []).strip().lower()
    if not argument:
        async with database.session() as db:
            on = await preferences.watching(db, message.chat_id)
        await reply(
            message,
            _on_text(message, bot_data) if on else MONITORING_OFF,
            parse_mode=ParseMode.HTML,
        )
        return
    if argument not in ("on", "off"):
        await reply(message, USAGE)
        return

    if not allowlisted_group(message, bot_data):
        log.info("monitor_refused", chat_id=message.chat_id, reason="chat not allowlisted")
        await reply(message, NOT_ALLOWLISTED)
        return
    if not await owner_or_role(update, context, CHAT_OWNER_ROLES):
        log.info("monitor_refused", chat_id=message.chat_id, reason="not an owner")
        await reply(message, NOT_ALLOWED)
        return
    enabled = argument == "on"
    if enabled and not bot_data.get(CHATTER_PURGE_KEY):
        # Announcing it would be a promise nothing keeps: capture refuses to
        # run without the purge.
        log.error("monitor_refused", chat_id=message.chat_id, reason="purge job not running")
        await reply(message, UNAVAILABLE)
        return

    async with database.session() as db:
        was_on = await preferences.watching(db, message.chat_id)
        was_chiming = await preferences.chiming(db, message.chat_id)
        await preferences.set_watch(db, message.chat_id, enabled)
        removed = 0 if enabled else await chatter.clear_chat(db, message.chat_id)
        if not enabled:
            # Chiming reads what monitoring keeps, and turning monitoring
            # back on later must not quietly bring it back.
            await preferences.set_chime(db, message.chat_id, False)
    log.info("monitor_set", chat_id=message.chat_id, enabled=enabled, removed=removed)

    if enabled:
        if was_on:
            await reply(message, ALREADY_ON)
        else:
            await reply(message, _on_text(message, bot_data), parse_mode=ParseMode.HTML)
        return
    await reply(
        message,
        TURNED_OFF.format(removed=removed)
        + (CHIME_OFF_TOO if was_chiming else "")
        + (ARCHIVE_STAYS if archived(bot_data, message.chat_id) else ""),
    )


async def opt_out(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Stop keeping someone's messages in this chat, and delete what was kept.

    The bot's owner or the group's owner only, as a reply to one of that
    person's messages. Allowed whether or not the chat is monitored.
    """
    target = await _opt_target(update, context)
    message = update.effective_message
    if target is None or message is None:
        return
    user_id, name = target
    database = cast(Database, context.application.bot_data[DB_KEY])
    async with database.session() as db:
        new = await chatter.opt_out(db, message.chat_id, user_id)
        removed = await chatter.forget_person(db, message.chat_id, user_id)
        # Every daily note of a day they spoke (Phase 23, the owner's choice).
        noted = await notes.forget_speaker(db, message.chat_id, user_id)
        # And their quotes, which are otherwise kept until deleted (Phase 30).
        quoted = await quotes.forget_person(db, message.chat_id, user_id)
        # And their RSVP answers, which show their name (Phase 37).
        answered = await rsvps.forget_person(db, message.chat_id, user_id)
        # And their birthday (Phase 38): an opted-out member is not kept at all.
        born = await birthdays.remove(db, message.chat_id, user_id)
        # And the sandboxes holding files of theirs (Phase 43).
        boxes = await workspaces.forget_person(db, message.chat_id, user_id)
        # And whose the characters they saved are, not the characters (Phase 52).
        unsigned = await personas.forget_person(db, message.chat_id, user_id)
        # And what the group keeps for good (Phase 51), now and from any export.
        old = await archive.forget_person(
            db, message.chat_id, user_id, now=dt.datetime.now(tz=dt.UTC)
        )
    albums_of(context.application.bot_data).forget_person(message.chat_id, user_id)
    log.info(
        "chatter_opted_out",
        chat_id=message.chat_id,
        new=new,
        removed=removed,
        notes=noted,
        quotes=quoted,
        rsvp_answers=answered,
        birthday=born,
        workspace_files=boxes,
        personas_unsigned=unsigned,
        archive=old,
    )
    said = OPTED_OUT.format(name=name, removed=removed) if new else ALREADY_OUT.format(name=name)
    said += QUOTES_GONE.format(quotes=quoted) if quoted else ""
    await reply(message, said + (ARCHIVE_GONE.format(kept=old) if old else ""))


async def opt_in(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Withdraw an /optout in this chat, as a reply to that person, by an owner."""
    target = await _opt_target(update, context)
    message = update.effective_message
    if target is None or message is None:
        return
    user_id, name = target
    database = cast(Database, context.application.bot_data[DB_KEY])
    async with database.session() as db:
        was_out = await chatter.opt_in(db, message.chat_id, user_id)
    log.info("chatter_opted_in", chat_id=message.chat_id, was_out=was_out)
    await reply(message, (OPTED_IN if was_out else NOT_OUT).format(name=name))


async def _opt_target(update: Update, context: ContextTypes.DEFAULT_TYPE) -> tuple[int, str] | None:
    """The person an /optout or /optin is about, or None having said why not."""
    message = update.effective_message
    if message is None:
        return None
    if message.chat.type == ChatType.PRIVATE:
        await reply(message, NOTHING_IN_DIRECT)
        return None
    if not await owner_or_role(update, context, CHAT_OWNER_ROLES):
        log.info("opt_refused", chat_id=message.chat_id, reason="not an owner")
        await reply(message, OPT_NOT_ALLOWED)
        return None
    replied = message.reply_to_message
    if replied is None:
        await reply(message, NO_TARGET)
        return None
    person = replied.from_user
    if person is None or person.is_bot:
        await reply(message, NOT_A_PERSON)
        return None
    return person.id, person.first_name


async def on_new_members(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Tell people who join a monitored group, once, in one line.

    The announcement went out before they arrived, so without this someone
    could be kept for weeks without ever being told. Never raises: the error
    handler would post its apology into the group under the join.
    """
    message = update.effective_message
    if message is None:
        return
    people = [member for member in message.new_chat_members or () if not member.is_bot]
    bot_data = context.application.bot_data
    database = bot_data.get(DB_KEY)
    if (
        not people
        or not bot_data.get(CHATTER_PURGE_KEY)
        or not allowlisted_group(message, bot_data)
        or not isinstance(database, Database)
    ):
        log.debug("new_members_ignored", chat_id=message.chat_id, people=len(people))
        return
    try:
        async with database.session() as db:
            on = await preferences.watching(db, message.chat_id)
    except SQLAlchemyError as exc:
        log.warning("monitor_notice_failed", chat_id=message.chat_id, error=str(exc)[:200])
        return
    if not on:
        log.debug("new_members_ignored", chat_id=message.chat_id, people=len(people))
        return
    try:
        kept = archived(bot_data, message.chat_id)
        await reply(message, JOIN_NOTICE_KEPT if kept else JOIN_NOTICE)
    except TelegramError as exc:
        log.warning("monitor_notice_failed", chat_id=message.chat_id, error=str(exc)[:200])
        return
    log.info("monitor_notice_sent", chat_id=message.chat_id, joined=len(people))
