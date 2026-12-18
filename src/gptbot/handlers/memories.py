"""/remember, /memory, /forgetme, and the delete buttons.

Thin like every handler. What a fact looks like to the model and how much a
chat may keep live in chat/memories.py, the rows in db/memories.py.

Storing a fact asks no model anything: it is kept exactly as typed, so there
is nothing to misread and nothing to bill.
"""

from __future__ import annotations

import datetime as dt
from typing import cast

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import KeyboardButtonStyle
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from gptbot.chat import memories as remembered
from gptbot.core.identity import CHAT_OWNER_ROLES
from gptbot.core.reply import reply
from gptbot.db import (
    archive,
    birthdays,
    chatter,
    memories,
    notes,
    personas,
    quotes,
    rsvps,
    workspaces,
)
from gptbot.db.models import Memory
from gptbot.db.session import Database
from gptbot.handlers.chat import DB_KEY, albums_of
from gptbot.handlers.commands import keep_days, owner_or_role
from gptbot.log import get_logger

log = get_logger(__name__)

MEMORY_PREFIX = "mem:"
DELETE_PREFIX = f"{MEMORY_PREFIX}del:"
# Keep and Forget, on the daily notes /learn posted until it was removed on
# 2026-10-06. Those posts are still in the chat with their buttons, and an ID
# on one may since belong to a fact somebody asked to keep, so a tap on one is
# never taken as a delete: it says so and takes the buttons away.
RETIRED_PREFIXES = (f"{MEMORY_PREFIX}keep:", f"{MEMORY_PREFIX}forget:")
RETIRED = "Daily notes are switched off, so these buttons do nothing. /memory shows what I keep."
LIST_COLUMNS = 3

SAVED = (
    "Got it. I will remember this in this chat:\n{text}\n\n/memory shows every fact I keep here."
)
NONE_KEPT = "I keep no facts in this chat yet. Add one with /remember."
GONE = "That has already been deleted."
NOT_YOURS = (
    "Only whoever asked me to remember this, the bot's owner, or the group's owner can delete it."
)
# Said on every /forgetme, because the command cannot reach the conversation:
# until 2026-09-23 it claimed to have deleted everything while the sender's
# turns, name and ID stayed in history.
CONVERSATION_STAYS = (
    "What you have said to me stays in this chat's conversation for up to {days} days, "
    "or until /reset clears it for everyone in the chat."
)
FORGOTTEN = (
    "Done. I deleted {facts} remembered and {messages} of your kept messages here. "
    + CONVERSATION_STAYS
    + " The bot's owner or the group's owner can stop me keeping new messages."
)
NOTES_FORGOTTEN = " I also deleted {notes} daily notes from days you were in the conversation."
QUOTES_FORGOTTEN = " I also deleted {quotes} of your quotes from the quote book."
RSVPS_FORGOTTEN = (
    " I also took back {answers} of your RSVP answers; your name leaves those lists the next "
    "time someone answers or they close."
)
BIRTHDAY_FORGOTTEN = " I also removed your birthday."
FILES_FORGOTTEN = " I also dropped my way back to files you sent me or had me make."
PERSONAS_UNSIGNED = " Personas you saved stay for the chat, but nothing says they were yours."
ARCHIVE_FORGOTTEN = (
    " I also deleted {old:,} of your messages from the ones this group keeps for good. What you "
    "write from now on is kept again unless an owner opts you out."
)
NOTHING_TO_FORGET = (
    "I have nothing remembered and no kept messages from you here. " + CONVERSATION_STAYS
)


def render_list(kept: list[Memory]) -> str:
    """Everything kept in this chat, which is exactly what the model sees.

    Plain text rather than HTML: escaping grows text that is full of
    ampersands and brackets, and the cap on storing is what guarantees this
    fits in one message.
    """
    lines = ["What I keep in this chat", ""]
    lines += [
        f"{number}. {fact.name or 'someone'}: {fact.text}"
        for number, fact in enumerate(kept, start=1)
    ]
    lines += [
        "",
        "Tap a number to delete it. Anyone can delete what they asked me to keep,",
        "and the bot's owner or the group's owner can delete anything.",
    ]
    return "\n".join(lines)


def list_keyboard(kept: list[Memory]) -> InlineKeyboardMarkup:
    buttons = [
        InlineKeyboardButton(
            f"Delete {number}",
            callback_data=f"{DELETE_PREFIX}{fact.id}",
            style=KeyboardButtonStyle.DANGER,
        )
        for number, fact in enumerate(kept, start=1)
    ]
    return InlineKeyboardMarkup(
        [buttons[i : i + LIST_COLUMNS] for i in range(0, len(buttons), LIST_COLUMNS)]
    )


async def remember(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Keep a fact for this chat, exactly as typed, under whoever sent it."""
    message = update.effective_message
    if message is None:
        return
    user = message.from_user
    if user is None:
        # A post made as a channel carries no person to keep it for or to let
        # delete it. Logged, since otherwise it would vanish without a trace.
        log.info("memory_refused", chat_id=message.chat_id, reason="no sender")
        return

    fact = remembered.Fact(
        user_id=user.id, name=user.first_name, text=" ".join(context.args or []).strip()
    )
    database = cast(Database, context.application.bot_data[DB_KEY])
    async with database.session() as db:
        kept = await memories.for_chat(db, message.chat_id)
        refused = remembered.refusal(kept, fact)
        stored = None
        if refused is None:
            stored = await memories.add(
                db, chat_id=message.chat_id, user_id=fact.user_id, name=fact.name, text=fact.text
            )

    if stored is None or refused is not None:
        log.info(
            "memory_refused",
            chat_id=message.chat_id,
            chars=len(fact.text),
            kept_in_chat=len(kept),
        )
        await reply(message, refused or remembered.USAGE)
        return

    log.info("memory_saved", chat_id=message.chat_id, memory_id=stored.id, chars=len(fact.text))
    await reply(message, SAVED.format(text=fact.text))


async def list_memories(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Everything kept in this chat, each with a delete button.

    The whole chat's, not only the sender's: every fact rides on every turn
    here, so everyone in the chat should be able to see what that is.
    """
    message = update.effective_message
    if message is None:
        return
    database = cast(Database, context.application.bot_data[DB_KEY])
    async with database.session() as db:
        kept = await memories.for_chat(db, message.chat_id)
    if not kept:
        await reply(message, NONE_KEPT)
        return
    await reply(message, render_list(kept), reply_markup=list_keyboard(kept))


async def forget_me(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Delete everything the bot keeps about the sender in this chat.

    Their /remember facts, their quotes in the quote book and, in a monitored
    group, their kept messages. Not
    their part of the conversation, which /reset clears for the whole chat, and
    not an opt-out: an owner's /optout is what stops new messages being kept.
    """
    message = update.effective_message
    if message is None or message.from_user is None:
        return
    user_id = message.from_user.id
    database = cast(Database, context.application.bot_data[DB_KEY])
    async with database.session() as db:
        facts = await memories.delete_for_user(db, message.chat_id, user_id)
        messages = await chatter.forget_person(db, message.chat_id, user_id)
        # Every daily note of a day they spoke (Phase 23, the owner's choice).
        noted = await notes.forget_speaker(db, message.chat_id, user_id)
        # Quotes are kept until deleted, and this is one of the ways (Phase 30).
        quoted = await quotes.forget_person(db, message.chat_id, user_id)
        # And their answers to RSVPs, which show their name (Phase 37).
        answered = await rsvps.forget_person(db, message.chat_id, user_id)
        # And their birthday, kept until deleted (Phase 38).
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
        "memories_forgotten",
        chat_id=message.chat_id,
        removed=facts,
        chatter_removed=messages,
        notes_removed=noted,
        quotes_removed=quoted,
        rsvp_answers_removed=answered,
        birthday_removed=born,
        workspace_files_removed=boxes,
        personas_unsigned=unsigned,
        archive_removed=old,
    )
    days = keep_days(context.application.bot_data)
    if not any((facts, messages, noted, quoted, answered, born, boxes, unsigned, old)):
        await reply(message, NOTHING_TO_FORGET.format(days=days))
        return
    said = FORGOTTEN.format(facts=facts, messages=messages, days=days)
    if noted:
        said += NOTES_FORGOTTEN.format(notes=noted)
    if quoted:
        said += QUOTES_FORGOTTEN.format(quotes=quoted)
    if answered:
        said += RSVPS_FORGOTTEN.format(answers=answered)
    if born:
        said += BIRTHDAY_FORGOTTEN
    if boxes:
        said += FILES_FORGOTTEN
    if unsigned:
        said += PERSONAS_UNSIGNED
    if old:
        said += ARCHIVE_FORGOTTEN.format(old=old)
    await reply(message, said)


async def on_memory_action(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A Delete tap on the /memory list.

    Whoever asked for the fact to be kept can delete it, and so can the bot's
    owner or the group's owner, the same people who can cancel a reminder.
    """
    query = update.callback_query
    chat = update.effective_chat
    if query is None or query.data is None or chat is None:
        return

    if query.data.startswith(RETIRED_PREFIXES):
        log.info("memory_action_retired", chat_id=chat.id, data=query.data)
        await query.answer(RETIRED, show_alert=True)
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except BadRequest as exc:
            log.info("memory_buttons_unremovable", chat_id=chat.id, error=str(exc)[:200])
        return

    raw = query.data.removeprefix(DELETE_PREFIX)
    if not query.data.startswith(DELETE_PREFIX) or not raw.isdigit():
        # Answered so no spinner is left turning, and logged so an ignored tap
        # does not read like one that never arrived.
        log.info("memory_action_rejected", chat_id=chat.id, data=query.data)
        await query.answer()
        return

    database = cast(Database, context.application.bot_data[DB_KEY])
    memory_id = int(raw)
    async with database.session() as db:
        target = await memories.get(db, memory_id)

    if target is None or target.chat_id != chat.id:
        await query.answer(GONE, show_alert=True)
    else:
        user = update.effective_user
        is_author = user is not None and user.id == target.user_id
        if not is_author and not await owner_or_role(update, context, CHAT_OWNER_ROLES):
            log.info("memory_delete_refused", chat_id=chat.id, memory_id=memory_id)
            await query.answer(NOT_YOURS, show_alert=True)
            return
        async with database.session() as db:
            await memories.delete(db, memory_id)
        log.info("memory_deleted", chat_id=chat.id, memory_id=memory_id, by_author=is_author)
        await query.answer("Deleted.")

    async with database.session() as db:
        kept = await memories.for_chat(db, chat.id)
    try:
        if kept:
            await query.edit_message_text(render_list(kept), reply_markup=list_keyboard(kept))
        else:
            await query.edit_message_text(NONE_KEPT, reply_markup=None)
    except BadRequest as exc:
        # A redraw identical to what is on screen, which Telegram rejects.
        if "not modified" not in str(exc).lower():
            raise
