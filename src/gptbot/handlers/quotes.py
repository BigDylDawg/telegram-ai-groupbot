"""/quote and the Delete button under a quote (Phase 30).

Thin like every handler. What can be saved, what a search finds and how a
quote reads live in chat/quotes.py, the rows in db/quotes.py. No model is
asked anything.

`/quote` as a reply saves that message (or the part highlighted), `/quote`
alone posts one at random, and `/quote <words>` or `/quote @name` searches.
"""

from __future__ import annotations

import datetime as dt
from typing import cast

from telegram import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    Update,
    User,
)
from telegram.constants import ChatType, KeyboardButtonStyle
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from gptbot.chat import quotes as book
from gptbot.core.identity import CHAT_OWNER_ROLES
from gptbot.core.reply import reply, reply_html
from gptbot.db import chatter, quotes
from gptbot.db.models import Quote
from gptbot.db.session import Database
from gptbot.handlers.chat import DB_KEY, allowlisted_group
from gptbot.handlers.commands import owner_or_role
from gptbot.log import get_logger

log = get_logger(__name__)

QUOTE_PREFIX = "quote:"
DELETE_PREFIX = f"{QUOTE_PREFIX}del:"
DELETE_LABEL = "Delete"

# Patched by tests, so a random pick is not random there.
CHOOSER_KEY = "quote_chooser"


def delete_keyboard(quote_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    DELETE_LABEL,
                    callback_data=f"{DELETE_PREFIX}{quote_id}",
                    style=KeyboardButtonStyle.DANGER,
                )
            ]
        ]
    )


async def quote(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Save the message this replies to, or post one from the book."""
    message = update.effective_message
    if message is None:
        return
    quoted = book.target(message)
    if quoted is not None:
        await _save(message, quoted, context)
    else:
        await _post(message, " ".join(context.args or []).strip(), context)


async def _save(message: Message, quoted: Message, context: ContextTypes.DEFAULT_TYPE) -> None:
    bot_data = context.application.bot_data
    if message.chat.type != ChatType.PRIVATE and not allowlisted_group(message, bot_data):
        # The guard lets an allowlisted member through in a group nobody
        # allowlisted, whose other members agreed to nothing.
        await _refuse(message, book.Refused("group not allowlisted", book.NOT_ALLOWLISTED))
        return
    found = book.extract(message, quoted)
    if isinstance(found, book.Refused):
        await _refuse(message, found)
        return

    saver = message.from_user
    saved_by = saver.id if saver is not None and not saver.is_bot else None
    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        refused: book.Refused | None = None
        if await chatter.opted_out(db, message.chat_id, found.speaker_id):
            refused = book.Refused("opted out", book.OPTED_OUT)
        else:
            refused = book.refusal(await quotes.for_chat(db, message.chat_id), found)
        stored = None
        if refused is None:
            stored = await quotes.add(
                db,
                chat_id=message.chat_id,
                speaker_id=found.speaker_id,
                name=found.name,
                username=found.username,
                text=found.text,
                saved_by=saved_by,
                telegram_message_id=found.telegram_message_id,
                said_at=found.said_at,
            )
    if stored is None or refused is not None:
        await _refuse(message, refused or book.Refused("not stored", book.NO_TEXT))
        return

    log.info(
        "quote_saved",
        chat_id=message.chat_id,
        quote_id=stored.id,
        chars=len(found.text),
        partial=found.partial,
        own=saved_by == found.speaker_id,
    )
    html, plain = book.render(found, lead=book.SAVED)
    await reply_html(message, html, plain, reply_markup=delete_keyboard(stored.id))


async def _refuse(message: Message, refused: book.Refused) -> None:
    # The reason, never the text: a refused line is not kept anywhere, the log included.
    log.info("quote_refused", chat_id=message.chat_id, reason=refused.reason)
    await reply(message, refused.say)


async def _post(message: Message, asked: str, context: ContextTypes.DEFAULT_TYPE) -> None:
    bot_data = context.application.bot_data
    database = cast(Database, bot_data[DB_KEY])
    query = book.parse_query(asked)
    if asked and query.empty:
        # Nothing but punctuation: a search for nothing is not a random quote.
        log.info("quote_not_found", chat_id=message.chat_id, searched=True)
        await reply(message, book.NOT_FOUND)
        return

    choose = cast("book.Chooser | None", bot_data.get(CHOOSER_KEY))
    async with database.session() as db:
        kept = await quotes.for_chat(db, message.chat_id)
        found = book.search(kept, query) if asked else kept
        chosen = None
        if found:
            chosen = book.pick(found, choose)
            await quotes.mark_shown(db, chosen.id, dt.datetime.now(tz=dt.UTC))

    if chosen is None:
        log.info("quote_not_found", chat_id=message.chat_id, searched=bool(asked), book=len(kept))
        await reply(message, book.NOT_FOUND if kept and asked else book.EMPTY)
        return
    log.info(
        "quote_posted",
        chat_id=message.chat_id,
        quote_id=chosen.id,
        searched=bool(asked),
        matches=len(found),
    )
    html, plain = book.render(chosen, matches=len(found) if asked else 1)
    await reply_html(message, html, plain, reply_markup=delete_keyboard(chosen.id))


async def on_quote_action(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A Delete tap under a quote.

    Whoever saved it, whoever said it, the bot's owner or the group's owner.
    Not a group admin: the same people who can delete a remembered fact, plus
    the person whose words they are.
    """
    query = update.callback_query
    chat = update.effective_chat
    if query is None or query.data is None or chat is None:
        return
    raw = query.data.removeprefix(DELETE_PREFIX)
    if not query.data.startswith(DELETE_PREFIX) or not raw.isdigit():
        # Answered so no spinner is left turning, and logged so an ignored tap
        # does not read like one that never arrived.
        log.info("quote_action_rejected", chat_id=chat.id, data=query.data)
        await query.answer()
        return

    database = cast(Database, context.application.bot_data[DB_KEY])
    quote_id = int(raw)
    async with database.session() as db:
        found = await quotes.get(db, quote_id)
    if found is None or found.chat_id != chat.id:
        await query.answer(book.GONE, show_alert=True)
        if found is None:
            # Gone by another tap, /forgetme or /optout: take the words down here too.
            await _show_deleted(query, chat.id)
        return

    by = _whose(found, update.effective_user)
    if by is None and await owner_or_role(update, context, CHAT_OWNER_ROLES):
        by = "owner"
    if by is None:
        log.info("quote_delete_refused", chat_id=chat.id, quote_id=quote_id)
        await query.answer(book.NOT_YOURS, show_alert=True)
        return

    async with database.session() as db:
        await quotes.delete(db, quote_id)
    log.info("quote_deleted", chat_id=chat.id, quote_id=quote_id, by=by)
    await query.answer("Deleted.")
    await _show_deleted(query, chat.id)


def _whose(found: Quote, user: User | None) -> str | None:
    """Whether the tapper said the quote or saved it, for the log; None if neither."""
    if user is None:
        return None
    if user.id == found.speaker_id:
        return "speaker"
    return "saver" if user.id == found.saved_by else None


async def _show_deleted(query: CallbackQuery, chat_id: int) -> None:
    """Replace the quote on screen with a line saying it is gone, buttons and all."""
    try:
        await query.edit_message_text(book.DELETED, reply_markup=None)
    except BadRequest as exc:
        # Already showing that, or a message too old to edit: the row is gone either way.
        log.info("quote_message_unedited", chat_id=chat_id, error=str(exc)[:200])
