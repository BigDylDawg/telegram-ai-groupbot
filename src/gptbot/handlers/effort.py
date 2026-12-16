"""/effort: how hard Claude thinks before it answers in a chat (Phase 42).

One choice per chat, for every Claude model that answers there, pinned or
configured. The models on OpenRouter keep the deployment's reasoning effort.
"""

from __future__ import annotations

from typing import cast

from sqlalchemy.ext.asyncio import AsyncSession
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from gptbot.core.formatting import escape
from gptbot.core.reply import reply
from gptbot.db import preferences
from gptbot.db.session import Database
from gptbot.handlers.chat import CHAIN_KEY, CLAUDE_KEY, DB_KEY
from gptbot.handlers.commands import owner_or_admin
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import ClaudeClient
from gptbot.llm.claude_models import CHAT_EFFORTS
from gptbot.log import get_logger

log = get_logger(__name__)

EFFORT_PREFIX = "effort:"
AUTO = "auto"
AUTO_WORDS = frozenset({AUTO, "default", "off", "reset"})

UNAVAILABLE = "No Claude model is set up for this bot, so there is no effort to change."
USAGE = "Send /effort low, /effort medium, /effort high, or /effort auto for the usual setting."
NOT_ALLOWED = "Only the bot's owner or a group admin can change this, since it changes the cost."


def render(chosen: str | None, usual: str) -> str:
    """The /effort message: what is in force here and what changing it does."""
    source = "chosen for this chat" if chosen is not None else "the usual setting"
    return "\n".join(
        [
            f"<b>Claude effort: {escape(chosen or usual)}</b> ({source})",
            "",
            "How hard Claude thinks before it answers here. Higher suits hard questions, "
            "and takes longer and costs more. Lower is quicker and cheaper.",
            "",
            "It applies to every Claude model that answers in this chat, and to no other "
            "model. The oldest Claude models have no such setting and ignore it.",
            "",
            "Only the bot's owner or a group admin can change it. /model picks the model.",
        ]
    )


def keyboard(chosen: str | None, usual: str) -> InlineKeyboardMarkup:
    """One button per level and one for the usual setting, the one in force ticked."""

    def button(label: str, value: str, *, ticked: bool) -> InlineKeyboardButton:
        return InlineKeyboardButton(
            f"✓ {label}" if ticked else label, callback_data=f"{EFFORT_PREFIX}{value}"
        )

    levels = [button(level.capitalize(), level, ticked=level == chosen) for level in CHAT_EFFORTS]
    return InlineKeyboardMarkup([levels, [button(f"Auto ({usual})", AUTO, ticked=chosen is None)]])


async def _apply(db: AsyncSession, chat_id: int, level: str | None, *, via: str) -> None:
    await preferences.set_claude_effort(db, chat_id, level)
    log.info("claude_effort_set", chat_id=chat_id, effort=level or AUTO, via=via)


async def effort(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show this chat's Claude effort with buttons, or set it: `/effort high`."""
    message = update.effective_message
    if message is None:
        return
    bot_data = context.application.bot_data
    if not isinstance(bot_data.get(CLAUDE_KEY), ClaudeClient):
        await reply(message, UNAVAILABLE)
        return
    database = cast(Database, bot_data[DB_KEY])
    usual = cast(ModelChain, bot_data[CHAIN_KEY]).claude_effort

    argument = " ".join(context.args or []).strip().lower()
    if argument:
        if argument not in AUTO_WORDS and argument not in CHAT_EFFORTS:
            await reply(message, USAGE)
            return
        if not await owner_or_admin(update, context):
            log.info("claude_effort_refused", chat_id=message.chat_id, via="command")
            await reply(message, NOT_ALLOWED)
            return
        async with database.session() as db:
            level = None if argument in AUTO_WORDS else argument
            await _apply(db, message.chat_id, level, via="command")

    async with database.session() as db:
        chosen = await preferences.effective_claude_effort(db, message.chat_id, CHAT_EFFORTS)
    await reply(
        message,
        render(chosen, usual),
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard(chosen, usual),
    )


async def on_effort_selected(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on the /effort buttons. One edit per tap, like the /model keyboard."""
    query = update.callback_query
    chat = update.effective_chat
    if query is None or query.data is None or chat is None:
        return
    bot_data = context.application.bot_data
    if not isinstance(bot_data.get(CLAUDE_KEY), ClaudeClient):
        await query.answer(UNAVAILABLE, show_alert=True)
        return

    wanted = query.data.removeprefix(EFFORT_PREFIX)
    if wanted != AUTO and wanted not in CHAT_EFFORTS:
        log.info("claude_effort_rejected", chat_id=chat.id, data=query.data)
        await query.answer()
        return
    if not await owner_or_admin(update, context):
        log.info("claude_effort_refused", chat_id=chat.id, via="button")
        await query.answer(NOT_ALLOWED, show_alert=True)
        return

    database = cast(Database, bot_data[DB_KEY])
    usual = cast(ModelChain, bot_data[CHAIN_KEY]).claude_effort
    chosen = None if wanted == AUTO else wanted
    async with database.session() as db:
        await _apply(db, chat.id, chosen, via="button")
    await query.answer(f"Claude effort here: {chosen or usual}.")
    try:
        await query.edit_message_text(
            render(chosen, usual),
            parse_mode=ParseMode.HTML,
            reply_markup=keyboard(chosen, usual),
        )
    except BadRequest as exc:
        # The level already in force redraws the same message.
        if "not modified" not in str(exc).lower():
            raise
