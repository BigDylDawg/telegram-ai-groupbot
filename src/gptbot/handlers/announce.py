"""/announce: the owner posts the newest changelog release to the groups (Phase 41).

PROJECT_PLAN.md 5.26. The bot's owner only, in a direct chat, like /report.
It shows the release first, with Post and Cancel buttons, so nothing goes to
a group by a slip of the keyboard. A tap posts it to every group on
ALLOWED_CHAT_IDS that has not had that version yet, recorded per group once
sent, so it is never posted twice. No model. A post nobody in the group asked
for, which the owner sends deliberately (the owner's choice on 2026-11-30).
"""

from __future__ import annotations

from typing import Any, cast

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatType, ParseMode
from telegram.error import BadRequest, Forbidden, TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import changelog as changes
from gptbot.chat.changelog import Release
from gptbot.core.formatting import escape
from gptbot.core.markdown import to_html
from gptbot.core.reply import _flood_safe, html_rejected, reply
from gptbot.db import announcements
from gptbot.db.session import Database
from gptbot.handlers.chat import ALLOWED_CHATS_KEY, DB_KEY
from gptbot.handlers.commands import is_bot_owner
from gptbot.log import get_logger

log = get_logger(__name__)

ANNOUNCE_PREFIX = "ann:"
POST = f"{ANNOUNCE_PREFIX}post:"
CANCEL = f"{ANNOUNCE_PREFIX}cancel"

NOT_OWNER = "Only the bot's owner can announce a release."
DIRECT_ONLY = "Send /announce to the bot in a direct chat."
NO_RELEASE = "The changelog has no numbered release to announce."
NO_GROUPS = "No groups are on ALLOWED_CHAT_IDS, so there is nowhere to post."
ALL_DONE = "{version} has already been posted to every group."
PREVIEW = "This goes to {count} group{s}:\n\n{post}"
CANCELLED = "Not posted."
STALE = "A newer release is in the changelog now. Send /announce again."
DONE = "Posted {version} to {sent} group{s}."
FAILED = " {failed} refused it (the bot may have been removed); see the log."


def newest() -> Release | None:
    """The newest numbered release, the one /announce posts."""
    return next((release for release in changes.RELEASES if release.version is not None), None)


def post_html(release: Release) -> str:
    """The post as the groups see it: a heading, then the release's own lines."""
    return f"📣 <b>What's new in GPTBot {escape(release.title)}</b>\n\n{to_html(release.body)}"


def post_plain(release: Release) -> str:
    return f"📣 What's new in GPTBot {release.title}\n\n{release.body}"


def _groups(bot_data: dict[str, Any]) -> list[int]:
    allowed = bot_data.get(ALLOWED_CHATS_KEY)
    return sorted(allowed) if isinstance(allowed, frozenset) else []


async def _pending(bot_data: dict[str, Any], version: str) -> list[int]:
    """The allowlisted groups that have not had this version yet."""
    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        done = await announcements.announced(db, version)
    return [chat for chat in _groups(bot_data) if chat not in done]


async def announce(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show the newest release, and to how many groups it would go, with Post and Cancel."""
    message = update.effective_message
    if message is None:
        return
    if not is_bot_owner(update, context):
        log.info("announce_refused", chat_id=message.chat_id, reason="not owner")
        await reply(message, NOT_OWNER)
        return
    if message.chat.type != ChatType.PRIVATE:
        log.info("announce_refused", chat_id=message.chat_id, reason="not a direct chat")
        await reply(message, DIRECT_ONLY)
        return
    release = newest()
    if release is None or release.version is None:
        await reply(message, NO_RELEASE)
        return
    bot_data = context.application.bot_data
    if not _groups(bot_data):
        await reply(message, NO_GROUPS)
        return
    pending = await _pending(bot_data, release.version)
    if not pending:
        await reply(message, ALL_DONE.format(version=release.version))
        return
    keyboard = InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    f"Post to {len(pending)}",
                    callback_data=f"{POST}{release.version}",
                    style="success",
                ),
                InlineKeyboardButton("Cancel", callback_data=CANCEL),
            ]
        ]
    )
    text = PREVIEW.format(
        count=len(pending), s="" if len(pending) == 1 else "s", post=post_html(release)
    )
    await reply(message, text, parse_mode=ParseMode.HTML, reply_markup=keyboard)
    log.info("announce_previewed", version=release.version, groups=len(pending))


async def on_announce_tap(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Post or Cancel. The owner's tap only; a version no longer newest is refused."""
    query = update.callback_query
    if query is None or query.data is None:
        return
    if not is_bot_owner(update, context):
        await query.answer(NOT_OWNER, show_alert=True)
        return
    if query.data == CANCEL:
        await query.answer()
        await query.edit_message_text(CANCELLED)
        return
    version = query.data.removeprefix(POST)
    release = newest()
    if release is None or release.version != version:
        await query.answer(STALE, show_alert=True)
        return
    await query.answer("Posting.")
    bot_data = context.application.bot_data
    database = cast(Database, bot_data[DB_KEY])
    sent = failed = 0
    for chat_id in await _pending(bot_data, version):
        if await _post(context.bot, chat_id, release):
            sent += 1
            async with database.session() as db:
                await announcements.record(db, chat_id, version)
        else:
            failed += 1
    log.info("announce_posted", version=version, sent=sent, failed=failed)
    said = DONE.format(version=version, sent=sent, s="" if sent == 1 else "s")
    await query.edit_message_text(said + (FAILED.format(failed=failed) if failed else ""))


async def _post(bot: Any, chat_id: int, release: Release) -> bool:
    """Send the release to one group, waiting out slow mode. True once it is there."""
    try:
        try:
            await _flood_safe(
                lambda: bot.send_message(
                    chat_id=chat_id, text=post_html(release), parse_mode=ParseMode.HTML
                ),
                chat_id,
            )
        except BadRequest as exc:
            if not html_rejected(exc):
                raise
            log.warning("html_rejected", chat_id=chat_id, error=str(exc)[:200])
            await _flood_safe(
                lambda: bot.send_message(chat_id=chat_id, text=post_plain(release)), chat_id
            )
    except (BadRequest, Forbidden) as exc:
        log.warning(
            "announce_failed", chat_id=chat_id, reason=type(exc).__name__, error=str(exc)[:200]
        )
        return False
    except TelegramError as exc:
        # Network or a long flood wait: not recorded, so the next /announce tries again.
        log.warning(
            "announce_failed", chat_id=chat_id, reason=type(exc).__name__, error=str(exc)[:200]
        )
        return False
    return True
