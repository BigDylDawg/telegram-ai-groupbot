"""The last line of defence: nothing unhandled reaches a chat."""

from __future__ import annotations

from telegram import Update
from telegram.error import BadRequest, NetworkError
from telegram.ext import ContextTypes

from gptbot.core.reply import reply
from gptbot.log import get_logger

log = get_logger(__name__)

APOLOGY = "Something went wrong handling that. The error has been logged."


def is_network_blip(update: object, error: object) -> bool:
    """Whether this is Telegram's connection failing outside any message.

    No update attached means nothing was being handled: in practice it is the
    long poll, whose `getUpdates` came back Bad Gateway or dropped the
    connection. python-telegram-bot retries that loop on its own, and Telegram
    holds updates until one is fetched, so nothing is lost and nobody is owed a
    reply. BadRequest subclasses NetworkError but means a malformed request,
    which is a bug rather than a blip, so it is excluded.
    """
    return update is None and isinstance(error, NetworkError) and not isinstance(error, BadRequest)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log the failure in full, tell the user almost nothing.

    A traceback carries file paths, model IDs, and sometimes a provider URL.
    None of that belongs in a chat, so the user gets a fixed sentence and the
    detail goes to the log.
    """
    if is_network_blip(update, context.error):
        # Measured 2026-09-03 to 09-15: 34 of these, clustered at 01:11 UTC
        # nightly, and they were the only error-level lines in the log. Logged
        # as unhandled_exception they made the one event meant to demand
        # attention into noise. No traceback: the type and message are the
        # whole story, and a traceback would land in logreview's recent errors.
        log.warning(
            "telegram_network_error",
            error_type=type(context.error).__name__,
            error=str(context.error)[:200],
        )
        return

    log.error(
        "unhandled_exception",
        exc_info=context.error,
        update_type=type(update).__name__,
    )

    if not isinstance(update, Update):
        return
    message = update.effective_message
    if message is None:
        return
    try:
        await reply(message, APOLOGY)
    except Exception:  # noqa: BLE001
        # The apology itself failed, most likely a network blip or a chat the
        # bot was just removed from. Nothing further to try.
        log.warning("apology_failed", chat_id=message.chat_id)
