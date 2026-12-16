"""Access control: a flat allowlist, no tiers and no quotas.

An empty allowlist denies everyone. That is deliberate. A bot that answers the
whole of Telegram while burning a shared free-tier pool is worse than a bot
that answers nobody, and an unset environment variable should not be the thing
that opens it up.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from functools import wraps
from typing import TypeVar

from telegram import Update
from telegram.ext import ContextTypes

from gptbot.config import Settings
from gptbot.log import get_logger

log = get_logger(__name__)

Handler = Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]
F = TypeVar("F", bound=Handler)


def is_allowed(settings: Settings, user_id: int | None, chat_id: int | None) -> bool:
    """True if this user or this chat is on the allowlist.

    Either match is sufficient, so an allowlisted group works for everyone in
    it without each member being listed.
    """
    if not settings.has_allowlist:
        return False
    if user_id is not None and user_id in settings.allowed_user_ids:
        return True
    return chat_id is not None and chat_id in settings.allowed_chat_ids


def follow_moves(settings: Settings, moves: Iterable[tuple[int, int]]) -> list[int]:
    """Allow each supergroup whose old group ID is allowed (PROJECT_PLAN.md 5.19).

    A group upgraded to a supergroup gets a new chat ID, and ALLOWED_CHAT_IDS
    still names the old one until the owner changes it. Adds the new IDs to
    the settings' own set, which the guard reads on every update, and
    returns those it added. Only ever widens to a chat Telegram says the
    allowed group became: the moves come from its own migration updates.
    """
    added: list[int] = []
    pending = list(moves)
    # A chat migrates once, but walk until nothing changes rather than trust it.
    while True:
        found = [
            new
            for old, new in pending
            if old in settings.allowed_chat_ids and new not in settings.allowed_chat_ids
        ]
        if not found:
            return added
        settings.allowed_chat_ids.update(found)
        added.extend(found)


def require_allowlist(
    settings: Settings, *, chat_of: Callable[[Update], int | None] | None = None
) -> Callable[[F], F]:
    """Refuse the update unless the sender is allowlisted.

    Denied updates get no reply at all. Answering "you are not authorised"
    confirms the bot exists and is a live target, so silence is the better
    response. The denial is logged so the owner can see it.

    `chat_of` names the chat checked instead of the update's own, for the
    one update that speaks for another chat: a supergroup's migration
    message, which carries the ID of the group it was.
    """

    def decorator(handler: F) -> F:
        @wraps(handler)
        async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
            user = update.effective_user
            chat = update.effective_chat
            user_id = user.id if user else None
            chat_id = chat.id if chat else None
            if chat_of is not None:
                chat_id = chat_of(update)

            if not is_allowed(settings, user_id, chat_id):
                log.warning(
                    "access_denied",
                    user_id=user_id,
                    chat_id=chat_id,
                    username=user.username if user else None,
                    handler=handler.__name__,
                )
                return

            await handler(update, context)

        return wrapper  # type: ignore[return-value]

    return decorator
