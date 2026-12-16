"""Who the model is told it is talking to.

Two sources, and they are not the same object. Telegram's `User` carries the
name, handle, ID, language, and premium flag. It carries no admin status: that
lives on `ChatMember`, is per chat rather than per user, and costs an API call
to read. So the label is assembled from both, and the second half is optional
because a direct chat has no such thing as an administrator.

The `User` fields left out are the bot capability flags (can_join_groups,
supports_inline_queries, and the rest). Telegram only populates those for the
bot's own account, so for a human they are all None and would be noise in every
prompt.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from telegram import Bot, ChatMember, User
from telegram.error import TelegramError

from gptbot.chat.defuse import defuse
from gptbot.log import get_logger

log = get_logger(__name__)

# Admin rights change rarely, and a lookup per message would spend a Telegram
# call on every turn to learn the same answer.
ROLE_TTL_SECONDS = 300.0
# A failed lookup is cached for less time: it is more likely to be transient.
ROLE_FAILURE_TTL_SECONDS = 60.0

# The API's own words, in the ones a reader would use. "creator" in particular
# reads as "made this account" rather than "made this group".
ROLE_NAMES = {
    ChatMember.OWNER: "chat owner",
    ChatMember.ADMINISTRATOR: "admin",
    ChatMember.MEMBER: "member",
    ChatMember.RESTRICTED: "restricted",
}


# Roles that speak for the operator inside a group. Looked up in ROLE_NAMES
# rather than restated, so a change to the labels cannot leave this behind.
# Owner and admin are level with each other, as the persona says: where the two
# conflict the most recent instruction stands.
#
# Named one by one, never every value: until 2026-09-22 this was the whole of
# ROLE_NAMES, "member" and "restricted" included, so any member of an
# allowlisted group passed owner_or_admin, pinned paid models and cancelled
# other people's reminders. The tests stubbed an ordinary member's role as None
# rather than the "member" getChatMember actually returns, so none noticed.
ADMIN_ROLES = frozenset({ROLE_NAMES[ChatMember.OWNER], ROLE_NAMES[ChatMember.ADMINISTRATOR]})
# The group's owner alone, for what an ordinary admin should not reach: someone
# else's reminder.
CHAT_OWNER_ROLES = frozenset({ROLE_NAMES[ChatMember.OWNER]})


def describe(user: User | None, role: str | None = None) -> str | None:
    """The identity prefix for one turn, or None when there is nobody to name.

    The ID is what actually identifies: display names are neither unique within
    a group nor stable between turns.
    """
    if user is None:
        return None

    # A display name is the member's own text: never one of the bot's labels.
    name = defuse(user.full_name or user.username or str(user.id))
    details: list[str] = []
    # Only when it adds something: a bare handle as the name needs no repeat.
    if user.username and user.full_name:
        details.append(f"@{user.username}")
    details.append(f"id {user.id}")
    if user.language_code:
        details.append(f"lang {user.language_code}")
    if user.is_premium:
        details.append("premium")
    if role:
        details.append(role)
    return f"{name} ({', '.join(details)})"


def brief(user: User) -> str:
    """Who wrote a kept group message: name, handle and ID, and nothing more.

    No language, premium flag or role. A kept message is context rather than a
    turn, and the role in particular stays off it: the persona treats an
    admin's word as an instruction, and an admin's aside to a friend is not one.
    """
    name = defuse(user.full_name or user.username or str(user.id))
    handle = f"@{user.username}, " if user.username and user.full_name else ""
    return f"{name} ({handle}id {user.id})"


def as_brief(label: str) -> str:
    """A `describe` label cut down to what `brief` carries: name, handle and ID.

    For a stored turn read back as context rather than answered as one, where
    the role must not travel with it, for the reason `brief` gives. Cut from
    the right, so a name holding brackets of its own survives. A label not in
    `describe`'s shape is returned unchanged.
    """
    name, sep, details = label.rpartition(" (")
    if not sep or not details.endswith(")"):
        return label
    kept = [part for part in details[:-1].split(", ") if part.startswith(("@", "id "))]
    return f"{name} ({', '.join(kept)})" if kept else name


@dataclass
class RoleCache:
    """Chat membership status, cached, and never fatal.

    A failed lookup yields None rather than raising: the bot not knowing
    whether someone is an admin is not a reason to fail their message.
    """

    ttl: float = ROLE_TTL_SECONDS
    failure_ttl: float = ROLE_FAILURE_TTL_SECONDS
    _entries: dict[tuple[int, int], tuple[float, str | None]] = field(default_factory=dict)

    async def role_for(self, bot: Bot, chat_id: int, user_id: int) -> str | None:
        key = (chat_id, user_id)
        cached = self._entries.get(key)
        if cached is not None and cached[0] > time.monotonic():
            return cached[1]

        try:
            member = await bot.get_chat_member(chat_id=chat_id, user_id=user_id)
        except TelegramError as exc:
            # Anticipated: the bot may lack the rights to ask, or the member
            # may have left between the message arriving and this call.
            log.info("chat_member_lookup_failed", chat_id=chat_id, error=str(exc)[:200])
            self._entries[key] = (time.monotonic() + self.failure_ttl, None)
            return None

        role = ROLE_NAMES.get(member.status)
        self._entries[key] = (time.monotonic() + self.ttl, role)
        return role

    def prune(self) -> int:
        """Drop expired entries. Returns how many went."""
        now = time.monotonic()
        expired = [key for key, (until, _) in self._entries.items() if until <= now]
        for key in expired:
            del self._entries[key]
        return len(expired)

    @property
    def tracked(self) -> int:
        return len(self._entries)
