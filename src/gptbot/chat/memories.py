"""Facts about people, as the model reads them: kept with /remember.

They ride on the current turn, never in the system prompt, which has to stay
byte-stable for the cache, and they are never stored in history, like the
date. Every fact kept in a chat is sent on every turn there, so the size is
capped when a fact is stored rather than trimmed when a turn is built: what
/memory lists is exactly what the model sees, and nothing is silently dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from gptbot.chat.defuse import defuse
from gptbot.chat.tokens import estimate_tokens
from gptbot.db.models import Memory

MAX_FACT_CHARS = 200
MAX_FACTS_PER_PERSON = 10
# One delete button each on /memory, so this also keeps that keyboard small
# when every fact is short enough to slip under the token cap in bulk.
MAX_FACTS_PER_CHAT = 50
# The whole note for one chat. About $0.0009 a turn on the primary at most,
# 4% of a measured reply, and small enough that /memory lists all of it in one
# message well inside Telegram's 4096 characters.
NOTE_TOKEN_CAP = 1200

# Neutral on purpose: the model is told what is known, never how it came to be
# kept or how to keep more. The owner asked on 2026-09-23 that it stop pointing
# people at /remember, and a header naming the mechanism would teach it again.
HEADER = "[Known about people here]"


@dataclass(frozen=True)
class Fact:
    """What a stored or proposed fact needs to be rendered."""

    user_id: int
    name: str | None
    text: str


def _line(fact: Fact | Memory) -> str:
    # Written by a member, under the bot's own header: defused (chat/defuse.py).
    return f"- {fact.name or 'someone'} (id {fact.user_id}): {defuse(fact.text)}"


def render(facts: Sequence[Fact | Memory]) -> str | None:
    """The note for the current turn, oldest first. None when nothing is kept."""
    if not facts:
        return None
    return "\n".join([HEADER, *(_line(fact) for fact in facts)])


def refusal(kept: Sequence[Memory], new: Fact) -> str | None:
    """Why `new` cannot be kept alongside `kept`, or None when it can.

    `kept` is everything already stored in the chat. The order matters only for
    which sentence the person reads: the most specific reason first.
    """
    if not new.text:
        return USAGE
    if len(new.text) > MAX_FACT_CHARS:
        return TOO_LONG.format(limit=MAX_FACT_CHARS)
    theirs = [fact for fact in kept if fact.user_id == new.user_id]
    if any(fact.text.casefold() == new.text.casefold() for fact in theirs):
        return ALREADY
    if len(theirs) >= MAX_FACTS_PER_PERSON:
        return PERSON_FULL.format(limit=MAX_FACTS_PER_PERSON)
    if len(kept) >= MAX_FACTS_PER_CHAT:
        return CHAT_FULL
    note = render([*kept, new])
    if note is not None and estimate_tokens(note) > NOTE_TOKEN_CAP:
        return CHAT_FULL
    return None


USAGE = (
    "Tell me what to keep, like /remember I'm vegetarian. "
    "It stays in this chat until you delete it with /memory."
)
TOO_LONG = "That is too long to keep. Keep it under {limit} characters."
ALREADY = "I already keep that for you here."
PERSON_FULL = "You already have {limit} things kept here. Delete one with /memory first."
CHAT_FULL = "This chat's memory is full. Delete something with /memory first."
