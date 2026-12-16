"""set_reminder: the model asks for a reminder in the person's words, and the bot sets it.

Phase 33, PROJECT_PLAN.md 5.18, the owner's choice on 2026-11-25. The model
passes the request as the person put it; the bot reads it the way /remind
does (chat/reminders.parse, then interpret()), applies the chat's cap, stores
it, and posts the usual confirmation with its Cancel button before the
answer. The answer is asked for with a note on the current turn saying it was
set, or why not, and no tool to call, the round trip search and pictures make.

Reading is a second completion on purpose. The turn carries no time of day
and no zone the model could be trusted with, and the reading prompt is the
one that has been checked against every way a time can be misread.

Knowingly another exception to "the model is never told how anything is
stored" (the owner's choice): the description says a reminder can be set and
names no command, and so do the notes.

The setting itself is the bot's (handlers/reminders.py), handed to the chain
as a `ReminderSetter`; this module only describes the function, reads a call
and words the notes.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from gptbot.llm.search import ToolCall

REMINDER_TOOL_NAME = "set_reminder"

# Byte-stable: it rides at the front of every request offering it, last of the
# functions, so rewording it misses the cache once.
REMINDER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": REMINDER_TOOL_NAME,
        "description": (
            "Set a reminder: a message sent in this chat at a later time, to the person "
            "asking. Use only when someone asks you to remind them, or the chat, of something "
            'at a time or on a schedule. Not for remarks like "remind me never to do that '
            'again", for talk about forgetting things, or for anything said in passing.'
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": (
                        "The request in the asker's own words, saying when and what, such as "
                        '"tomorrow at 5pm to call mum" or "every Monday at 9 to put the bins '
                        'out". Spell out what "this" or "that" refers to.'
                    ),
                }
            },
            "required": ["request"],
        },
    },
}

MAX_REQUEST_CHARS = 400

# Why no reminder was set, in words the answer can pass on. Written here,
# never the refusal sentence /remind sends: those name commands, and one
# quotes the reading model's own reason, which the answer would repeat.
REASONS: dict[str, str] = {
    "past": "that time has already passed",
    "too_far": "it is more than a year away, further ahead than reminders are kept",
    "repeat": (
        "that repeat cannot be kept: a reminder can repeat every day, every weekday, on "
        "chosen days of the week, every week, every month, or every so many hours from one "
        "hour to a week"
    ),
    "too_frequent": "the shortest repeat is every hour",
    "ends_early": "it would end before it first goes off",
    "no_what": "the request did not say what to remind them of",
    "unreadable": "the time could not be worked out from the request",
    "full": "this chat already has as many reminders waiting as it can hold",
    "budget": "this month's budget is spent",
    "unavailable": "the request could not be read just now",
}


@dataclass(frozen=True)
class ReminderOutcome:
    """What came of the request: when it is set for, or why nothing was set."""

    # How the confirmation names the time, such as "Wed 26 Nov, 17:00 CST".
    # With reason "redo", when the reminder the redone message set goes off
    # next, or None when none from it is waiting.
    when: str | None = None
    # A key of REASONS, or "redo" for a /retry, which never sets one.
    reason: str | None = None


# Sets the reminder for one request and posts its confirmation. Never raises;
# built per turn by the handler, which knows the chat and who is asking.
ReminderSetter = Callable[[str], Awaitable[ReminderOutcome]]


def reminder_request(calls: Sequence[ToolCall]) -> str | None:
    """The first set_reminder call's request, on one line and clipped, or None."""
    call = next((c for c in calls if c.name == REMINDER_TOOL_NAME), None)
    if call is None:
        return None
    try:
        parsed = json.loads(call.arguments) if call.arguments else {}
    except ValueError:
        return None
    raw = parsed.get("request") if isinstance(parsed, dict) else None
    if not isinstance(raw, str):
        return None
    request = " ".join(raw.split())[:MAX_REQUEST_CHARS]
    return request or None


def _others(skipped: int) -> str:
    """What the note adds when more than one reminder was asked for at once."""
    if skipped <= 0:
        return ""
    return (
        f" Only one reminder is set per message, so the other {skipped} asked for "
        "were not: say they need asking for again, one at a time."
    )


def set_block(when: str, *, skipped: int = 0) -> str:
    """The note the answer is asked with once the reminder is set."""
    return (
        f"[A reminder was set for {when}. Its confirmation, with that time and a button to "
        "cancel it, is already posted above, so do not repeat the details: acknowledge it "
        f"in a few words and answer anything else the message asked.{_others(skipped)}]"
    )


def refused_block(reason: str, *, skipped: int = 0) -> str:
    """The note when nothing was set, saying why in words the answer may pass on."""
    if reason == "redo":
        return redo_block(None)
    said = REASONS.get(reason, REASONS["unreadable"])
    return (
        f"[No reminder was set: {said}. Say so in a sentence, without claiming it is set, "
        f"and answer anything else the message asked.{_others(skipped)}]"
    )


def redo_block(when: str | None) -> str:
    """The note when an answer being redone asks for a reminder, which it never sets.

    Worded from what is stored, never assumed: the first answer may have come
    from a model offered no function, or had its reminder refused, and a note
    saying it was dealt with let the redone answer claim one that never was.
    `when` is the next time of a reminder linked to the redone message, which
    may be one someone set by replying to it rather than the first answer's.
    """
    if when is not None:
        return (
            "[No reminder was set: an answer being redone never sets one. A reminder linked "
            f"to this message is waiting and goes off next {when}. Do not say you set "
            "another.]"
        )
    return (
        "[No reminder was set: an answer being redone never sets one, and none linked to "
        "this message is waiting now (never set, already gone off, or cancelled). Do not say "
        "one is set; if it is still wanted, it needs asking for again in a new message.]"
    )


def outcome_block(outcome: ReminderOutcome, *, skipped: int = 0) -> str:
    if outcome.reason == "redo":
        return redo_block(outcome.when)
    if outcome.when is not None:
        return set_block(outcome.when, skipped=skipped)
    return refused_block(outcome.reason or "unreadable", skipped=skipped)


def asked_note(outcome: ReminderOutcome) -> str:
    """What the stored question says became of the reminder it asked for.

    History otherwise holds the request and no sign it was dealt with, and the
    model set the same reminder again on every later message (4 of 4 runs on
    Opus and Fable, 2026-12-16). On the question rather than the answer, where
    a model would learn to write the line instead of setting one.
    """
    if outcome.when is not None:
        return f"[The reminder this asked for was set, for {outcome.when}]"
    return "[The reminder this asked for was not set]"
