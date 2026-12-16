"""What an /rsvp looks like (Phase 37, PROJECT_PLAN.md 5.22): its request, message and count.

No model here. The deadline, when there is one, is read the way /remind reads
a time (chat/reminders.py parse, then interpret), by the handler; this module
splits the request, words the refusals, and renders the message.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import KeyboardButtonStyle

from gptbot.chat import reminders as reading
from gptbot.chat.defuse import defuse
from gptbot.core.buttons import disabled_button
from gptbot.core.formatting import TIME_LOCAL, escape, time_tag
from gptbot.db.models import RSVP_CHOICES, RsvpAnswer, RsvpChoice

RSVP_PREFIX = "rsvp:"
MAX_TITLE = 200
# Names shown under each choice before "and N more", so a big group cannot
# push the message past Telegram's limit.
MAX_NAMES_SHOWN = 40

LABELS: dict[RsvpChoice, str] = {"in": "In", "maybe": "Maybe", "out": "Out"}
MARKS: dict[RsvpChoice, str] = {"in": "✅", "maybe": "🤔", "out": "❌"}
# Button colours (Bot API 9.4). Maybe stays the client's default.
STYLES: dict[RsvpChoice, str] = {
    "in": KeyboardButtonStyle.SUCCESS,
    "out": KeyboardButtonStyle.DANGER,
}
# The deadline is drawn in each reader's own zone (Phase 40b, tg-time), with
# the chat-zone text as the fallback for a client that cannot.
DEADLINE_FORMAT = TIME_LOCAL

USAGE = (
    "Ask who's coming, with In, Maybe and Out buttons:\n"
    "/rsvp Dinner at Luigi's, Friday 7pm\n"
    "Add a deadline after a | and it closes then, with the final count:\n"
    "/rsvp Dinner at Luigi's, Friday 7pm | Thursday 6pm"
)
TOO_LONG = "That is too long for an RSVP: {length} characters, and the most is {limit}."
GROUPS_ONLY = "RSVPs are for groups this bot is set up in."
READ_FAILED = "I could not read that deadline just now. Try again shortly, or leave it out."
OVER_BUDGET = (
    "I have spent this month's budget and have no free model to read the deadline with. "
    "Leave the deadline out, or try again after the reset."
)
# Why a deadline was refused, by chat/reminders.refusal_kind: never /remind's
# own sentences, which talk about reminders and can quote the reading model.
DEADLINE_REFUSALS = {
    "past": "That deadline has already passed.",
    "too_far": "That deadline is more than a year away.",
    "repeat": "A deadline is one time, not a repeating one.",
    "too_frequent": "A deadline is one time, not a repeating one.",
    "ends_early": "A deadline is one time, not a repeating one.",
}
DEADLINE_UNREADABLE = "I could not tell when that deadline is. Try a day and a time."
# The reading prompt wants something to be reminded of; a deadline has none.
DEADLINE_FALLBACK = "the RSVP closes"

GONE = "That RSVP is no longer kept."
CLOSED = "That RSVP has closed."
TAKEN_BACK = "Answer taken back."


@dataclass(frozen=True)
class Request:
    """What /rsvp was given: the question, and the deadline as written, if any."""

    title: str
    deadline: str | None = None


def parse_request(text: str) -> Request:
    """Split "<title> | <deadline>". Defused and on one line; the title may be empty."""
    head, _, tail = text.partition("|")
    title = defuse(" ".join(head.split()))
    deadline = defuse(" ".join(tail.split())) or None
    return Request(title=title, deadline=deadline)


def refusal(request: Request) -> str | None:
    """Why /rsvp will not make this one, or None."""
    if not request.title:
        return USAGE
    if len(request.title) > MAX_TITLE:
        return TOO_LONG.format(length=len(request.title), limit=MAX_TITLE)
    return None


def deadline_refusal(parsed: reading.Parsed) -> str | None:
    """Why the deadline the model read cannot be used, or None when it can."""
    if parsed.repeat is not None:
        return DEADLINE_REFUSALS["repeat"]
    if parsed.error is not None:
        return DEADLINE_REFUSALS.get(reading.refusal_kind(parsed.error), DEADLINE_UNREADABLE)
    if parsed.due is None:
        return DEADLINE_UNREADABLE
    return None


def keyboard(rsvp_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    f"{MARKS[choice]} {LABELS[choice]}",
                    callback_data=f"{RSVP_PREFIX}{rsvp_id}:{choice}",
                    style=STYLES.get(choice),
                )
                for choice in RSVP_CHOICES
            ]
        ]
    )


def closed_keyboard(answers: list[RsvpAnswer]) -> InlineKeyboardMarkup:
    """The three buttons greyed out at the close, each with its final count."""
    return InlineKeyboardMarkup(
        [
            [
                disabled_button(
                    f"{MARKS[choice]} {LABELS[choice]} "
                    f"({sum(1 for answer in answers if answer.choice == choice)})"
                )
                for choice in RSVP_CHOICES
            ]
        ]
    )


def parse_tap(data: str) -> tuple[int, RsvpChoice] | None:
    """The RSVP and choice a button carries, or None for anything malformed."""
    raw = data.removeprefix(RSVP_PREFIX)
    rsvp_id, _, choice = raw.partition(":")
    if not rsvp_id.isdigit() or choice not in RSVP_CHOICES:
        return None
    return int(rsvp_id), choice


def _names(answers: list[RsvpAnswer]) -> str:
    shown = ", ".join(escape(answer.name) for answer in answers[:MAX_NAMES_SHOWN])
    more = len(answers) - MAX_NAMES_SHOWN
    return f"{shown} and {more} more" if more > 0 else shown


def _tally(answers: list[RsvpAnswer]) -> list[str]:
    lines = []
    for choice in RSVP_CHOICES:
        chosen = [answer for answer in answers if answer.choice == choice]
        line = f"{MARKS[choice]} <b>{LABELS[choice]}</b> ({len(chosen)})"
        if chosen:
            line += f": {_names(chosen)}"
        lines.append(line)
    return lines


def render(
    title: str,
    answers: list[RsvpAnswer],
    *,
    deadline: dt.datetime | None,
    zone: ZoneInfo,
    closed: bool = False,
) -> str:
    """The RSVP message as HTML: the question, the deadline, and who answered what."""
    lines = [f"📅 <b>{escape(title)}</b>"]
    if closed:
        lines.append("<i>Closed.</i>")
    elif deadline is not None:
        by = time_tag(deadline, reading.when(deadline, zone), DEADLINE_FORMAT)
        lines.append(f"Answer by {by}.")
    else:
        lines.append("Tap to answer; tap again to take it back.")
    return "\n".join([*lines, "", *_tally(answers)])


def final_count(title: str, answers: list[RsvpAnswer]) -> str:
    """The one post at the deadline, as HTML: the final In, Maybe and Out."""
    coming = sum(1 for answer in answers if answer.choice == "in")
    head = f"📅 <b>{escape(title)}</b> has closed. {coming} coming."
    return "\n".join([head, "", *_tally(answers)])
