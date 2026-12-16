"""Birthdays (Phase 38, PROJECT_PLAN.md 5.23): reading a date, the list, the greeting.

Dates are read in code, never by a model: a day and a month, in words or as
an ISO date. "14/3" and "3/14" are refused when both numbers could be a month,
since only the person knows which they meant. No year is kept, so no age.

The greeting on the day is written by the chat's model in the chat's voice,
from the person's first name alone, with a fixed line in code to fall back on.
The model is told nothing about how the date was kept.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
from collections.abc import Sequence

from gptbot.core.formatting import escape
from gptbot.db.models import Birthday

# The local hour from which the day's greetings go out.
GREET_HOUR = 9
# Birthdays listed by /birthdays, soonest first.
MAX_LISTED = 30

USAGE = (
    "Set your birthday for this chat, day and month, like /birthday 14 March. "
    "/birthday shows yours, /birthday off removes it, and /birthdays lists who's next."
)
GROUPS_ONLY = "Birthdays are for groups this bot is set up in."
UNREADABLE = "I could not read that date. Try a day and a month in words, like /birthday 14 March."
AMBIGUOUS = (
    "{text} could be either day first or month first. Write the month in words, "
    "like /birthday 14 March."
)
SET_OWN = "Got it: your birthday here is {date}. On the day I'll say happy birthday in the group."
SET_THEIRS = "Got it: {name}'s birthday here is {date}."
SHOWN = "Your birthday here is {date}. /birthday off removes it."
NOT_SET = "You have no birthday set here. " + USAGE
REMOVED_OWN = "Removed your birthday here."
REMOVED_THEIRS = "Removed {name}'s birthday here."
NOTHING_TO_REMOVE = "There was no birthday set to remove."
FROM_NEXT_YEAR = " That's today, so happy birthday! The greeting in the group starts next year."
NOT_A_PERSON = "That message is not from a person whose birthday I can keep."
OPTED_OUT = "That person's messages are not kept here, so their birthday is not either."
NONE_KEPT = "No birthdays set here yet. " + USAGE
OFF_WORDS = {"off", "remove", "delete", "clear", "forget"}

_MONTHS = {name.lower(): number for number, name in enumerate(calendar.month_name) if name}
_MONTHS |= {name.lower(): number for number, name in enumerate(calendar.month_abbr) if name}
_MONTHS["sept"] = 9
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_WORDS_DAY_FIRST = re.compile(rf"^{_DAY}(?:\s+of)?\s+([a-z]+)\.?$")
_WORDS_MONTH_FIRST = re.compile(rf"^([a-z]+)\.?\s+{_DAY}$")
_ISO = re.compile(r"^(?:\d{4}-)?(\d{1,2})-(\d{1,2})$")
_NUMERIC = re.compile(r"^(\d{1,2})[/.](\d{1,2})(?:[/.]\d{2,4})?$")


class AmbiguousDateError(ValueError):
    """Both numbers could be the month."""


def _valid(month: int, day: int) -> tuple[int, int] | None:
    if not 1 <= month <= 12:
        return None
    # 2024 is a leap year, so 29 February is a date someone can be born on.
    if not 1 <= day <= calendar.monthrange(2024, month)[1]:
        return None
    return month, day


def parse_date(text: str) -> tuple[int, int] | None:
    """(month, day) from "14 March", "March 14th", "1990-03-14", "03-14" or "14/3".

    None when it is not a date. Raises AmbiguousDateError for "4/3", where either
    number could be the month.
    """
    cleaned = " ".join(text.lower().replace(",", " ").split())
    if found := _WORDS_DAY_FIRST.match(cleaned):
        month = _MONTHS.get(found.group(2))
        return _valid(month, int(found.group(1))) if month else None
    if found := _WORDS_MONTH_FIRST.match(cleaned):
        month = _MONTHS.get(found.group(1))
        return _valid(month, int(found.group(2))) if month else None
    if found := _ISO.match(cleaned):
        return _valid(int(found.group(1)), int(found.group(2)))
    if found := _NUMERIC.match(cleaned):
        first, second = int(found.group(1)), int(found.group(2))
        if first <= 12 and second <= 12 and first != second:
            raise AmbiguousDateError(text)
        if first > 12:
            return _valid(second, first)
        return _valid(first, second) if second > 12 else _valid(second, first)
    return None


def describe(month: int, day: int) -> str:
    """A date as "14 March"."""
    return f"{day} {calendar.month_name[month]}"


def falls_on(month: int, day: int, today: dt.date) -> bool:
    """Whether a birthday is today. 29 February is kept on the 28th in other years."""
    if (month, day) == (today.month, today.day):
        return True
    return (
        (month, day) == (2, 29)
        and (today.month, today.day) == (2, 28)
        and not calendar.isleap(today.year)
    )


def _next(month: int, day: int, today: dt.date) -> dt.date:
    for year in (today.year, today.year + 1, today.year + 2):
        if (month, day) == (2, 29) and not calendar.isleap(year):
            candidate = dt.date(year, 2, 28)
        else:
            candidate = dt.date(year, month, day)
        if candidate >= today:
            return candidate
    raise AssertionError("unreachable")


def render_list(kept: Sequence[Birthday], today: dt.date) -> str:
    """/birthdays as HTML: soonest first, from today."""
    if not kept:
        return escape(NONE_KEPT)
    upcoming = sorted(kept, key=lambda row: (_next(row.month, row.day, today), row.name))
    lines = ["🎂 <b>Birthdays here</b>, soonest first:"]
    for row in upcoming[:MAX_LISTED]:
        when = "today" if falls_on(row.month, row.day, today) else describe(row.month, row.day)
        lines.append(f"{escape(when)}: {escape(row.name)}")
    if len(upcoming) > MAX_LISTED:
        lines.append(f"and {len(upcoming) - MAX_LISTED} more")
    return "\n".join(lines)


def mention(user_id: int, name: str) -> str:
    """A link to the person that notifies them, showing their name and never their ID."""
    return f'<a href="tg://user?id={user_id}">{escape(name)}</a>'


# The user turn the greeting is asked with, under the chat's own system prompt
# so it comes in the chat's voice. Names no command and nothing about how the
# date was kept (test_the_model_is_never_told_how_anything_is_kept).
GREETING_REQUEST = (
    "It is {name}'s birthday today. Write a short happy birthday message to them for "
    "this group chat: one or two sentences, warm, in your voice, addressed to them by "
    "name. Only the message, nothing about how you know."
)

# Longer than this and the greeting is the fixed line instead: a voice that
# runs long would otherwise post a speech.
MAX_GREETING_CHARS = 500

# The greeting's output budget, whichever chain writes it: a couple of
# sentences, with room for reasoning. The floor is 600 (llm/budget.py).
MAX_TOKENS = 600


def greeting_request(name: str) -> str:
    return GREETING_REQUEST.format(name=name)


def plain_greeting(user_id: int, name: str) -> str:
    """The fixed line, as HTML, for when no model writes one."""
    return f"🎂 Happy birthday, {mention(user_id, name)}!"


def written_greeting(user_id: int, name: str, html: str) -> str:
    """The model's greeting, already converted to HTML, under a line that notifies them."""
    return f"🎂 {mention(user_id, name)}\n{html}"
