"""Reading a reminder request: when, and what to say.

The model reads it, because people say times in more ways than any parser can
list. What it returns is checked here before anything is stored. A model can
hand back a time already past, a date years off, or prose instead of JSON, and
each of those becomes a sentence the user reads rather than a reminder that
silently never fires.

Clock times are read in the chat's timezone (`/timezone`, defaulting to
REMINDER_TIMEZONE, which defaults to UTC). The model gives a wall-clock time in
that zone with no offset and the code localises it, because a model asked for
an offset has to know daylight saving for a date months away. Until 2026-11-23
every clock time was UTC. A reminder may also repeat: every day, every weekday,
every week or every month, from the first time it was set for. Since
2026-11-25 (Phase 24) also on chosen days of the week, every so many minutes
(an hour at least), and until an end.
"""

from __future__ import annotations

import calendar
import datetime as dt
import json
import re
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo

from gptbot.llm.chain import ModelChain
from gptbot.llm.client import Completion, Message
from gptbot.log import get_logger

log = get_logger(__name__)

MAX_TEXT_CHARS = 300
MAX_AHEAD = dt.timedelta(days=366)

UNREADABLE = (
    "I could not work out when that should be. Try something like "
    "/remind tomorrow at 5pm to call mum."
)
IN_THE_PAST = "That time has already passed. Clock times here are read in {zone}."
TOO_FAR = "That is more than a year away, which is further ahead than I keep reminders."
UNSUPPORTED_REPEAT = (
    "I can repeat a reminder every day, every weekday, on chosen days of the week, "
    "every week, every month, or every so many hours (from one hour to a week). "
    "For anything else, set separate reminders."
)
TOO_FREQUENT = "The shortest repeat I keep is every hour."
ENDS_TOO_SOON = "That would end before it first goes off."
NOTHING_NAMED = (
    "Tell me what to remind you of as well, like /remind tomorrow at 5pm to call mum, "
    "or send /remind tomorrow at 5pm as a reply to the message to be reminded of."
)

UTC = ZoneInfo("UTC")

# What a repeat may be, and how each reads after "I will remind you".
REPEATS: dict[str, str] = {
    "daily": "every day",
    "weekdays": "every weekday",
    "weekly": "every week",
    "monthly": "every month",
}
# Stored forms beyond REPEATS (Phase 24): chosen weekdays as "days:03" (Python
# weekdays, Monday 0, ascending), and a gap in minutes as "every:120".
DAYS_PREFIX = "days:"
EVERY_PREFIX = "every:"
MIN_GAP_MINUTES = 60
MAX_GAP_MINUTES = 7 * 24 * 60
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

# How far ahead a next time is looked for, in days or months. Generous: every
# repeat finds one within 8 days or 2 months, so hitting this means bad data.
_SEARCH_DAYS = 400
_SEARCH_MONTHS = 30

# Constant, like the chat's system prompt, so repeated requests share a prefix.
PARSER_PROMPT = """You read reminder requests and reply with one JSON object and nothing else.

When you can tell when, reply with
{"due": "<YYYY-MM-DDTHH:MM>", "text": "<what to remind them about>", "repeat": null,
"days": null, "minutes": null, "until": null}
When you cannot, reply with {"error": "<a short reason>"}

The request starts with the current date and time in the chat's timezone, and
"due" is a time in that same timezone, written with no UTC offset. Only when
the request names another timezone, write "due" in that timezone with its UTC
offset. Work out relative times such as "in 2 hours", "tomorrow" or "next
friday" from the current time, and when only a time of day is given, use its
next occurrence. For a vague part of the day use morning 09:00, lunch 12:00,
afternoon 15:00, evening 18:00 and tonight 20:00.

When the reminder repeats, set "due" to the first time it should go off and
"repeat" to one of:
- "daily", "weekdays", "weekly" or "monthly";
- "days" for chosen days of the week, with "days" listing them in English,
  such as ["monday", "thursday"];
- "interval" for every so many minutes, hours or days, with "minutes" the gap
  in minutes: every 2 hours is 120, every other day is 2880. Write the gap
  asked for even when it is short. When no start is given, "due" is now plus
  the gap.
Otherwise "repeat", "days" and "minutes" are null. Any other repetition, such
as the second Tuesday of each month, is an error.

When a repeating reminder should stop, set "until" to the last day it may go
off as "YYYY-MM-DD", or the last time as "YYYY-MM-DDTHH:MM", in the same
timezone as "due": "until friday", "for two weeks". Otherwise "until" is null.

The text is the thing to be reminded of, short and without the time words:
"tomorrow at 5pm to call mum" becomes "call mum", and "every monday at 9 to
water the plants" becomes "water the plants". Keep the language the request
was written in. When the request says when but names nothing to be reminded
of, such as "tomorrow at 9" or "in 2 hours", "text" is null: never make one up."""

# The answer's shape, fixed by structured output when a Claude model reads the
# request. The chain hands it to Claude attempts only: an OpenRouter attempt is
# asked by PARSER_PROMPT alone, as before, which is why the prompt still spells
# the shape out. Both answers go through interpret(). The shape is the chime
# check's, which was probed: one object, every field required and nullable,
# so the error answer is {"due": null, "text": null, "error": "..."}. A schema
# fixes the shape only, so every value is still checked below, `repeat`
# included: a plain string here, its value checked against REPEATS.
READING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "due": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "text": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "repeat": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "days": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
        "minutes": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "until": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "error": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": ["due", "text", "repeat", "days", "minutes", "until", "error"],
    "additionalProperties": False,
}

# Models wrap JSON in a code fence, or in a sentence, often enough to plan for.
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class Parsed:
    """A reminder the model read, or why it could not be read. Check `error` first."""

    # UTC. For a repeat, the first time it goes off, which may be later than
    # the time the model gave: "every weekday at 9" asked on a Friday night.
    due: dt.datetime | None = None
    text: str | None = None
    error: str | None = None
    # A stored form (REPEATS, "days:..", "every:.."), or None for a one-off.
    repeat: str | None = None
    # UTC. For a repeat, the time the model gave, which every later time is
    # counted from: its wall-clock time, weekday and day of the month.
    anchor: dt.datetime | None = None
    # UTC. The last moment a series may go off, or None for no end.
    ends: dt.datetime | None = None


def request_messages(request: str, now: dt.datetime, zone: ZoneInfo = UTC) -> list[Message]:
    """The request with the current time in the chat's zone. The system prompt never changes."""
    local = now.astimezone(zone)
    return [
        {"role": "system", "content": PARSER_PROMPT},
        {
            "role": "user",
            "content": f"[Now: {local:%Y-%m-%dT%H:%M}, a {local:%A}, in {zone.key}]\n{request}",
        },
    ]


def interpret(
    reply: str, now: dt.datetime, zone: ZoneInfo = UTC, *, fallback: str | None = None
) -> Parsed:
    """Check what the model said, turning every way it can be wrong into a refusal.

    A time with no offset is a wall-clock time in `zone`, localised here; one
    with an offset (the request named another zone) is taken as given.

    `fallback` is what to be reminded of when the request names nothing, a
    /remind sent as a reply (Phase 33): the replied message's text, put in by
    code rather than shown to the model, whose time words would be read too.
    Without one, a request naming nothing is refused with NOTHING_NAMED.
    """
    found = _JSON_OBJECT.search(reply)
    if found is None:
        return Parsed(error=UNREADABLE)
    try:
        data = json.loads(found.group(0))
    except json.JSONDecodeError:
        return Parsed(error=UNREADABLE)
    if not isinstance(data, dict):
        return Parsed(error=UNREADABLE)

    reason = data.get("error")
    if isinstance(reason, str) and reason.strip():
        return Parsed(
            error=(
                f"I could not work out when that should be ({reason.strip().rstrip('.')[:200]}). "
                "Try something like /remind in 2 hours to check the oven."
            )
        )

    due_raw, text = data.get("due"), data.get("text")
    if not isinstance(due_raw, str):
        return Parsed(error=UNREADABLE)
    if text is not None and not isinstance(text, str):
        return Parsed(error=UNREADABLE)
    if text is None or not text.strip() or text.strip().lower() in ("null", "none"):
        if fallback is None or not fallback.strip():
            return Parsed(error=NOTHING_NAMED)
        text = fallback
    try:
        due = dt.datetime.fromisoformat(due_raw.strip())
    except ValueError:
        return Parsed(error=UNREADABLE)

    repeat, refusal = _stored_form(data)
    if refusal is not None:
        return Parsed(error=refusal)

    # No offset is the chat's wall clock, never the server's local time.
    due = due.replace(tzinfo=zone) if due.tzinfo is None else due
    due = due.astimezone(dt.UTC).replace(second=0, microsecond=0)
    cleaned = _one_line(text)
    if repeat is not None:
        # The model's time sets the pattern; the first time is the first one
        # that fits it from now on, so "every day at 9" asked at 10 starts
        # tomorrow rather than being refused as past.
        first = next_time(due, repeat, zone.key, after=now - dt.timedelta(microseconds=1))
        if first is None:
            return Parsed(error=UNREADABLE)
        if first - now > MAX_AHEAD:
            return Parsed(error=TOO_FAR)
        ends, unreadable = _end(data.get("until"), zone)
        if unreadable:
            return Parsed(error=UNREADABLE)
        if ends is not None and ends < first:
            return Parsed(error=ENDS_TOO_SOON)
        return Parsed(due=first, text=cleaned, repeat=repeat, anchor=due, ends=ends)
    if due <= now:
        return Parsed(error=IN_THE_PAST.format(zone=zone.key))
    if due - now > MAX_AHEAD:
        return Parsed(error=TOO_FAR)
    return Parsed(due=due, text=cleaned)


def refusal_kind(error: str) -> str:
    """Which refusal a Parsed.error is, as a word a note to the model can carry.

    The sentences name /remind and one quotes the reading model's own reason,
    so a reminder set by the chat model (llm/reminder.py) is told the kind and
    never the sentence.
    """
    kinds = {
        TOO_FAR: "too_far",
        UNSUPPORTED_REPEAT: "repeat",
        TOO_FREQUENT: "too_frequent",
        ENDS_TOO_SOON: "ends_early",
        NOTHING_NAMED: "no_what",
    }
    if error in kinds:
        return kinds[error]
    if error.startswith(IN_THE_PAST.split("{", 1)[0]):
        return "past"
    return "unreadable"


def _one_line(text: str) -> str:
    """A reminder's text as stored: one line, clipped."""
    return " ".join(text.split())[:MAX_TEXT_CHARS]


def _stored_form(data: dict[str, Any]) -> tuple[str | None, str | None]:
    """The repeat the model described, as stored, or the sentence refusing it.

    (None, None) is a reminder that goes off once. A repeat that was asked for
    and cannot be kept is refused, never stored as a one-off.
    """
    raw = data.get("repeat")
    if raw is None:
        return None, None
    if not isinstance(raw, str):
        return None, UNREADABLE
    kind = raw.strip().lower()
    if kind in ("", "null", "none"):
        return None, None
    if kind in REPEATS:
        return kind, None
    if kind == "days":
        return _days_form(data.get("days"))
    if kind == "interval":
        minutes = data.get("minutes")
        if not isinstance(minutes, int) or isinstance(minutes, bool) or minutes <= 0:
            return None, UNREADABLE
        if minutes < MIN_GAP_MINUTES:
            return None, TOO_FREQUENT
        if minutes > MAX_GAP_MINUTES:
            return None, UNSUPPORTED_REPEAT
        return f"{EVERY_PREFIX}{minutes}", None
    return None, UNSUPPORTED_REPEAT


def _days_form(raw: object) -> tuple[str | None, str | None]:
    """Weekday names to "days:03", with the two patterns that have a name of their own."""
    if not isinstance(raw, list) or not raw:
        return None, UNREADABLE
    chosen: set[int] = set()
    for name in raw:
        if not isinstance(name, str):
            return None, UNREADABLE
        word = name.strip().lower()
        # "mon", "thurs": a prefix of one weekday only.
        matches = [i for i, day in enumerate(WEEKDAYS) if len(word) >= 2 and day.startswith(word)]
        if len(matches) != 1:
            return None, UNREADABLE
        chosen.add(matches[0])
    if chosen == set(range(7)):
        return "daily", None
    if chosen == set(range(5)):
        return "weekdays", None
    return DAYS_PREFIX + "".join(str(day) for day in sorted(chosen)), None


def _end(raw: object, zone: ZoneInfo) -> tuple[dt.datetime | None, bool]:
    """The last moment a series may go off, in UTC, and whether it was unreadable.

    A date alone is the end of that day in the chat's zone, so "until friday"
    includes Friday.
    """
    if raw is None or (isinstance(raw, str) and raw.strip().lower() in ("", "null", "none")):
        return None, False
    if not isinstance(raw, str):
        return None, True
    value = raw.strip()
    try:
        if len(value) == 10:
            day = dt.date.fromisoformat(value)
            end = dt.datetime.combine(day, dt.time(23, 59), tzinfo=zone)
        else:
            end = dt.datetime.fromisoformat(value)
            end = end.replace(tzinfo=zone) if end.tzinfo is None else end
    except ValueError:
        return None, True
    return end.astimezone(dt.UTC).replace(second=0, microsecond=0), False


def weekdays_of(repeat: str) -> frozenset[int] | None:
    """The weekdays of a "days:" form, or None when it is not one or is malformed."""
    if not repeat.startswith(DAYS_PREFIX):
        return None
    digits = repeat.removeprefix(DAYS_PREFIX)
    if not digits or any(c not in "0123456" for c in digits):
        return None
    return frozenset(int(c) for c in digits)


def gap_of(repeat: str) -> dt.timedelta | None:
    """The gap of an "every:" form, or None when it is not one or is out of range."""
    if not repeat.startswith(EVERY_PREFIX):
        return None
    digits = repeat.removeprefix(EVERY_PREFIX)
    if not digits.isdigit():
        return None
    minutes = int(digits)
    if not MIN_GAP_MINUTES <= minutes <= MAX_GAP_MINUTES:
        return None
    return dt.timedelta(minutes=minutes)


def next_time(
    anchor: dt.datetime, repeat: str, zone_name: str, *, after: dt.datetime
) -> dt.datetime | None:
    """The first time a repeating reminder goes off strictly after `after`, in UTC.

    Counted from `anchor` in the zone the reminder was set in, so its
    wall-clock time holds across daylight saving and a monthly one set for the
    31st comes back to the 31st after a short month. Never raises and never
    loops without end: the delivery job calls it for every chat in one pass, so
    a bad row must cost that row alone. None when nothing can be worked out,
    which the caller treats as the end of the series.
    """
    try:
        if repeat.startswith(EVERY_PREFIX):
            return _next_gap(anchor, repeat, after)
        zone = ZoneInfo(zone_name)
        local = anchor.astimezone(zone)
        clock = local.time().replace(tzinfo=None)
        start = local.date()
        if repeat == "monthly":
            return _next_monthly(start, clock, zone, after)
        chosen = weekdays_of(repeat)
        if repeat not in ("daily", "weekdays", "weekly") and chosen is None:
            return None
        floor = max(start, after.astimezone(zone).date() - dt.timedelta(days=1))
        for offset in range(_SEARCH_DAYS):
            day = floor + dt.timedelta(days=offset)
            if repeat == "weekdays" and day.weekday() >= 5:
                continue
            if repeat == "weekly" and (day - start).days % 7:
                continue
            if chosen is not None and day.weekday() not in chosen:
                continue
            candidate = dt.datetime.combine(day, clock, tzinfo=zone).astimezone(dt.UTC)
            if candidate > after:
                return candidate
    except ValueError, OverflowError, KeyError, OSError:
        # A zone that will not load, or a date past the calendar's end.
        return None
    return None


def _next_gap(anchor: dt.datetime, repeat: str, after: dt.datetime) -> dt.datetime | None:
    """The "every:" case: the anchor plus a whole number of gaps, in elapsed time.

    Worked out arithmetically, so a bot down for a day lands on the next slot
    of the original grid in one step rather than walking every missed one.
    """
    gap = gap_of(repeat)
    if gap is None:
        return None
    anchor = anchor.astimezone(dt.UTC)
    if anchor > after:
        return anchor
    steps = (after - anchor) // gap + 1
    return anchor + steps * gap


def _next_monthly(
    start: dt.date, clock: dt.time, zone: ZoneInfo, after: dt.datetime
) -> dt.datetime | None:
    """The monthly case: the anchor's day, or the month's last day when it is shorter."""
    floor = after.astimezone(zone).date()
    year, month = start.year, start.month
    # Skip ahead to the month before `after`'s, never earlier than the anchor.
    gap = (floor.year - year) * 12 + floor.month - month - 1
    if gap > 0:
        year, month = divmod(year * 12 + month - 1 + gap, 12)
        month += 1
    for _ in range(_SEARCH_MONTHS):
        day = min(start.day, calendar.monthrange(year, month)[1])
        candidate = dt.datetime.combine(dt.date(year, month, day), clock, tzinfo=zone)
        candidate = candidate.astimezone(dt.UTC)
        if candidate > after:
            return candidate
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return None


def describe_repeat(repeat: str, anchor: dt.datetime, zone_name: str) -> str:
    """How a series reads: "every Monday at 09:00 America/Chicago", in the zone it was set in.

    The zone by name, not an abbreviation: the anchor's "CST" would be wrong
    for every summer time the series goes off.
    """
    try:
        zone = ZoneInfo(zone_name)
    except ValueError, KeyError, OSError:
        zone = UTC
    local = anchor.astimezone(zone)
    at = f"at {local:%H:%M} {zone.key}"
    gap = gap_of(repeat)
    if gap is not None:
        return f"every {_gap_words(gap)} from {local:%H:%M} {zone.key}"
    chosen = weekdays_of(repeat)
    if chosen is not None:
        names = [_WEEKDAY_NAMES[day] for day in sorted(chosen)]
        listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        return f"every {listed} {at}"
    if repeat == "weekly":
        return f"every {local:%A} {at}"
    if repeat == "monthly":
        return f"on the {_ordinal(local.day)} of every month {at}"
    return f"{REPEATS.get(repeat, repeat)} {at}"


def _gap_words(gap: dt.timedelta) -> str:
    """ "2 hours", "90 minutes", "2 days", "hour": what follows "every"."""
    minutes = int(gap.total_seconds() // 60)
    for unit, size in (("day", 1440), ("hour", 60)):
        if minutes % size == 0:
            count = minutes // size
            return unit if count == 1 else f"{count} {unit}s"
    return f"{minutes} minutes"


def describe_end(ends: dt.datetime, zone_name: str) -> str:
    """ "until Fri 27 Nov, 23:59 CST": the end of a series, in the zone it was set in."""
    try:
        zone = ZoneInfo(zone_name)
    except ValueError, KeyError, OSError:
        zone = UTC
    return f"until {when(ends, zone)}"


def _ordinal(day: int) -> str:
    suffix = "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


async def parse(
    chain: ModelChain,
    request: str,
    now: dt.datetime,
    zone: ZoneInfo = UTC,
    *,
    fallback: str | None = None,
) -> tuple[Parsed, Completion]:
    """Ask the chain when, then check the answer. Raises LLMError if no model answers.

    The completion comes back too, so the caller can record what reading the
    request cost: it is spend like any other, and the budget has to see it.
    A Claude attempt is held to READING_SCHEMA; any other reads the prompt.
    `fallback` is the replied message's text, for a request naming nothing.
    """
    completion = await chain.complete(
        request_messages(request, now, zone), output_schema=READING_SCHEMA
    )
    parsed = interpret(completion.text, now, zone, fallback=fallback)
    log.info(
        "reminder_parsed",
        served_by=completion.model,
        understood=parsed.error is None,
        # Whether the replied message's text became the reminder's.
        anchored=fallback is not None and parsed.text == _one_line(fallback),
        repeat=parsed.repeat,
        ends=parsed.ends is not None,
        zone=zone.key,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        cost_usd=completion.cost,
    )
    return parsed, completion


def until(delta: dt.timedelta) -> str:
    """How far off, as a person would say it."""
    seconds = delta.total_seconds()
    if seconds < 90:
        return "in a minute"
    if seconds < 90 * 60:
        return f"in {round(seconds / 60)} minutes"
    if seconds < 36 * 3600:
        return f"in {round(seconds / 3600)} hours"
    return f"in {round(seconds / 86400)} days"


def when(due: dt.datetime, zone: ZoneInfo = UTC) -> str:
    """A due time as "Wed 16 Sep, 17:00 UTC", in the chat's zone ("17:00 CST")."""
    local = due.astimezone(zone)
    return f"{local:%a} {local.day} {local:%b}, {local:%H:%M} {local:%Z}"
