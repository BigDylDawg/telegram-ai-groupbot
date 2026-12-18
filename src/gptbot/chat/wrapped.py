"""/wrapped: a chat's last few months, counted in code and written up by a model (Phase 34).

PROJECT_PLAN.md 5.18. Every number is counted here, from rows the database
already keeps: messages people sent the bot, `usage` by kind, the daily
notes, remembered facts and pending reminders. The model gets those counts and
the notes' topic lines, and writes one paragraph from them. It never gets a
message's text, a member's name, a fact or a reminder: the awards, which are
the only place anyone is named, are rendered here, under its paragraph.

Awards come only from explicit records, never from anything inferred about
someone: who sent the bot the most messages, kept the most facts, has the most
reminders waiting, had the most lines saved to the quote book. Never anyone a
chat owner opted out. "Most reminders set" is
not countable, since a reminder's row is deleted once it goes off and `usage`
has held no user ID since migration 0015, so the award counts the ones still
waiting. Pure: the queries are db/wrapped.py and the command handlers/wrapped.py.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from gptbot.chat.defuse import defuse
from gptbot.chat.tokens import estimate_tokens
from gptbot.core.formatting import escape
from gptbot.db.notes import Note
from gptbot.db.recall import speaker_id
from gptbot.db.reminders import utc
from gptbot.db.wrapped import Records

# How far back a recap looks, clamped to HISTORY_KEEP_DAYS by the handler so
# `usage`, which is never purged, cannot reach past the messages it is set
# beside.
WINDOW_DAYS = 90

# The notes' share of the request, and one topic line's. A day's note is at
# most eight lines of 200 characters, so ninety of them would be about 30,000
# tokens: past this, notes are taken evenly across the window.
NOTES_TOKENS = 3000
NOTE_LINE_CHARS = 200

# Under the awards, so nobody reads one as the bot's opinion of them.
AWARDS_NOTE = "Counted from what the bot keeps, never guessed."

# Names one award shows before it reads "N people, tied".
MAX_TIED = 3

# What each usage kind is called in "Most used". A whitelist: a check, a
# smoke test or writing a note is the bot's own housekeeping rather than a
# feature anyone used, and a kind added later is skipped until it is named.
# A comparison writes one row per answer, so it is counted in answers. Ties
# are shown in this order.
FEATURES: dict[str, tuple[str, str]] = {
    "reply": ("reply", "replies"),
    "image": ("picture drawn", "pictures drawn"),
    "compare": ("side-by-side answer", "side-by-side answers"),
    "reminder": ("reminder request read", "reminder requests read"),
    "chime": ("time it joined in unasked", "times it joined in unasked"),
    "chime_follow": ("reply it answered untagged", "replies it answered untagged"),
    "catchup": ("catch-up", "catch-ups"),
    "wrapped": ("recap", "recaps"),
    "birthday": ("birthday greeting", "birthday greetings"),
}

# The paragraph's output budget, whichever chain writes it. The prompt asks
# for three to six sentences, a couple of hundred tokens; the rest is room for
# reasoning. The chime check's own budget (CHECK_MAX_TOKENS) was sized for a
# few tokens of JSON, and the configured primary's is a whole reply's.
MAX_TOKENS = 1500

# After a paragraph the model stopped for length (finish_reason "length"), so
# a cut-off recap is never presented as whole.
CUT_SHORT = "\n\n[recap cut short: it ran past its length]"

PROMPT = (
    "You write a short, warm look back at the last few months of a chat with an AI "
    "assistant, like an end-of-year recap. You are given counts and the topics the chat "
    "discussed.\n\n"
    "Write one paragraph of three to six sentences: how busy it was and how that changed "
    "from month to month, the three to five biggest topics, taken only from those given, and "
    "a light closing line. Use only the numbers and topics you are given, and never invent "
    "a number, an event or a topic. Never name or describe any person, never say who said "
    "or did anything, and say nothing personal about anyone. Never say how anything was "
    "counted, kept or noted. No heading and no list: the numbers are shown under your "
    "paragraph, so mention only the ones worth a sentence."
)


@dataclass(frozen=True)
class Month:
    start: dt.date
    messages: int = 0
    people: int = 0
    replies: int = 0
    pictures: int = 0

    @property
    def quiet(self) -> bool:
        return not (self.messages or self.replies or self.pictures)


@dataclass(frozen=True)
class Award:
    title: str
    names: tuple[str, ...]
    count: int
    unit: tuple[str, str]

    def describe(self) -> str:
        if len(self.names) > MAX_TIED:
            who = f"{len(self.names)} people, tied"
        elif len(self.names) == 1:
            who = self.names[0]
        else:
            who = ", ".join(self.names[:-1]) + " and " + self.names[-1]
        return f"{self.title}: {who} ({plural(self.count, *self.unit)})"


@dataclass(frozen=True)
class Recap:
    since: dt.date
    until: dt.date
    # True when the chat's history reaches back past the window's start.
    whole_window: bool
    days: int
    group: bool
    months: tuple[Month, ...]
    messages: int
    people: int
    # (label, count), most used first.
    features: tuple[tuple[str, int], ...]
    awards: tuple[Award, ...]
    notes: tuple[Note, ...] = field(default=())

    @property
    def empty(self) -> bool:
        return not self.messages and not self.features

    @property
    def busiest(self) -> Month | None:
        """The month with the most messages to the bot, or None if none had any."""
        busy = [month for month in self.months if month.messages]
        return max(busy, key=lambda month: month.messages) if busy else None


def plural(count: int, one: str, many: str) -> str:
    return f"{count:,} {one if count == 1 else many}"


def _month_of(day: dt.date) -> dt.date:
    return day.replace(day=1)


def _months_between(first: dt.date, last: dt.date) -> list[dt.date]:
    months: list[dt.date] = []
    current = _month_of(first)
    while current <= last:
        months.append(current)
        current = (current + dt.timedelta(days=32)).replace(day=1)
    return months


def _name(label: str | None) -> str | None:
    """The display name in a stored attribution, "Name (@h, id 7, ...)"."""
    if not label:
        return None
    name, sep, _ = label.rpartition(" (")
    return name if sep and name else label


def _award(
    title: str,
    people: Sequence[tuple[int | None, str | None]],
    unit: tuple[str, str],
    left_out: frozenset[int],
) -> Award | None:
    """Whoever has the most of something, from (ID, name) per record, or None if nobody does."""
    counts: Counter[int] = Counter()
    names: dict[int, str] = {}
    for person, name in people:
        if person is None or person in left_out:
            continue
        counts[person] += 1
        # The newest name wins, as records come oldest first.
        if name:
            names[person] = name
    if not counts:
        return None
    top = max(counts.values())
    winners = sorted(
        (names.get(person, "someone") for person, count in counts.items() if count == top),
        key=str.casefold,
    )
    return Award(title=title, names=tuple(winners), count=top, unit=unit)


def tally(records: Records, *, group: bool) -> Recap:
    """The recap's numbers, all of them counted here."""
    since = records.since.astimezone(dt.UTC)
    now = records.now.astimezone(dt.UTC)
    messages = [(utc(when), label) for when, label in records.messages]
    usage = [(utc(when), kind) for when, kind in records.usage]
    seen = [when for when, _ in messages] + [when for when, _ in usage]
    started = since if records.began_before or not seen else max(since, min(seen))

    by_month: dict[dt.date, Counter[str]] = {}
    speakers: dict[dt.date, set[int]] = {}
    everyone: set[int] = set()
    for when, label in messages:
        month = _month_of(when.date())
        by_month.setdefault(month, Counter())["messages"] += 1
        person = speaker_id(label)
        if person is not None:
            speakers.setdefault(month, set()).add(person)
            everyone.add(person)
    features: Counter[str] = Counter()
    for when, kind in usage:
        # However it was drawn, it was a picture.
        kind = "image" if kind == "drawing" else kind
        month = _month_of(when.date())
        if kind == "reply":
            by_month.setdefault(month, Counter())["replies"] += 1
        elif kind == "image":
            by_month.setdefault(month, Counter())["pictures"] += 1
        if kind in FEATURES:
            features[kind] += 1

    months = tuple(
        Month(
            start=month,
            messages=by_month.get(month, Counter())["messages"],
            people=len(speakers.get(month, set())),
            replies=by_month.get(month, Counter())["replies"],
            pictures=by_month.get(month, Counter())["pictures"],
        )
        for month in _months_between(started.date(), now.date())
    )

    awards: list[Award] = []
    if group:
        candidates = (
            _award(
                "Most to say to the bot",
                [(speaker_id(label), _name(label)) for _, label in messages],
                ("message", "messages"),
                records.left_out,
            ),
            _award("Most facts kept", records.facts, ("fact", "facts"), records.left_out),
            _award(
                "Most reminders waiting",
                records.reminders,
                ("reminder", "reminders"),
                records.left_out,
            ),
            # Lines saved in the window, counted by who said them, not who
            # saved them: being quoted is the award.
            _award("Most quoted", records.quotes, ("line", "lines"), records.left_out),
        )
        awards = [award for award in candidates if award is not None]

    return Recap(
        since=started.date(),
        until=now.date(),
        whole_window=records.began_before,
        days=(now.date() - since.date()).days,
        group=group,
        months=months,
        messages=len(messages),
        people=len(everyone),
        features=tuple(
            (plural(count, *FEATURES[kind]), count)
            for kind, count in sorted(
                features.items(), key=lambda item: (-item[1], list(FEATURES).index(item[0]))
            )
        ),
        awards=tuple(awards),
        notes=tuple(note for note in records.notes if note.text.strip() != "-"),
    )


def note_lines(notes: Sequence[Note], *, budget: int = NOTES_TOKENS) -> list[str]:
    """The notes as prompt lines, oldest first, within `budget` estimated tokens.

    When all of them do not fit, every second note is tried, then every
    third, so the whole window keeps a voice rather than only its newest
    weeks. Each line is defused: a note is a model's words about members'
    words, and the bot's labels stay the bot's.
    """
    ordered = sorted(notes, key=lambda note: note.day)

    def render(chosen: Sequence[Note]) -> list[str]:
        lines: list[str] = []
        for note in chosen:
            topics = [
                defuse(" ".join(line.split()))[:NOTE_LINE_CHARS]
                for line in note.text.splitlines()
                if line.strip() and line.strip() != "-"
            ]
            if topics:
                lines.append(f"{note.day:%d %b}:")
                lines.extend(topics)
        return lines

    for stride in range(1, len(ordered) + 1):
        lines = render(ordered[::stride])
        if sum(estimate_tokens(line) + 1 for line in lines) <= budget:
            return lines
    return []


def _month_line(month: Month, recap: Recap, *, first: bool) -> str:
    label = f"{month.start:%B %Y}"
    partly: list[str] = []
    if first and recap.since.day != 1:
        partly.append(f"from the {_ordinal(recap.since.day)}")
    # The month still running is said to be, or the model reads its few days
    # as a quiet month and writes that the chat slowed down.
    if _month_of(recap.until) == month.start and not _last_day(recap.until):
        partly.append("so far")
    if partly:
        label += f" ({', '.join(partly)})"
    group = recap.group
    if month.quiet:
        return f"{label}: quiet"
    parts: list[str] = []
    # A month can have replies and no messages: `usage` outlives /reset and
    # the messages it answered do not, and "0 messages" would be wrong.
    if month.messages:
        said = plural(month.messages, "message", "messages") + " to the bot"
        if group and month.people:
            said += " from " + plural(month.people, "person", "people")
        parts.append(said)
    if month.replies:
        parts.append(plural(month.replies, "reply", "replies"))
    if month.pictures:
        parts.append(plural(month.pictures, "picture", "pictures"))
    return f"{label}: {', '.join(parts)}"


def _last_day(day: dt.date) -> bool:
    return (day + dt.timedelta(days=1)).month != day.month


def _day(day: dt.date, rest: str) -> str:
    """'3 October 2026' rather than '03 October 2026'."""
    return f"{day.day} {day.strftime(rest)}"


def _ordinal(day: int) -> str:
    suffix = "th" if 11 <= day % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def request_for(recap: Recap) -> list[dict[str, str]]:
    """The model's request: counts and topic lines, and nothing anyone wrote or is called."""
    if recap.whole_window:
        period = (
            f"the last {recap.days} days, "
            f"{_day(recap.since, '%B %Y')} to {_day(recap.until, '%B %Y')}"
        )
    else:
        period = (
            f"{_day(recap.since, '%B %Y')} to {_day(recap.until, '%B %Y')}, "
            "which is as far back as this chat's history goes"
        )
    kind = "a group chat" if recap.group else "a direct chat between one person and the assistant"
    lines = [f"Period: {period}.", f"Kind of chat: {kind}.", "", "Month by month:"]
    lines += [
        "- " + _month_line(month, recap, first=index == 0)
        for index, month in enumerate(recap.months)
    ]
    busiest = recap.busiest
    if busiest is not None and len(recap.months) > 1:
        lines.append(f"Busiest month: {busiest.start:%B %Y}.")
    if recap.group and recap.people:
        lines.append(f"Different people who talked to the assistant: {recap.people:,}.")
    if recap.features:
        lines += ["", "Totals: " + ", ".join(label for label, _ in recap.features) + "."]
    topics = note_lines(recap.notes)
    if topics:
        lines += ["", "Topics discussed, by day:", *topics]
    else:
        lines += ["", "No topics are known for this period, so name none."]
    return [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


@dataclass(frozen=True)
class Card:
    """The recap's code-written parts, as HTML and as the plain text sent if HTML is refused."""

    head_html: str
    head_plain: str
    body_html: str
    body_plain: str


def card(recap: Recap) -> Card:
    """The title, and the numbers and awards that go under the model's paragraph."""
    if recap.whole_window:
        title = f"Wrapped: the last {recap.days} days"
    else:
        title = f"Wrapped: since {_day(recap.since, '%B %Y')}"
    span = f"{_day(recap.since, '%b %Y')} to {_day(recap.until, '%b %Y')}"

    html: list[str] = []
    plain: list[str] = []

    def heading(text: str) -> None:
        if html:
            html.append("")
            plain.append("")
        html.append(f"<b>{escape(text)}</b>")
        plain.append(text)

    def line(text: str) -> None:
        html.append(escape(text))
        plain.append(text)

    heading("Month by month")
    for index, month in enumerate(recap.months):
        line(_month_line(month, recap, first=index == 0))
    if recap.features:
        heading("Most used")
        for label, _ in recap.features:
            line(label)
    if recap.awards:
        heading("Awards")
        for award in recap.awards:
            line(award.describe())
        html.append(f"<i>{escape(AWARDS_NOTE)}</i>")
        plain.append(AWARDS_NOTE)
    return Card(
        head_html=f"<b>{escape(title)}</b>\n<i>{escape(span)}</i>",
        head_plain=f"{title}\n{span}",
        body_html="\n".join(html),
        body_plain="\n".join(plain),
    )
