"""The owner's weekly usage summary: when it is due, and how it reads (Phase 35).

PROJECT_PLAN.md 5.20. Computed in code from rows already kept, never by a
model, so it costs nothing and goes out with every model down. Plain text,
numbers first, a few lines a section. It names models and allowlisted
groups by ID, and never a member: no message text, no name, no user ID. A
direct chat's ID is a person's, so direct chats are only ever summed.

Pure: handlers/weekly.py gathers the figures and sends.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from gptbot.core.formatting import TELEGRAM_MAX_MESSAGE
from gptbot.db.weekly import Figures
from gptbot.llm import pricewatch
from gptbot.llm.client import Balance
from gptbot.llm.spend import Wall

# Mondays at 09:00 in the deployment's zone (REMINDER_TIMEZONE).
SEND_WEEKDAY = 0
SEND_TIME = dt.time(9, 0)
WINDOW = dt.timedelta(days=7)

# How many models and groups are named before the rest are summed, which is
# what keeps the summary well inside one message.
MAX_MODELS = 5
MAX_GROUPS = 8

# The usage kinds besides replies, in the order shown. A check that reacted
# (chime_react) counts as a check too, as the chime's daily cap counts it.
OTHER_KINDS: tuple[tuple[str, str], ...] = (
    ("image", "Pictures"),
    ("drawing", "Pictures drawn by Claude"),
    ("compare", "Side-by-side answers"),
    ("catchup", "Catch-ups"),
    ("wrapped", "Recaps"),
    ("reminder", "Reminder requests read"),
    ("rsvp", "RSVP deadlines read"),
    ("birthday", "Birthday greetings written"),
    ("note", "Daily notes"),
    ("chime_check", "Chime checks"),
    ("chime_react", "Chime reactions"),
    ("chime", "Chimes"),
    ("chime_follow", "Follow-ups answered untagged"),
    ("smoke", "Smoke tests"),
    ("cache_warm", "Cache pings"),
    ("lookback", "Looks back through the chat"),
    ("persona", "Personas summed up"),
    ("failed", "Attempts billed with no answer"),
)

CUT = "\n(cut to fit one message)"


@dataclass(frozen=True)
class Spend:
    """The money lines, from the same functions /stats and the credit heads-up use."""

    cash_week: float
    claude_week: float
    cash_month: float
    budget_usd: float
    # Whether a Claude client is configured: /stats's condition for its lines.
    claude_on: bool
    credit_cycle: float
    credit_usd: float
    credit_renews: dt.datetime
    # The OpenRouter account's prepaid credit, read when the summary is built.
    # None with `balance_failed` False means it was not asked for (no client).
    balance: Balance | None = None
    balance_failed: bool = False


def week_of(now: dt.datetime, zone: str) -> dt.date:
    """The Monday, in `zone`, of the week `now` falls in."""
    local = now.astimezone(ZoneInfo(zone)).date()
    return local - dt.timedelta(days=local.weekday())


def due(now: dt.datetime, zone: str, sent: Collection[dt.date]) -> dt.date | None:
    """The week whose summary should go now, or None.

    From that Monday's 09:00 in `zone` to the week's end, so a bot that was
    down on Monday sends at its next pass that week, and never twice.
    """
    monday = week_of(now, zone)
    send_day = monday + dt.timedelta(days=SEND_WEEKDAY)
    send_at = dt.datetime.combine(send_day, SEND_TIME, tzinfo=ZoneInfo(zone))
    if now < send_at or monday in sent:
        return None
    return monday


def _plural(count: int, one: str, many: str) -> str:
    return f"{count:,} {one if count == 1 else many}"


def _money(value: float) -> str:
    return f"${value:,.2f}"


def _summed(items: Iterable[tuple[str, int]], keep: int, one: str, many: str) -> list[str]:
    """The first `keep` as lines, then everything after them on one line."""
    listed = list(items)
    lines = [f"- {name}: {count:,}" for name, count in listed[:keep]]
    others = listed[keep:]
    if others:
        label = _plural(len(others), one, many)
        lines.append(f"- {label}: {sum(count for _, count in others):,}")
    return lines


def render(
    figures: Figures,
    spend: Spend,
    *,
    since: dt.datetime,
    now: dt.datetime,
    zone: str,
    groups: frozenset[int],
) -> str:
    """The summary as sent: plain text, within one Telegram message."""
    tz = ZoneInfo(zone)
    start, end = since.astimezone(tz), now.astimezone(tz)
    lines = [f"Weekly summary: {start:%a %d %b} to {end:%a %d %b %Y} ({zone})", ""]

    replies = figures.kinds.get("reply", 0)
    lines.append(f"Replies: {replies:,}, {figures.streamed_replies:,} streamed")
    lines += _summed(figures.models.items(), MAX_MODELS, "other model", "other models")
    used = used_lines(figures)
    if used:
        lines += ["", "Replies used", *used]

    other = other_work(figures.kinds)
    if other:
        lines += ["", "Other work", *other]

    lines += [
        "",
        f"Usage estimated: {figures.estimated:,} of {figures.estimable:,} rows, "
        "the provider reported none",
    ]

    lines += [
        "",
        "Kept",
        f"- Quotes saved: {figures.quotes_saved:,}",
        f"- Reminders waiting: {figures.reminders_waiting:,}",
        f"- Facts kept: {figures.facts_kept:,}, {figures.facts_added:,} new",
    ]

    lines += ["", "Spend", f"- This week: {_money(spend.cash_week)} cash"]
    if spend.claude_on:
        lines[-1] += f", about {_money(spend.claude_week)} Claude credit"
    wall = Wall(spent=spend.cash_month, limit=spend.budget_usd)
    heading = "OpenRouter this month" if spend.claude_on else "This month"
    if not wall.enabled:
        lines.append(f"- {heading}: {_money(wall.spent)}, no monthly budget set")
    elif wall.reached:
        lines.append(
            f"- {heading}: {_money(wall.spent)} of {_money(wall.limit)}, budget spent, "
            "so replies come from free models"
        )
    else:
        lines.append(
            f"- {heading}: {_money(wall.spent)} of {_money(wall.limit)}, "
            f"{_money(wall.remaining)} left"
        )
    if spend.balance is not None:
        lines.append(
            f"- OpenRouter balance: {_money(spend.balance.left)} left "
            f"of {_money(spend.balance.bought)} bought"
        )
    elif spend.balance_failed:
        lines.append("- OpenRouter balance: could not be read just now")
    if spend.claude_on:
        of = f" of {_money(spend.credit_usd)}" if spend.credit_usd > 0 else ""
        lines.append(
            f"- Claude credit this cycle: about {_money(spend.credit_cycle)}{of}, "
            f"renews {spend.credit_renews.day} {spend.credit_renews:%B}"
        )

    lines += _groups(figures, groups)
    changed = model_lines(figures)
    if changed:
        lines += ["", "Models (per million tokens, in/out)", *changed]

    text = "\n".join(lines)
    if len(text) > TELEGRAM_MAX_MESSAGE:
        # The caps above keep it far inside, so this is never expected; a
        # refused send would be recorded as told and lose the week.
        text = text[: TELEGRAM_MAX_MESSAGE - len(CUT)] + CUT
    return text


def model_lines(figures: Figures) -> list[str]:
    """What the price watch saw change this week, per million tokens (llm/pricewatch.py)."""
    lines: list[str] = []
    for model, change, was_in, was_out, now_in, now_out in figures.price_changes[:MAX_MODELS]:
        if change == pricewatch.REPRICED:
            was = pricewatch.price_pair(was_in, was_out)
            lines.append(f"- {model}: repriced, {was} to {pricewatch.price_pair(now_in, now_out)}")
        elif change == pricewatch.UNLISTED:
            lines.append(f"- {model}: no longer listed")
        elif change == pricewatch.RELISTED:
            lines.append(f"- {model}: listed again, {pricewatch.price_pair(now_in, now_out)}")
    rest = len(figures.price_changes) - MAX_MODELS
    if rest > 0:
        lines.append(f"- {_plural(rest, 'other change', 'other changes')}")
    return lines


def used_lines(figures: Figures) -> list[str]:
    """What replies used, each line only when it happened."""
    lines = []
    if figures.searched_replies:
        lines.append(
            f"- Web search: {_plural(figures.searched_replies, 'reply', 'replies')}, "
            f"{_plural(figures.searches, 'search', 'searches')}"
        )
    if figures.pdf_replies:
        lines.append(f"- A PDF: {_plural(figures.pdf_replies, 'reply', 'replies')}")
    if figures.link_reads:
        lines.append(f"- A link read: {_plural(figures.link_reads, 'reply', 'replies')}")
    return lines


def other_work(kinds: dict[str, int]) -> list[str]:
    """Each usage kind besides replies with rows, labelled; an unnamed kind by its stored name."""
    checks = kinds.get("chime_check", 0) + kinds.get("chime_react", 0)
    lines = []
    for kind, label in OTHER_KINDS:
        count = checks if kind == "chime_check" else kinds.get(kind, 0)
        if count:
            lines.append(f"- {label}: {count:,}")
    named = {kind for kind, _ in OTHER_KINDS} | {"reply"}
    for kind in sorted(set(kinds) - named):
        if kinds[kind]:
            lines.append(f"- {kind}: {kinds[kind]:,}")
    return lines


def _groups(figures: Figures, groups: frozenset[int]) -> list[str]:
    """Per allowlisted group with any activity, by ID; everything else on one line."""
    chats = set(figures.replies_by_chat) | set(figures.chimes_by_chat) | set(figures.seen_by_chat)
    named = sorted(
        (chat for chat in chats if chat < 0 and chat in groups),
        key=lambda chat: (-figures.replies_by_chat.get(chat, 0), chat),
    )
    lines: list[str] = []

    def described(replies: int, chimes: int, seen: int) -> str:
        parts = [_plural(replies, "reply", "replies")]
        if chimes:
            parts.append(_plural(chimes, "chime", "chimes"))
        if seen:
            parts.append(_plural(seen, "message", "messages") + " seen")
        return ", ".join(parts)

    for chat in named[:MAX_GROUPS]:
        lines.append(
            f"- {chat}: "
            + described(
                figures.replies_by_chat.get(chat, 0),
                figures.chimes_by_chat.get(chat, 0),
                figures.seen_by_chat.get(chat, 0),
            )
        )
    extra = named[MAX_GROUPS:]
    unnamed = [chat for chat in chats if chat not in named]
    rest = extra + unnamed
    if rest:
        parts = []
        if extra:
            parts.append(_plural(len(extra), "more allowlisted group", "more allowlisted groups"))
        if unnamed:
            parts.append("direct chats and other groups")
        label = " plus ".join(parts)
        lines.append(
            f"- {label[0].upper()}{label[1:]}: "
            + described(
                sum(figures.replies_by_chat.get(chat, 0) for chat in rest),
                sum(figures.chimes_by_chat.get(chat, 0) for chat in rest),
                sum(figures.seen_by_chat.get(chat, 0) for chat in rest),
            )
        )
    return ["", "Chats", *lines] if lines else []
