"""Which heads-up about the Claude credit a chat is due, and how it reads.

Phase 19, PROJECT_PLAN.md 5.10. The shared worry in a review of the Claude
ideas was the credit running out mid-cycle and the chat dropping to the backup
model without a word. So each allowlisted group is told three things at most a
cycle: the spend passed WARN_SHARE of the credit, the credit ran out, and
Claude is back.

Pure: handlers/credit_notice.py gathers the state and sends.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

from gptbot.db.models import NoticeKind

WARN: NoticeKind = "warn"
OUT: NoticeKind = "out"
BACK: NoticeKind = "back"

# The bot's own estimate, priced from usage rows by the rate table. Spend
# outside the bot (a probe) never enters `usage`, so the warning can run a
# little late, and an "out" with no warning before it is possible.
WARN_SHARE = 0.8


@dataclass(frozen=True)
class Sent:
    """A notice already sent to the chat, its times in UTC."""

    kind: str
    cycle_start: dt.datetime
    sent_at: dt.datetime


@dataclass(frozen=True)
class State:
    """What the job knows on one pass, the same for every chat."""

    cycle_start: dt.datetime
    credit_usd: float
    spent: float
    wall_stands: bool
    # When the wall last came down, or will: CreditWall.until, kept after it
    # passes. None in a process that has not met a refusal since it started.
    wall_until: dt.datetime | None
    # The latest Claude completion anywhere, which proves the credit was there.
    last_claude: dt.datetime | None
    # Whether a model Claude is not could answer, as far as paying for it goes.
    backup: bool = True


def due(sent: Sequence[Sent], state: State) -> NoticeKind | None:
    """The notice this chat should get now, or None. At most one a pass."""
    outs = [notice for notice in sent if notice.kind == OUT]
    last_out = max(outs, key=lambda notice: notice.sent_at) if outs else None
    open_out = last_out is not None and not any(
        notice.kind == BACK and notice.sent_at > last_out.sent_at for notice in sent
    )

    if state.wall_stands:
        return None if open_out else OUT

    if last_out is not None and open_out:
        # While the wall stands the chain skips Claude, so a Claude row after
        # the "out" can be a reply already in flight when the credit ran out.
        # Counted, it would post "back" as the wall expired and "out" again on
        # the next refusal. Only a success after the wall's own expiry counts.
        after = max(last_out.sent_at, state.wall_until or last_out.sent_at)
        if state.last_claude is not None and state.last_claude > after:
            return BACK
        return None

    # Once a cycle, and not at all in a cycle that has already run out: after a
    # "back" in the same cycle, the warning would come too late to mean anything.
    warned = any(
        notice.kind in (WARN, OUT) and notice.cycle_start == state.cycle_start for notice in sent
    )
    if state.credit_usd > 0 and state.spent >= WARN_SHARE * state.credit_usd and not warned:
        return WARN
    return None


def text(kind: NoticeKind, renews: dt.datetime, *, backup: bool = True) -> str:
    """The notice as sent: plain text, so it goes out with every model down.

    `backup` is whether another model can answer. Promised without one, as
    until 2026-12-15, the chat would wait for replies that are not coming.
    """
    on = f"{renews.day} {renews:%B}"
    if kind == WARN and not backup:
        return (
            f"Heads up: {WARN_SHARE:.0%} of this month's Claude credit is used, and no "
            f"backup model is available. If it runs out, I cannot answer until it renews on {on}."
        )
    if kind == OUT and not backup:
        return (
            "This month's Claude credit has run out and no backup model is available, "
            f"so I cannot answer until it renews on {on}."
        )
    if kind == WARN:
        return (
            f"Heads up: {WARN_SHARE:.0%} of this month's Claude credit is used. When it "
            f"runs out, replies come from a backup model until it renews on {on}."
        )
    if kind == OUT:
        return (
            "This month's Claude credit has run out, so replies come from a backup "
            f"model until it renews on {on}."
        )
    return "Claude is back, and replies are on Claude again."
