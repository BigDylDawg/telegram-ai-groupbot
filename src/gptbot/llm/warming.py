"""Keeping Claude's hour-long prompt cache alive between replies (Phase 44).

PROJECT_PLAN.md 5.30. A cache entry lives an hour from its last use, and
writing one costs 40 to 80 times what reading it does. So shortly before the
hour is up, the front of a chat's last request is sent again with
`max_tokens: 0`: the API reads the cache, which renews it, and writes nothing.

Probed 2026-12-16: a ping at 52 minutes kept the entry alive at 75. One sent
after the entry had gone is billed as a full write, so a ping is never sent
late, and one that read nothing is the last.

A search tool given a place carries that place's date, ahead of everything else
in the request, so at its midnight the whole entry is unreadable (probed
2026-12-17: the same chat with a zone whose day had just turned read nothing and
wrote it all, and with one whose day had not read it all).

What is kept is the request up to the history breakpoint, in memory only. The
turn itself (the question, kept messages, recall, facts) sits after that and is
never kept.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo

# Measured from when the last request was sent. The job runs every minute, so
# a ping is due well before it is too late.
PING_AFTER = dt.timedelta(minutes=50)
TOO_LATE = dt.timedelta(minutes=58)

# Any words do: they come after both breakpoints.
_FILLER = {"role": "user", "content": [{"type": "text", "text": "."}]}
# Blocks that leave the history's cache alone. An image anywhere in a request
# gives its history an entry of its own, which no later text turn reads.
_PLAIN = frozenset({"text", "container_upload"})
# About this one turn, and outside the cached prefix.
_DROPPED = ("diagnostics", "container")


@dataclass
class Kept:
    """The front of a chat's last request, when it was last used, and pings since a reply."""

    params: dict[str, Any]
    used_at: dt.datetime
    pings: int = 0


@dataclass(frozen=True)
class Ping:
    """One ping that was answered, for the usage table."""

    chat_id: int
    model: str
    prompt_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    cost: float | None


def ping_params(params: dict[str, Any]) -> dict[str, Any] | None:
    """The request that renews what `params` cached, or None if a text turn could not read it."""
    turns = params["messages"]
    if any(block.get("type") not in _PLAIN for block in turns[-1]["content"]):
        return None
    kept = {key: value for key, value in params.items() if key not in _DROPPED}
    return {**kept, "messages": [*turns[:-1], _FILLER], "max_tokens": 0}


def day_turned(kept: Kept, now: dt.datetime) -> bool:
    """Whether the search tool's date has changed since the cache was last used.

    In the zone the request itself named. False with no zone or no search tool,
    neither measured: a ping then finds out, and is the last if it missed.
    """
    for tool in kept.params["tools"]:
        zone = (tool.get("user_location") or {}).get("timezone")
        if not zone:
            continue
        try:
            place = ZoneInfo(zone)
        except KeyError, ValueError, OSError:
            return False
        return kept.used_at.astimezone(place).date() != now.astimezone(place).date()
    return False


def due(kept: Kept, now: dt.datetime) -> bool:
    return PING_AFTER <= now - kept.used_at < TOO_LATE


def over(kept: Kept, now: dt.datetime, limit: int) -> bool:
    """Whether this one is finished with: pinged enough, or past saving."""
    return kept.pings >= limit or now - kept.used_at >= TOO_LATE
