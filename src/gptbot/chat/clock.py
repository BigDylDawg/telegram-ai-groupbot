"""Timezones by name: what a chat or the deployment may say, and how it is read.

Only IANA names, as zoneinfo knows them, matched without regard to case so
`/timezone europe/london` works. Abbreviations such as CST are not accepted:
several zones share each one, and a reminder read in the wrong one fires an
hour or more out.
"""

from __future__ import annotations

from functools import cache
from zoneinfo import ZoneInfo, available_timezones


@cache
def _names() -> dict[str, str]:
    """Every zone name, keyed by its lower case. Read once: the list is long."""
    names = {name.lower(): name for name in available_timezones()}
    names["utc"] = "UTC"
    return names


def resolve(name: str) -> str | None:
    """The canonical spelling of a zone name, or None if there is no such zone."""
    canonical = _names().get(name.strip().lower())
    if canonical is None:
        return None
    try:
        ZoneInfo(canonical)
    except ValueError, KeyError, OSError:
        return None
    return canonical
