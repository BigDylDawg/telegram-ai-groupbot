"""Counting the group messages the bot is not addressed in.

Counts only, with no text and no user ID, so this stays inside "store only
messages addressed to the bot". It exists to measure how often a group goes
quiet (PROJECT_PLAN.md 5.6, Phase 11), because that is what an unprompted
reply would be checked on, and so what one would cost.

A lull is at least LULL_MIN_MESSAGES messages since the last lull, followed by
LULL_QUIET with no other. The count carries across a short pause: three
messages, a gap, three more and a gap is one lull, as it would be one check.
Timed on `message.date`, never the local clock. Updates are handled one at a
time, so a slow reply queues the messages behind it and they reach this in a
burst long after they were sent.

Held in memory and flushed to the `chat_traffic` table by a job. A restart
loses at most one chat's run in progress, and Telegram never delivers what was
sent while the bot was down, so that is never counted either.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from gptbot.log import get_logger

log = get_logger(__name__)

LULL_MIN_MESSAGES = 5
LULL_QUIET = dt.timedelta(seconds=90)

# The flush job closes a quiet run on the wall clock, which messages still
# queued behind a slow reply could fool. Waiting this long past the quiet
# period makes that need a reply slower than the chain allows.
CLOSE_MARGIN = dt.timedelta(minutes=5)


@dataclass
class Counts:
    messages: int = 0
    characters: int = 0
    lulls: int = 0

    def add(self, other: Counts) -> None:
        self.messages += other.messages
        self.characters += other.characters
        self.lulls += other.lulls


@dataclass
class _Run:
    """One chat's messages since its last lull."""

    since_lull: int = 0
    last: dt.datetime | None = None


class TrafficCounter:
    """Per chat, per UTC day: messages, characters, and lulls."""

    def __init__(
        self, *, min_messages: int = LULL_MIN_MESSAGES, quiet: dt.timedelta = LULL_QUIET
    ) -> None:
        self._min_messages = min_messages
        self._quiet = quiet
        self._runs: dict[int, _Run] = {}
        self._pending: dict[tuple[int, dt.date], Counts] = {}

    def count(self, chat_id: int, characters: int, at: dt.datetime) -> None:
        """One message, sent at `at`, which must be timezone aware."""
        at = at.astimezone(dt.UTC)
        run = self._runs.setdefault(chat_id, _Run())
        self._close_if_quiet(chat_id, run, at)
        run.since_lull += 1
        run.last = at if run.last is None else max(run.last, at)
        counts = self._counts(chat_id, at.date())
        counts.messages += 1
        counts.characters += characters

    def close_quiet(self, now: dt.datetime, *, margin: dt.timedelta = CLOSE_MARGIN) -> None:
        """Count the lulls that have ended with nothing after them.

        Otherwise a lull would only be counted when the next message showed the
        gap, which after the evening's last message could be the next morning,
        or never across a restart. `margin` is zero only at shutdown.
        """
        for chat_id, run in list(self._runs.items()):
            if run.last is not None and now - run.last >= self._quiet + margin:
                self._close_if_quiet(chat_id, run, now)
                if run.since_lull == 0:
                    # Nothing carries forward, so the state can go.
                    del self._runs[chat_id]

    def move(self, old: int, new: int) -> None:
        """Count what is pending for chat `old` as chat `new`'s (PROJECT_PLAN.md 5.19).

        For a group that became a supergroup: its rows move to the new ID, and
        counts still in memory would otherwise be written under the old one.
        """
        if (run := self._runs.pop(old, None)) is not None:
            self._runs.setdefault(new, run)
        for chat_id, day in [key for key in self._pending if key[0] == old]:
            self._counts(new, day).add(self._pending.pop((chat_id, day)))

    def drain(self) -> dict[tuple[int, dt.date], Counts]:
        """Everything counted since the last drain, keyed by (chat, UTC day)."""
        drained, self._pending = self._pending, {}
        return drained

    def restore(self, drained: dict[tuple[int, dt.date], Counts]) -> None:
        """Put back counts that could not be written, so the next flush retries them."""
        for (chat_id, day), counts in drained.items():
            self._counts(chat_id, day).add(counts)

    def _counts(self, chat_id: int, day: dt.date) -> Counts:
        return self._pending.setdefault((chat_id, day), Counts())

    def _close_if_quiet(self, chat_id: int, run: _Run, at: dt.datetime) -> None:
        if run.last is None or at - run.last < self._quiet:
            return
        if run.since_lull >= self._min_messages:
            # On the day the quiet began to count, not the day it was noticed.
            ended = run.last + self._quiet
            self._counts(chat_id, ended.date()).lulls += 1
            run.since_lull = 0
            log.debug("lull_counted", chat_id=chat_id)
