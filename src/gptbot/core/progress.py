"""Saying what a slow reply is doing while it has nothing to show (Phase 47).

PROJECT_PLAN.md 5.34, PROGRESS_LINES. "typing" looks the same at five seconds
and at five minutes, and a reply that runs code can take that long. So once a
stream has been silent for QUIET_SECONDS while a tool is known to be running, a
line says which: in a message the answer then takes over by editing it, or
under the text already on screen. One message either way, so slow mode is never
met. The line is the bot's: never stored, and gone when text arrives.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from typing import Final

from gptbot.llm.stream import Work, Working

# Half of Claude's first words arrive within 4.7 seconds and three quarters
# within 7.4 (129 logged streams, 2026-12-17), so most replies never show one.
QUIET_SECONDS = 6.0
# Between two lines. Three searches start in one breath, and an edit each would
# spend the edits the answer is about to need.
MIN_LINE_INTERVAL = 3.0

LABELS: dict[Work, str] = {
    "code": "Running code",
    "search": "Searching the web",
    "read": "Reading the page",
    "think": "Thinking hard",
    "history": "Looking back through the chat",
}


class Pause:
    """Yielded by `with_pauses` when a stream has gone quiet."""


PAUSE: Final = Pause()


class Progress:
    """Which tool is running, how many times in a row, and when to say so."""

    def __init__(self, now: Callable[[], float] = time.monotonic) -> None:
        self._now = now
        self._kind: Work | None = None
        self._step = 0
        self._quiet = False
        self._shown: str | None = None
        self._shown_at = float("-inf")

    def started(self, kind: Work) -> None:
        self._step = self._step + 1 if kind == self._kind else 1
        self._kind = kind

    def paused(self) -> None:
        """The stream has been silent long enough for a line."""
        self._quiet = True

    def answered(self) -> None:
        """Something reached the chat: whatever ran is over, and the wait starts again."""
        self._kind, self._quiet, self._shown = None, False, None

    def due(self) -> str | None:
        """The line to show now, None when there is nothing new to say.

        One held back for being too soon after the last is due at the next
        pause, which `with_pauses` gives once the burst is over.
        """
        if self._kind is None or not self._quiet:
            return None
        step = f" (step {self._step})" if self._step > 1 else ""
        line = f"{LABELS[self._kind]}{step}..."
        if line == self._shown or self._now() - self._shown_at < MIN_LINE_INTERVAL:
            return None
        self._shown, self._shown_at = line, self._now()
        return line


async def with_pauses[T](events: AsyncIterator[T], quiet: float) -> AsyncGenerator[T | Pause]:
    """`events`, with PAUSE once the chat has seen nothing new for `quiet` seconds.

    A tool starting shows nobody anything, so it does not start the wait again:
    a reply of many short steps would otherwise never pause. After a PAUSE it
    does, so that one more follows the last step of a burst.

    One task reads the whole stream, rather than one per event: a stream holds
    timeouts and connections open between events, which must be closed by the
    task that opened them. Close this to cancel it. What the stream raises is
    raised here, in its place.
    """
    waiting: asyncio.Queue[T | BaseException | None] = asyncio.Queue()

    async def read() -> None:
        try:
            async for event in events:
                waiting.put_nowait(event)
        except BaseException as exc:
            # A cancellation too, or whoever is waiting would wait for ever.
            waiting.put_nowait(exc)
            if not isinstance(exc, Exception):
                raise
        else:
            waiting.put_nowait(None)

    reader = asyncio.create_task(read())
    deadline: float | None = time.monotonic() + quiet
    try:
        while True:
            left = None if deadline is None else max(deadline - time.monotonic(), 0)
            try:
                event = await asyncio.wait_for(waiting.get(), left)
            except TimeoutError:
                deadline = None
                yield PAUSE
                continue
            if event is None:
                return
            if isinstance(event, BaseException):
                raise event
            if deadline is None or not isinstance(event, Working):
                deadline = time.monotonic() + quiet
            yield event
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
