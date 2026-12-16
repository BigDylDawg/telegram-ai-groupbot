"""Keeping Telegram's typing indicator on while a reply is being produced.

A chat action shows for about five seconds, or until the bot sends a message.
Until 2026-09-15 the handler sent one at the start of a turn and no more, which
went dark long before a slow turn ended: the first searched replies measured 35
and 65 seconds from message to reply, and for all but the first five of those
the chat showed nothing at all.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from telegram.error import TelegramError

from gptbot.log import get_logger

log = get_logger(__name__)

# Telegram shows an action for about five seconds. Refreshing a little inside
# that keeps it continuous despite the round trip; at five exactly it flickers.
REFRESH_SECONDS = 4.5

SendAction = Callable[[], Awaitable[object]]
Sleeper = Callable[[float], Awaitable[None]]


class TypingIndicator:
    """Sends a chat action at once, and again every few seconds until stopped.

    An async context manager around everything the bot does to answer.
    `stop()` ends it early, and the handler calls it just before the first
    message of the reply goes out: sending a message clears the indicator by
    itself, and an action sent after that would show "typing" under a reply
    that is already arriving, lingering for seconds after its last word.

    A failed send is logged and ignored. Not being able to say the bot is
    typing is no reason to fail the reply it is typing.

    The first action is sent by the refresh task too, not awaited on entry:
    it usually opens a cold connection (about 380 ms measured from the host,
    2026-12-02), and the turn has its own work to do meanwhile.
    """

    def __init__(
        self,
        send_action: SendAction,
        *,
        interval: float | None = None,
        sleep: Sleeper = asyncio.sleep,
    ) -> None:
        self._send_action = send_action
        # Read when constructed rather than bound as a default, so a test can
        # shorten the cadence without waiting out real seconds.
        self._interval = REFRESH_SECONDS if interval is None else interval
        self._sleep = sleep
        self._task: asyncio.Task[None] | None = None
        self.sent = 0
        self.failed = 0

    async def __aenter__(self) -> TypingIndicator:
        self._task = asyncio.create_task(self._keep_alive())
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    @property
    def running(self) -> bool:
        return self._task is not None

    async def stop(self) -> None:
        """End the refreshes. Safe to call more than once."""
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        # gather rather than awaiting the task directly: a cancelled task
        # raises CancelledError when awaited, and suppressing that here would
        # also suppress a cancellation aimed at whoever called stop().
        [outcome] = await asyncio.gather(task, return_exceptions=True)
        if isinstance(outcome, Exception):
            log.warning("typing_indicator_failed", error=str(outcome)[:200])

    async def _keep_alive(self) -> None:
        while True:
            await self._send_once()
            await self._sleep(self._interval)

    async def _send_once(self) -> None:
        try:
            await self._send_action()
        except TelegramError as exc:
            self.failed += 1
            log.debug("typing_action_failed", error=str(exc)[:200])
            return
        self.sent += 1
