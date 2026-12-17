"""Rendering a growing answer into Telegram messages.

Telegram rate limits edits per chat, and an unthrottled stream would issue one
edit per token and be throttled within a second. So edits are paced, and the
text only actually goes out when it has changed enough to be worth an edit.

The other constraint is the 4096 character limit. A long answer cannot live in
one message, so once the current message is full the renderer freezes it and
starts a new one, and the stream continues into that.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from html import escape

from telegram.error import BadRequest, NetworkError, RetryAfter, TelegramError

from gptbot.core.formatting import MAX_RENDER_EXPANSION, TELEGRAM_MAX_MESSAGE, split_for_render
from gptbot.core.markdown import fold_html, to_html
from gptbot.core.reply import html_rejected, retry_seconds
from gptbot.log import get_logger

log = get_logger(__name__)

# Telegram tolerates roughly one edit per second per chat. This leaves headroom,
# because a throttled bot is worse than a slightly less smooth one.
MIN_EDIT_INTERVAL = 1.2

# Below this many new characters an edit is not worth spending: the reader
# cannot see the difference and it burns the rate limit budget.
MIN_EDIT_GROWTH = 24

# A live answer arrives as roughly 130 fragments, so there are many chances for
# one Telegram call to time out. Unguarded, a single one of them threw away a
# finished answer and replied "something went wrong".
MAX_TELEGRAM_ATTEMPTS = 3
TELEGRAM_BACKOFF = 0.5

# `send`/`edit` take the rendered (or, on the HTML-rejected fallback, source)
# text and whether to send it at HTML parse mode. False means plain text: no
# parse_mode, sent verbatim.
Sender = Callable[[str, bool], Awaitable[int]]
Editor = Callable[[int, str, bool], Awaitable[None]]
# (answer, footer, tag) in source markdown to one folded message's HTML, or
# None where the answer must not fold. `core/markdown.py::fold_html`.
Folder = Callable[[str, str, str], str | None]


# Where a sentence or a line ends, with any closing quote, bracket or markup.
_SENTENCE_END = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]*_`]*(?=\s|$)|\n")
_OPENING_MARKUP = "*_#>-\u2022`~|\"'\u201c\u2018([ \t"
_FENCE = "```"


def taken_over(before: str, after: str) -> tuple[int, str]:
    """How a reply another model carries on should join: characters to drop, and what goes between.

    The first model stops anywhere, mid-word included, and the next is given
    its text and either continues it or starts a sentence of its own. Joined as
    they were, the two ran together mid-word. So when `after` opens like a new
    sentence, `before` is cut back to its last finished one and a paragraph
    starts; when it carries on in small letters, after a space, or inside a code
    block, the two join as they are.
    """
    if not before.strip() or before[-1].isspace() or after[:1].isspace():
        return 0, ""
    if not after.lstrip(_OPENING_MARKUP)[:1].isupper() or before.count(_FENCE) % 2:
        return 0, ""
    ends = [found.end() for found in _SENTENCE_END.finditer(before)]
    kept = before[: ends[-1]].rstrip() if ends else ""
    return len(before) - len(kept), "\n\n" if kept else ""


class StreamRenderer:
    """Accumulates deltas and paces them into sent and edited messages."""

    def __init__(
        self,
        send: Sender,
        edit: Editor,
        *,
        limit: int = TELEGRAM_MAX_MESSAGE,
        min_interval: float = MIN_EDIT_INTERVAL,
        now: Callable[[], float] = time.monotonic,
        render: Callable[[str], str] = to_html,
        fold: Folder = fold_html,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._send = send
        self._edit = edit
        self._limit = limit
        self._min_interval = min_interval
        self._now = now
        # Injected so tests do not spend real seconds backing off.
        self._sleep = sleep
        # Applied on every flush. The converter only ever emits balanced tags,
        # so a partial answer mid-construct still renders as valid HTML.
        self._render = render
        self._fold = fold

        self._message_id: int | None = None
        self._current = ""
        self._rendered = ""
        self._last_edit_at = 0.0
        self.edits = 0
        self.messages = 0
        # Intermediate edits that never landed. Not an error: the next commit
        # carries the same text. Counted so a flaky link is visible instead of
        # silently making the answer arrive in jumps.
        self.dropped_edits = 0
        # Whether the latest send or edit went out as plain text because
        # Telegram refused its HTML. Read by `finish`, so a refused fold is
        # never reported as folded.
        self._went_plain = False
        # Every message the stream sent, in order (Phase 40f): a long answer
        # becomes one rich message by editing the first and deleting the rest.
        self._message_ids: list[int] = []
        # Phase 47. The message holding a progress line and no answer yet, which
        # the first text takes over.
        self._status_id: int | None = None
        # Whether a line is under the text now on screen.
        self._lined = False

    @property
    def started(self) -> bool:
        """Whether any of the answer is on screen. A progress line is not."""
        return self._message_id is not None

    async def show_status(self, line: str, send: Callable[[str], Awaitable[int | None]]) -> bool:
        """Put `line` on screen until the next text: under it, or in a message of its own.

        `send` posts the message, None where it could not. Never raises and
        never retries: a line about waiting is not worth making anyone wait.
        True if it is on screen.
        """
        shown = f"<i>{escape(line)}</i>"
        target = self._message_id or self._status_id
        if target is None:
            self._status_id = await send(shown)
            return self._status_id is not None
        if self._message_id is not None:
            shown = f"{self._render(self._current)}\n\n{shown}"
            if len(shown) > self._limit:
                return False
        try:
            await self._edit(target, shown, True)
        except TelegramError as exc:
            log.debug("status_edit_failed", error=str(exc)[:200])
            return False
        if self._message_id is not None:
            # What is on screen is no longer the text alone, so the last edit
            # goes out even when nothing follows the line.
            self._rendered = ""
            self._last_edit_at = self._now()
            self._lined = True
        return True

    async def flush(self) -> None:
        """Show text held back by the pacing, when nothing is about to follow it.

        Or a sentence stops half way for as long as the tool after it runs. Not
        while a line is under the text, which is all on screen already.
        """
        if self.started and not self._lined and self._current:
            await self._commit(self._current, final=False)

    def drop_status(self) -> int | None:
        """The progress message no answer took over, now the caller's to delete."""
        dropped, self._status_id = self._status_id, None
        return dropped

    @property
    def message_id(self) -> int | None:
        """The message the stream is writing into now: the last, once finished."""
        return self._message_id

    @property
    def message_ids(self) -> tuple[int, ...]:
        """Every message the stream sent, first to last."""
        return tuple(self._message_ids)

    async def feed(self, text: str) -> None:
        """Add a fragment, flushing if enough time and text have accumulated."""
        self._current += text

        if self._maybe_over_limit():
            # The current message is full by rendered length, not raw source
            # length: escaping alone can grow text 5x (see MAX_RENDER_EXPANSION),
            # so a source chunk under the old CHUNK_LIMIT could still render
            # past Telegram's 4096 cap. `split_for_render` applies the same
            # paragraph/sentence/fence-safe boundary rules `_best_split` uses
            # for the non-streaming path, rather than a raw slice at `_limit`,
            # so a fenced block does not get cut mid-block just because the
            # stream happened to fill up inside it.
            chunks = split_for_render(self._current, self._render, self._limit)
            for source_chunk, _rendered_chunk in chunks[:-1]:
                await self._commit(source_chunk, final=True)
                self._message_id = None
                self._rendered = ""
            self._current = chunks[-1][0]

        if self._should_flush():
            await self._commit(self._current, final=False)

    def take_back(self, count: int) -> int:
        """Drop up to `count` trailing characters from the message being written.

        Returns how many went. Only what the current message holds: one
        already finished is not rewritten. The next flush shows the rest.
        """
        count = min(count, len(self._current))
        if count:
            self._current = self._current[:-count]
        return count

    def _maybe_over_limit(self) -> bool:
        """Cheap gate before the expensive rendered-length check.

        `feed` runs roughly 130 times per answer, so rendering the whole
        accumulated text on every call to check its length would be wasted
        work for most of the stream: escape() is the only unbounded-ratio
        transform `to_html` applies (a run of '&' grows 5x), so below
        `_limit // MAX_RENDER_EXPANSION` source characters the rendered form
        cannot possibly exceed `_limit`, and rendering can be skipped. This
        is an upper bound on growth only, never a lower one: rendering can
        also shrink text (see MAX_RENDER_EXPANSION's docstring), so this
        cannot skip the render call the other way, based on the current text
        already being "long enough" in source terms.
        """
        if len(self._current) <= self._limit // MAX_RENDER_EXPANSION:
            return False
        return len(self._render(self._current)) > self._limit

    async def finish(self, footer: str = "", tag: str = "", *, fold: bool = False) -> bool:
        """Send whatever is left with the footer and the tag, ignoring the throttle.

        With `fold` (Phase 27), an answer that is all in one message is
        folded on this last edit: it grows on screen as usual and then its
        tail, with `footer`, closes into a collapsed quote, `tag` under it.
        Only the last edit, because a fold needs the whole answer to choose
        where, and only one message, because the fold has to hold all of it.
        Otherwise `footer` and `tag` are fed like any text. True only if the
        folded HTML was delivered: a fold Telegram refused went out as the
        whole text, plain, and is not one.
        """
        if fold and self.messages == 1 and self._message_id is not None:
            folded = self._fold(self._current, footer, tag)
            if folded is not None:
                # The whole text is the plain fallback, should the HTML be refused.
                self._went_plain = False
                await self._commit(self._current + footer + tag, final=True, rendered=folded)
                return not self._went_plain
        if footer:
            await self.feed(footer)
        if tag:
            await self.feed(tag)
        if self._current:
            await self._commit(self._current, final=True)
        return False

    async def _commit(self, text: str, *, final: bool, rendered: str | None = None) -> None:
        if rendered is None:
            if text == self._rendered:
                # Telegram rejects an edit that changes nothing. A fold passes
                # its own HTML and skips this: its quote is never on screen
                # yet, though its source may already be.
                return
            rendered = self._render(text)
        if self._message_id is None:
            # Nothing is on screen yet, so this one has to land: dropping it
            # would leave the user with silence and no reply at all.
            self._message_id = await self._take_over_status(rendered, text)
            if self._message_id is None:
                self._message_id = await self._send_message(rendered, text)
            self._message_ids.append(self._message_id)
            self.messages += 1
        elif await self._edit_message(self._message_id, rendered, text, tolerate=not final):
            self.edits += 1
        else:
            # The edit never landed. `_rendered` deliberately stays where it
            # was, so the next commit sends this same text again; the renderer
            # is cumulative, so nothing is lost by skipping one. The timestamp
            # still moves, so the pacing does not retry instantly.
            self.dropped_edits += 1
            self._last_edit_at = self._now()
            return

        self._rendered = text
        self._last_edit_at = self._now()
        self._lined = False

    async def _take_over_status(self, rendered: str, source: str) -> int | None:
        """The progress message, turned into the answer's first. None without one, or if refused."""
        status = self._status_id
        if status is None:
            return None
        try:
            await self._edit_message(status, rendered, source, tolerate=False)
        except BadRequest as exc:
            # Deleted by somebody, most likely: the answer is sent instead, and
            # the message is left for drop_status in case it is still there.
            log.info("status_gone", error=str(exc)[:200])
            return None
        self._status_id = None
        return status

    async def _send_message(self, rendered: str, source: str) -> int:
        message_id = 0

        async def call() -> None:
            nonlocal message_id
            message_id = await self._send(rendered, True)

        try:
            await self._call_telegram(call, tolerate=False, event="stream_send_failed")
        except BadRequest as exc:
            if not html_rejected(exc):
                raise
            log.warning("html_rejected", stage="stream_send", error=str(exc)[:200])
            self._went_plain = True

            async def plain_call() -> None:
                nonlocal message_id
                message_id = await self._send(source, False)

            await self._call_telegram(plain_call, tolerate=False, event="stream_send_failed")
        return message_id

    async def _edit_message(
        self, message_id: int, rendered: str, source: str, *, tolerate: bool
    ) -> bool:
        async def call() -> None:
            await self._edit(message_id, rendered, True)

        try:
            return await self._call_telegram(call, tolerate=tolerate, event="stream_edit_failed")
        except BadRequest as exc:
            if not html_rejected(exc):
                raise
            log.warning("html_rejected", stage="stream_edit", error=str(exc)[:200])
            self._went_plain = True

            async def plain_call() -> None:
                await self._edit(message_id, source, False)

            return await self._call_telegram(
                plain_call, tolerate=tolerate, event="stream_edit_failed"
            )

    async def _call_telegram(
        self,
        call: Callable[[], Awaitable[None]],
        *,
        tolerate: bool,
        event: str,
    ) -> bool:
        """One Telegram call, retried past the transient faults.

        Returns False only when `tolerate` is set and every attempt failed,
        which is the caller's signal that the text has not been delivered.
        """
        last: TelegramError | None = None
        for attempt in range(MAX_TELEGRAM_ATTEMPTS):
            try:
                await call()
                return True
            except BadRequest:
                # Note the hierarchy: BadRequest subclasses NetworkError, so it
                # has to be caught first or the clause below would swallow it.
                # Never retried here: it fails identically every attempt, HTML
                # or not. `_send_message`/`_edit_message` decide whether it is
                # the HTML being refused, which they rescue with a plain-text
                # retry, or something else, which propagates from there.
                raise
            except RetryAfter as exc:
                # Telegram's own flood control, and it says exactly how long.
                last = exc
                await self._sleep(retry_seconds(exc))
            except NetworkError as exc:
                last = exc
                if attempt + 1 < MAX_TELEGRAM_ATTEMPTS:
                    await self._sleep(TELEGRAM_BACKOFF * (attempt + 1))

        log.info(event, attempts=MAX_TELEGRAM_ATTEMPTS, error=str(last)[:200], tolerated=tolerate)
        if tolerate:
            return False
        assert last is not None
        raise last

    def _should_flush(self) -> bool:
        if not self._current:
            return False
        if self._message_id is None:
            # Nothing on screen yet, so the first fragment goes out at once:
            # waiting would leave the user staring at a typing indicator.
            return True
        if abs(len(self._current) - len(self._rendered)) < MIN_EDIT_GROWTH:
            return False
        return self._now() - self._last_edit_at >= self._min_interval
