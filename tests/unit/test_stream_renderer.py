"""Pacing edits into Telegram. Unthrottled, a stream is rate limited in a second."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from telegram.error import BadRequest, RetryAfter, TimedOut

from gptbot.core.formatting import TELEGRAM_MAX_MESSAGE
from gptbot.core.streaming import MAX_TELEGRAM_ATTEMPTS, MIN_EDIT_GROWTH, StreamRenderer


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class Telegram:
    """Records what would have been sent and edited.

    `sent`/`edited` hold only the text, matching every existing assertion
    here; `sent_as_html`/`edited_as_html` record the parse-mode flag
    alongside, parallel by index, for tests that care which mode was used.
    """

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.sent_as_html: list[bool] = []
        self.edited: list[tuple[int, str]] = []
        self.edited_as_html: list[bool] = []

    async def send(self, text: str, as_html: bool) -> int:
        self.sent.append(text)
        self.sent_as_html.append(as_html)
        return len(self.sent)

    async def edit(self, message_id: int, text: str, as_html: bool) -> None:
        self.edited.append((message_id, text))
        self.edited_as_html.append(as_html)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def telegram() -> Telegram:
    return Telegram()


def renderer(telegram: Telegram, clock: FakeClock, **kwargs: object) -> StreamRenderer:
    return StreamRenderer(telegram.send, telegram.edit, now=clock, **kwargs)  # type: ignore[arg-type]


async def test_first_fragment_is_sent_immediately(telegram: Telegram, clock: FakeClock) -> None:
    """Waiting would leave the user watching a typing indicator."""
    r = renderer(telegram, clock)
    await r.feed("Hello")
    assert telegram.sent == ["Hello"]


async def test_rapid_fragments_do_not_each_cause_an_edit(
    telegram: Telegram, clock: FakeClock
) -> None:
    """The acceptance criterion: a long answer must not trip Telegram's limit."""
    r = renderer(telegram, clock)
    for _ in range(200):
        await r.feed("token ")
        clock.advance(0.01)

    assert len(telegram.edited) <= 3


async def test_an_edit_happens_once_the_interval_passes(
    telegram: Telegram, clock: FakeClock
) -> None:
    r = renderer(telegram, clock)
    await r.feed("start")
    clock.advance(5)
    await r.feed("x" * (MIN_EDIT_GROWTH + 1))
    assert len(telegram.edited) == 1


async def test_tiny_growth_does_not_earn_an_edit(telegram: Telegram, clock: FakeClock) -> None:
    r = renderer(telegram, clock)
    await r.feed("start")
    clock.advance(60)
    await r.feed(".")
    assert telegram.edited == []


async def test_finish_flushes_whatever_is_pending(telegram: Telegram, clock: FakeClock) -> None:
    r = renderer(telegram, clock)
    await r.feed("start")
    await r.feed(" and the rest")
    await r.finish()
    assert telegram.edited[-1][1] == "start and the rest"


async def test_full_text_is_delivered_despite_throttling(
    telegram: Telegram, clock: FakeClock
) -> None:
    r = renderer(telegram, clock)
    for i in range(50):
        await r.feed(f"{i} ")
        clock.advance(0.01)
    await r.finish()

    expected = "".join(f"{i} " for i in range(50))
    assert telegram.edited[-1][1] == expected


async def test_overlong_answer_starts_a_second_message(
    telegram: Telegram, clock: FakeClock
) -> None:
    """Telegram caps a message at 4096 characters, so the stream must roll over."""
    r = renderer(telegram, clock, limit=100)
    await r.feed("x" * 250)
    await r.finish()

    assert len(telegram.sent) == 3
    assert r.messages == 3


async def test_no_content_sends_nothing(telegram: Telegram, clock: FakeClock) -> None:
    r = renderer(telegram, clock)
    await r.finish()
    assert telegram.sent == []
    assert not r.started


async def test_html_is_escaped_before_sending(telegram: Telegram, clock: FakeClock) -> None:
    """Unescaped model output makes Telegram reject the message outright."""
    r = renderer(telegram, clock)
    await r.feed("use <b> & <i>")
    await r.finish()
    assert "&lt;b&gt;" in telegram.sent[0]
    assert "&amp;" in telegram.sent[0]


async def test_identical_text_is_never_re_edited(telegram: Telegram, clock: FakeClock) -> None:
    """Telegram rejects an edit that changes nothing."""
    r = renderer(telegram, clock)
    await r.feed("stable")
    clock.advance(60)
    await r.finish()
    await r.finish()
    assert len(telegram.edited) <= 1


class TestTransientTelegramFailures:
    """One flaky call must not throw away an answer the model already produced.

    Observed live: a telegram TimedOut during a stream edit reached the
    handler's catch-all and replied "Something went wrong generating that
    reply" for a turn whose text was already in hand. The renderer is
    cumulative, so every commit carries the whole answer so far and a dropped
    intermediate edit costs nothing.
    """

    @staticmethod
    def _renderer(telegram: Telegram, clock: FakeClock, **kw: object) -> StreamRenderer:
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        renderer = StreamRenderer(
            telegram.send,
            telegram.edit,
            now=clock,
            render=lambda t: t,
            sleep=sleep,
            **kw,  # type: ignore[arg-type]
        )
        renderer.slept = slept  # type: ignore[attr-defined]
        return renderer

    async def test_a_dropped_edit_is_resent_by_the_next_commit(self, clock: FakeClock) -> None:
        telegram = Telegram()
        failures = {"left": MAX_TELEGRAM_ATTEMPTS}

        async def flaky_edit(message_id: int, text: str, as_html: bool) -> None:
            if failures["left"]:
                failures["left"] -= 1
                raise TimedOut("timed out")
            telegram.edited.append((message_id, text))

        renderer = self._renderer(telegram, clock)
        renderer._edit = flaky_edit  # type: ignore[assignment]

        await renderer.feed("first fragment of the answer")
        clock.advance(10)
        await renderer.feed("x" * MIN_EDIT_GROWTH)
        clock.advance(10)
        await renderer.finish()

        assert renderer.dropped_edits == 1
        # The text from the dropped edit is not lost: the next edit carries it.
        assert telegram.edited, "the retry should have landed something"
        assert "first fragment of the answer" in telegram.edited[-1][1]

    async def test_a_failed_first_send_still_raises(self, clock: FakeClock) -> None:
        """Nothing on screen means there is no later commit to carry the text."""
        telegram = Telegram()

        async def dead_send(text: str, as_html: bool) -> int:
            raise TimedOut("timed out")

        renderer = self._renderer(telegram, clock)
        renderer._send = dead_send  # type: ignore[assignment]

        with pytest.raises(TimedOut):
            await renderer.feed("hello")

    async def test_a_failed_final_commit_still_raises(self, clock: FakeClock) -> None:
        """The last edit is the one carrying the complete answer."""
        telegram = Telegram()
        renderer = self._renderer(telegram, clock)
        await renderer.feed("hello")

        async def dead_edit(message_id: int, text: str, as_html: bool) -> None:
            raise TimedOut("timed out")

        renderer._edit = dead_edit  # type: ignore[assignment]
        await renderer.feed(" and more text to force a change")

        with pytest.raises(TimedOut):
            await renderer.finish()

    async def test_an_unrelated_bad_request_is_never_swallowed(self, clock: FakeClock) -> None:
        """BadRequest subclasses NetworkError, so it is easy to catch by accident.

        A chat the bot was removed from, or a message that no longer exists to
        edit, fails identically on every retry and is not something a plain
        text retry can fix, so it must propagate, not be retried or hidden.
        """
        telegram = Telegram()
        renderer = self._renderer(telegram, clock)
        await renderer.feed("hello")

        calls = {"n": 0}

        async def rejecting_edit(message_id: int, text: str, as_html: bool) -> None:
            calls["n"] += 1
            raise BadRequest("chat not found")

        renderer._edit = rejecting_edit  # type: ignore[assignment]
        await renderer.feed(" and more text to force a change")

        # Tolerated or not, it propagates, and it is not retried.
        with pytest.raises(BadRequest):
            await renderer.finish()
        assert calls["n"] == 1

    async def test_retry_after_is_waited_out_for_the_time_given(self, clock: FakeClock) -> None:
        telegram = Telegram()
        renderer = self._renderer(telegram, clock)
        await renderer.feed("hello")

        attempts = {"n": 0}

        async def throttled_edit(message_id: int, text: str, as_html: bool) -> None:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RetryAfter(7)
            telegram.edited.append((message_id, text))

        renderer._edit = throttled_edit  # type: ignore[assignment]
        await renderer.feed(" and more text to force a change")
        await renderer.finish()

        assert 7.0 in renderer.slept  # type: ignore[attr-defined]
        assert telegram.edited, "it should land on the retry"


class TestHtmlRejectedFallsBackToPlainText:
    """The second half of the safety net (C): Telegram refusing a message's
    HTML must not lose it. `_call_telegram` still raises `BadRequest`
    immediately (no blind retry, per `TestTransientTelegramFailures`), but
    `_send_message`/`_edit_message` now catch the HTML-rejected case one
    level up and resend the same content as plain text.
    """

    @staticmethod
    def _renderer(telegram: Telegram, clock: FakeClock, **kw: object) -> StreamRenderer:
        return StreamRenderer(
            telegram.send, telegram.edit, now=clock, render=lambda t: f"<b>{t}</b>", **kw
        )  # type: ignore[arg-type]

    async def test_a_rejected_first_send_is_retried_as_plain_text(
        self, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import gptbot.core.streaming as streaming_module

        recorder = MagicMock()
        monkeypatch.setattr(streaming_module, "log", recorder)

        telegram = Telegram()
        calls = {"n": 0}
        real_send = telegram.send

        async def flaky_send(text: str, as_html: bool) -> int:
            calls["n"] += 1
            if as_html:
                raise BadRequest("Can't parse entities: unsupported tag")
            return await real_send(text, as_html)

        telegram.send = flaky_send  # type: ignore[method-assign]
        renderer = self._renderer(telegram, clock)

        await renderer.feed("hello")

        assert calls["n"] == 2
        assert telegram.sent == ["hello"]
        assert telegram.sent_as_html == [False]
        recorder.warning.assert_called_once()
        assert recorder.warning.call_args[0][0] == "html_rejected"

    async def test_a_rejected_edit_is_retried_as_plain_text(
        self, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import gptbot.core.streaming as streaming_module

        recorder = MagicMock()
        monkeypatch.setattr(streaming_module, "log", recorder)

        telegram = Telegram()
        renderer = self._renderer(telegram, clock)
        await renderer.feed("hello")

        async def flaky_edit(message_id: int, text: str, as_html: bool) -> None:
            if as_html:
                raise BadRequest("Message is too long")
            telegram.edited.append((message_id, text))
            telegram.edited_as_html.append(as_html)

        renderer._edit = flaky_edit  # type: ignore[assignment]
        clock.advance(60)
        await renderer.feed(" and more text to force a change")
        await renderer.finish()

        assert telegram.edited
        assert telegram.edited[-1][1] == "hello and more text to force a change"
        assert telegram.edited_as_html[-1] is False
        recorder.warning.assert_called_once()
        assert recorder.warning.call_args[0][0] == "html_rejected"

    async def test_a_send_rejected_on_both_attempts_still_raises(self, clock: FakeClock) -> None:
        """Plain text can still be too long in theory. No infinite retry loop."""
        telegram = Telegram()

        async def always_rejects(text: str, as_html: bool) -> int:
            raise BadRequest("Message is too long")

        telegram.send = always_rejects  # type: ignore[method-assign]
        renderer = self._renderer(telegram, clock)

        with pytest.raises(BadRequest):
            await renderer.feed("hello")


class TestRenderedLengthCap:
    """Freezing a message by *rendered*, not source, length (B, D).

    Before this, `feed` froze a message once the *source* text passed
    `_limit` (3900 by default) and sliced it raw at that index. Escaping can
    grow source text well past that (a run of '&' becomes '&amp;', 5x), and a
    raw slice ignores fences, so a source chunk under the old limit could
    still render past Telegram's 4096 cap, and a slice could land inside a
    ``` block. Measured 2026-09-22 on the non-streaming path (same
    conversion): a chunk under 3900 source characters rendered to 5625.
    """

    async def test_ampersand_heavy_stream_never_sends_over_the_limit(
        self, telegram: Telegram, clock: FakeClock
    ) -> None:
        r = renderer(telegram, clock)  # default limit and render (to_html)
        fragment = "a < b && c > d and x & y. "
        for _ in range(400):
            await r.feed(fragment)
            clock.advance(0.01)
        await r.finish()

        sent_and_edited = list(telegram.sent) + [text for _, text in telegram.edited]
        assert sent_and_edited, "expected at least one send"
        assert all(len(text) <= TELEGRAM_MAX_MESSAGE for text in sent_and_edited)

    async def test_a_fenced_block_straddling_the_limit_is_not_split_inside_it(
        self, telegram: Telegram, clock: FakeClock
    ) -> None:
        r = renderer(telegram, clock, limit=200)
        prefix = "word " * 33  # renders to ~165 characters: alone under the limit
        body = "print('long enough to straddle the boundary here')"
        fence = f"```\n{body}\n```"

        await r.feed(prefix)
        await r.feed(fence)
        await r.finish()

        sent_and_edited = list(telegram.sent) + [text for _, text in telegram.edited]
        assert any(f"<pre>{body}</pre>" in text for text in sent_and_edited)


class TestFoldOnFinish:
    """Phase 27: a long answer grows on screen, then its tail folds on the last edit."""

    ANSWER = "Opening line.\n\n" + "A sentence that keeps the tail long enough. " * 30
    FOOTER = "\n\nSources: [a.com](https://a.com)"
    TAG = "\n\nvia `p/m`"

    async def test_the_last_edit_folds_the_tail(self, telegram: Telegram, clock: FakeClock) -> None:
        r = renderer(telegram, clock)
        await r.feed(self.ANSWER)

        assert await r.finish(self.FOOTER, self.TAG, fold=True)
        final = telegram.edited[-1][1]
        assert final.startswith("Opening line.\n<blockquote expandable>")
        assert "Sources: <a" in final.split("</blockquote>")[0]
        assert final.endswith("</blockquote>\nvia <code>p/m</code>")
        assert telegram.edited_as_html[-1]

    async def test_a_fold_lands_even_when_its_source_is_already_on_screen(
        self, telegram: Telegram, clock: FakeClock
    ) -> None:
        """Nothing new to say is no reason to skip the fold: the quote is not on screen."""
        r = renderer(telegram, clock)
        await r.feed(self.ANSWER)

        assert await r.finish(fold=True)
        assert telegram.edited and "<blockquote expandable>" in telegram.edited[-1][1]

    async def test_without_fold_the_footer_and_tag_are_appended_as_before(
        self, telegram: Telegram, clock: FakeClock
    ) -> None:
        r = renderer(telegram, clock)
        await r.feed(self.ANSWER)

        assert not await r.finish(self.FOOTER, self.TAG)
        final = telegram.edited[-1][1]
        assert "<blockquote" not in final
        assert final.endswith("\n\nvia <code>p/m</code>")

    async def test_a_short_answer_is_finished_without_a_needless_edit(
        self, telegram: Telegram, clock: FakeClock
    ) -> None:
        """Ineligible and already on screen: an identical edit would be refused."""
        r = renderer(telegram, clock)
        await r.feed("Short and done.")

        assert not await r.finish(fold=True)
        assert telegram.sent == ["Short and done."]
        assert telegram.edited == []

    async def test_an_answer_split_over_messages_never_folds(
        self, telegram: Telegram, clock: FakeClock
    ) -> None:
        """The fold would hold only the last message's part of the answer.

        The folder here folds anything, so only the renderer's own guard can
        keep it out: the real one would refuse the short last part by itself.
        """
        r = renderer(telegram, clock, limit=400, fold=lambda answer, footer, tag: "FOLDED")
        await r.feed(self.ANSWER)
        assert r.messages > 1

        assert not await r.finish(self.FOOTER, self.TAG, fold=True)
        everything = telegram.sent + [text for _, text in telegram.edited]
        assert not any("FOLDED" in text for text in everything)

    async def test_a_refused_fold_falls_back_to_the_whole_text(
        self, telegram: Telegram, clock: FakeClock
    ) -> None:
        r = renderer(telegram, clock)
        await r.feed(self.ANSWER)

        async def edit(message_id: int, text: str, as_html: bool) -> None:
            if as_html and "<blockquote expandable>" in text:
                raise BadRequest("Can't parse entities: unsupported tag")
            await telegram.edit(message_id, text, as_html)

        r._edit = edit
        # Delivered whole, but not folded, so not reported as a fold.
        assert not await r.finish(self.FOOTER, self.TAG, fold=True)
        assert telegram.edited[-1] == (1, self.ANSWER + self.FOOTER + self.TAG)
        assert telegram.edited_as_html[-1] is False
