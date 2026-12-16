"""Telling an exhausted quota apart from a busy pool.

OpenRouter returns the same 429 and the same "Rate limit exceeded" text for a
per-minute limit and for the free-tier daily cap, so the message cannot be
matched on. The reset horizon in X-RateLimit-Reset is the only signal, and
everything here turns on it.
"""

from __future__ import annotations

import json
import time

import httpx
import pytest
import respx

from gptbot.llm.chain import PRIMARY_ATTEMPTS, QUOTA_WALL_SECONDS, ModelChain
from gptbot.llm.client import BASE_URL, OpenRouterClient
from gptbot.llm.errors import LLMQuotaExhausted, LLMRateLimited, LLMUnavailable
from gptbot.llm.stream import ContentDelta

ENDPOINT = f"{BASE_URL}/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]
CHAIN = ["p/primary", "f/one", "f/two"]

FOUR_HOURS = 4 * 3600


def throttled(reset: str | None = None) -> httpx.Response:
    """A 429 exactly as OpenRouter sends it, optionally with the reset header."""
    headers = {"x-ratelimit-reset": reset} if reset is not None else {}
    return httpx.Response(
        429,
        json={
            "error": {
                "code": 429,
                "message": "Rate limit exceeded",
                "metadata": {"error_type": "rate_limit_exceeded"},
            }
        },
        headers=headers,
    )


class Recorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
def sleeper() -> Recorder:
    return Recorder()


def make_chain(sleeper: Recorder) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=CHAIN,
        max_tokens=2048,
        sleep=sleeper,
    )


class TestResetHeaderParsing:
    """The header's format is undocumented, so all three seen forms are read."""

    @respx.mock
    async def test_milliseconds_since_the_epoch(self) -> None:
        reset = str(int((time.time() + FOUR_HOURS) * 1000))
        respx.post(ENDPOINT).mock(return_value=throttled(reset))
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMRateLimited) as caught:
            await client.complete(["p/primary"], MESSAGES, max_tokens=800)

        assert caught.value.resets_in == pytest.approx(FOUR_HOURS, abs=5)

    @respx.mock
    async def test_seconds_since_the_epoch(self) -> None:
        respx.post(ENDPOINT).mock(return_value=throttled(str(int(time.time() + FOUR_HOURS))))
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMRateLimited) as caught:
            await client.complete(["p/primary"], MESSAGES, max_tokens=800)

        assert caught.value.resets_in == pytest.approx(FOUR_HOURS, abs=5)

    @respx.mock
    async def test_a_plain_delta(self) -> None:
        respx.post(ENDPOINT).mock(return_value=throttled("42"))
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMRateLimited) as caught:
            await client.complete(["p/primary"], MESSAGES, max_tokens=800)

        assert caught.value.resets_in == pytest.approx(42)

    @respx.mock
    async def test_a_reset_in_the_past_is_not_negative(self) -> None:
        respx.post(ENDPOINT).mock(return_value=throttled(str(int(time.time() - 600))))
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMRateLimited) as caught:
            await client.complete(["p/primary"], MESSAGES, max_tokens=800)

        assert caught.value.resets_in == 0.0

    @respx.mock
    async def test_no_header_means_unknown(self) -> None:
        """A provider-side limit carries no OpenRouter headers at all."""
        respx.post(ENDPOINT).mock(return_value=throttled())
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMRateLimited) as caught:
            await client.complete(["p/primary"], MESSAGES, max_tokens=800)

        assert caught.value.resets_in is None


class TestPolicy:
    @respx.mock
    async def test_a_wall_is_not_slept_through(self, sleeper: Recorder) -> None:
        """The whole point: four hours of backoff would hold the handler open."""
        respx.post(ENDPOINT).mock(return_value=throttled(str(FOUR_HOURS)))

        with pytest.raises(LLMQuotaExhausted):
            await make_chain(sleeper).complete(MESSAGES)

        assert sleeper.delays == []

    @respx.mock
    async def test_congestion_is_still_retried(self, sleeper: Recorder) -> None:
        """A short reset is the pool being busy, which is what backoff is for."""
        respx.post(ENDPOINT).mock(return_value=throttled(str(QUOTA_WALL_SECONDS - 1)))

        with pytest.raises(LLMUnavailable):
            await make_chain(sleeper).complete(MESSAGES)

        assert sleeper.delays, "a brief limit should still be waited out"

    @respx.mock
    async def test_the_rest_of_the_chain_is_still_tried(self, sleeper: Recorder) -> None:
        """A quota on the primary says nothing about a different model's quota."""
        route = respx.post(ENDPOINT)
        route.side_effect = [
            throttled(str(FOUR_HOURS)),
            httpx.Response(
                200,
                json={
                    "model": "f/one",
                    "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            ),
        ]

        completion = await make_chain(sleeper).complete(MESSAGES)

        assert completion.text == "hello"
        assert completion.model == "f/one"

    @respx.mock
    async def test_the_reset_time_reaches_the_caller(self, sleeper: Recorder) -> None:
        """So the user can be told when to come back, not just that it failed."""
        respx.post(ENDPOINT).mock(return_value=throttled(str(FOUR_HOURS)))

        with pytest.raises(LLMQuotaExhausted) as caught:
            await make_chain(sleeper).complete(MESSAGES)

        assert caught.value.resets_in == pytest.approx(FOUR_HOURS, abs=5)

    @respx.mock
    async def test_streaming_stops_at_the_wall_too(self, sleeper: Recorder) -> None:
        respx.post(ENDPOINT).mock(return_value=throttled(str(FOUR_HOURS)))
        chain = make_chain(sleeper)

        with pytest.raises(LLMQuotaExhausted):
            [e async for e in chain.stream(MESSAGES) if isinstance(e, ContentDelta)]

        assert sleeper.delays == []

    @respx.mock
    async def test_streaming_does_not_spend_a_second_primary_attempt(
        self, sleeper: Recorder
    ) -> None:
        """Once the primary's quota is gone, asking it again only proves it."""
        route = respx.post(ENDPOINT).mock(return_value=throttled(str(FOUR_HOURS)))
        chain = make_chain(sleeper)

        with pytest.raises(LLMQuotaExhausted):
            [e async for e in chain.stream(MESSAGES) if isinstance(e, ContentDelta)]

        # One primary attempt, then one per fallback batch: never two primaries.
        assert route.call_count == 2


LONG_CHAIN = ["p/primary", "f/1", "f/2", "f/3", "f/4"]


def _sse(text: str) -> httpx.Response:
    frames = [
        'data: {"model":"p/primary","choices":[{"delta":{"content":"' + text + '"}}]}',
        'data: {"model":"p/primary","choices":[{"delta":{},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]
    return httpx.Response(
        200,
        text="".join(f"{f}\n\n" for f in frames),
        headers={"content-type": "text/event-stream"},
    )


def _long_chain(sleeper: Recorder) -> ModelChain:
    """Five models, so chain[1:] batches into two: one to wall, one to skip."""
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=LONG_CHAIN,
        max_tokens=2048,
        sleep=sleeper,
    )


class TestAWalledFallbackIsNotAWalledBot:
    """The primary is a cloaked listing and draws on no daily free-model
    budget. Every fallback entry draws on the same one, and it runs out.

    Observed live: a turn replied "I have used up my quota for now, try again
    in about 21 hours" while the primary answered a different message ten
    seconds later and kept answering. Only the primary's own wall justifies
    that reply.
    """

    @respx.mock
    async def test_a_congested_primary_is_not_reported_as_an_exhausted_quota(
        self, sleeper: Recorder
    ) -> None:
        # Primary: plain congestion, no reset header. Fallback: the daily cap.
        respx.post(ENDPOINT).mock(
            side_effect=[throttled()] * PRIMARY_ATTEMPTS + [throttled(str(FOUR_HOURS))]
        )

        # LLMUnavailable is "try again shortly". LLMQuotaExhausted would tell
        # the user to come back in four hours, which is the bug.
        with pytest.raises(LLMUnavailable):
            await make_chain(sleeper).complete(MESSAGES)

    @respx.mock
    async def test_a_walled_primary_still_reports_the_quota(self, sleeper: Recorder) -> None:
        """The mirror case, so the fix does not silence a real wall."""
        respx.post(ENDPOINT).mock(return_value=throttled(str(FOUR_HOURS)))

        with pytest.raises(LLMQuotaExhausted) as caught:
            await make_chain(sleeper).complete(MESSAGES)

        assert caught.value.resets_in == pytest.approx(FOUR_HOURS, abs=5)

    @respx.mock
    async def test_the_remaining_batches_are_not_burned(self, sleeper: Recorder) -> None:
        """The budget is per account, so one refused batch refuses them all."""
        route = respx.post(ENDPOINT).mock(
            side_effect=[throttled()] * PRIMARY_ATTEMPTS + [throttled(str(FOUR_HOURS))]
        )

        with pytest.raises(LLMUnavailable):
            await _long_chain(sleeper).complete(MESSAGES)

        # Every primary attempt and exactly one fallback batch. The second
        # batch would draw on the same spent budget, so it is skipped.
        assert route.call_count == PRIMARY_ATTEMPTS + 1

    @respx.mock
    async def test_streaming_spends_a_walled_fallback_stage_on_the_primary(
        self, sleeper: Recorder
    ) -> None:
        """A doomed batch request is better spent where it can still answer."""
        route = respx.post(ENDPOINT).mock(
            side_effect=[throttled()] * PRIMARY_ATTEMPTS
            + [throttled(str(FOUR_HOURS)), _sse("recovered")]
        )

        chain = _long_chain(sleeper)
        # Materialise first: str.join cannot take an async generator.
        parts = [e.text async for e in chain.stream(MESSAGES) if isinstance(e, ContentDelta)]
        text = "".join(parts)

        assert text == "recovered"
        # The last request went to the primary, not the second fallback batch.
        assert json.loads(route.calls[-1].request.content)["models"] == ["p/primary"]
