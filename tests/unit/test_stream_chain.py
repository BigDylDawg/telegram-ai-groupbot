"""Streaming under the retry-then-fallback policy.

The extra rule streaming introduces: retrying is only safe before the first
fragment reaches the user. After that, falling back would either duplicate what
is on screen or splice two different answers together.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from gptbot.llm.budget import MAX_TOKENS_CEILING
from gptbot.llm.chain import EMPTY_STOP_ATTEMPTS, PRIMARY_ATTEMPTS, ModelChain
from gptbot.llm.client import BASE_URL, OpenRouterClient
from gptbot.llm.errors import LLMCutOff, LLMRateLimited, LLMUnavailable
from gptbot.llm.limits import batch_models
from gptbot.llm.stream import ContentDelta

ENDPOINT = f"{BASE_URL}/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]
CHAIN = ["p/primary", "f/one", "f/two"]


def sse(*frames: str) -> httpx.Response:
    body = "".join(f"{f}\n\n" for f in frames)
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def content(text: str) -> str:
    return 'data: {"model":"p/primary","choices":[{"delta":{"content":"' + text + '"}}]}'


def finish() -> str:
    return 'data: {"model":"p/primary","choices":[{"delta":{},"finish_reason":"stop"}]}'


def throttled() -> httpx.Response:
    return httpx.Response(429, json={"error": {"message": "busy", "code": 429}})


class Recorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
def sleeper() -> Recorder:
    return Recorder()


def make_chain(sleeper: Recorder, max_tokens: int = 2048) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=CHAIN,
        max_tokens=max_tokens,
        sleep=sleeper,
    )


async def text_of(chain: ModelChain) -> str:
    """Drain the stream into one string. str.join cannot take an async generator."""
    parts = [e.text async for e in chain.stream(MESSAGES) if isinstance(e, ContentDelta)]
    return "".join(parts)


@respx.mock
async def test_streams_content_through(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(
        return_value=sse(content("Hello"), content(" world"), finish(), "data: [DONE]")
    )
    assert await text_of(make_chain(sleeper)) == "Hello world"


@respx.mock
async def test_keepalives_do_not_reach_the_caller(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(
        return_value=sse(
            ": OPENROUTER PROCESSING",
            ": OPENROUTER PROCESSING",
            content("hi"),
            finish(),
            "data: [DONE]",
        )
    )
    assert await text_of(make_chain(sleeper)) == "hi"


@respx.mock
async def test_rate_limited_before_any_output_is_retried(sleeper: Recorder) -> None:
    """Nothing is on screen yet, so retrying the primary is safe."""
    respx.post(ENDPOINT).mock(
        side_effect=[throttled(), sse(content("recovered"), finish(), "data: [DONE]")]
    )

    assert await text_of(make_chain(sleeper)) == "recovered"
    assert len(sleeper.delays) == 1


@respx.mock
async def test_falls_back_to_another_model_before_any_output(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(
        side_effect=[
            throttled(),
            throttled(),
            sse(content("from fallback"), finish(), "data: [DONE]"),
        ]
    )
    assert await text_of(make_chain(sleeper)) == "from fallback"


@respx.mock
async def test_no_backoff_after_the_final_primary_attempt(sleeper: Recorder) -> None:
    """As in the buffered path: the last primary 429 hands over without sleeping."""
    respx.post(ENDPOINT).mock(
        side_effect=[throttled()] * PRIMARY_ATTEMPTS
        + [sse(content("from fallback"), finish(), "data: [DONE]")]
    )

    assert await text_of(make_chain(sleeper)) == "from fallback"
    assert len(sleeper.delays) == PRIMARY_ATTEMPTS - 1


@respx.mock
async def test_failure_after_output_is_not_retried(sleeper: Recorder) -> None:
    """The critical constraint. A retry here would duplicate what is on screen."""
    respx.post(ENDPOINT).mock(
        side_effect=[
            sse(content("partial answer"), 'data: {"error":{"message":"died","code":429}}'),
            sse(content("SHOULD NOT APPEAR"), finish(), "data: [DONE]"),
        ]
    )
    chain = make_chain(sleeper)

    seen: list[str] = []
    with pytest.raises(LLMRateLimited):
        async for event in chain.stream(MESSAGES):
            if isinstance(event, ContentDelta):
                seen.append(event.text)

    assert seen == ["partial answer"]
    assert len(respx.calls) == 1


@respx.mock
async def test_whole_chain_exhausted_raises_unavailable(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(return_value=throttled())

    with pytest.raises(LLMUnavailable):
        await text_of(make_chain(sleeper))

    # Every primary attempt, then the fallback batches, derived from the
    # constants so retuning the retry policy leaves this test alone.
    assert len(respx.calls) == PRIMARY_ATTEMPTS + len(batch_models(CHAIN[1:]))


@respx.mock
async def test_stream_with_no_content_is_treated_as_empty(sleeper: Recorder) -> None:
    """Same failure as a buffered null-content reply: the budget went to reasoning."""
    respx.post(ENDPOINT).mock(
        return_value=sse(
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}', "data: [DONE]"
        )
    )

    with pytest.raises(LLMUnavailable):
        await text_of(make_chain(sleeper))


@respx.mock
async def test_stream_request_asks_for_streaming_and_usage(sleeper: Recorder) -> None:
    route = respx.post(ENDPOINT).mock(return_value=sse(content("hi"), finish(), "data: [DONE]"))
    await text_of(make_chain(sleeper))

    import json

    payload = json.loads(route.calls.last.request.content)
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["reasoning_effort"] == "low"
    assert "model" not in payload


def empty_stop(reasoning: str = "thinking out loud") -> httpx.Response:
    """A turn the model ended itself, having emitted only reasoning.

    This is what the live primary actually did: three HTTP 200 completions,
    reasoning tokens spent, no content, `finish_reason: "stop"`.
    """
    return sse(
        'data: {"choices":[{"delta":{"reasoning":"' + reasoning + '"}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        "data: [DONE]",
    )


def empty_length() -> httpx.Response:
    """The starved case: the budget ran out before content began."""
    return sse('data: {"choices":[{"delta":{},"finish_reason":"length"}]}', "data: [DONE]")


class TestEmptyCompletionsBranchOnFinishReason:
    """A voluntary stop and a starved completion want opposite remedies.

    Widening the budget answers `length`. It cannot answer `stop`: a model that
    ended its turn at one budget ends it in the same place at twice that, so
    retrying wide burns a second full generation to be told so again.
    """

    @respx.mock
    async def test_a_voluntary_stop_is_not_retried_three_times(self, sleeper: Recorder) -> None:
        import json

        route = respx.post(ENDPOINT)
        route.side_effect = [
            empty_stop(),
            empty_stop(),
            sse(content("an answer"), finish(), "data: [DONE]"),
        ]

        assert await text_of(make_chain(sleeper)) == "an answer"
        # The point is which stage produced it. The old policy spent all of
        # PRIMARY_ATTEMPTS before moving on, so the third call went to the
        # primary again; now the chain takes over instead.
        served = json.loads(route.calls.last.request.content)["models"]
        assert served == CHAIN[1:]
        assert len(route.calls) == EMPTY_STOP_ATTEMPTS + 1
        assert EMPTY_STOP_ATTEMPTS < PRIMARY_ATTEMPTS

    @respx.mock
    async def test_a_voluntary_stop_does_not_widen_the_budget(self, sleeper: Recorder) -> None:
        import json

        route = respx.post(ENDPOINT)
        route.side_effect = [
            empty_stop(),
            empty_stop(),
            sse(content("ok"), finish(), "data: [DONE]"),
        ]
        await text_of(make_chain(sleeper))

        budgets = [json.loads(c.request.content)["max_tokens"] for c in route.calls]
        assert budgets[0] == budgets[1] == 2048

    @respx.mock
    async def test_a_starved_completion_still_widens(self, sleeper: Recorder) -> None:
        import json

        route = respx.post(ENDPOINT)
        route.side_effect = [
            empty_length(),
            sse(content("ok"), finish(), "data: [DONE]"),
        ]
        await text_of(make_chain(sleeper))

        budgets = [json.loads(c.request.content)["max_tokens"] for c in route.calls]
        assert budgets[1] > budgets[0]

    @respx.mock
    async def test_a_starved_primary_with_no_more_room_is_not_asked_again(
        self, sleeper: Recorder
    ) -> None:
        """Until 2026-12-17 the stream asked again with the same budget."""
        import json

        route = respx.post(ENDPOINT)
        route.side_effect = [empty_length(), sse(content("ok"), finish(), "data: [DONE]")]

        await text_of(make_chain(sleeper, max_tokens=MAX_TOKENS_CEILING))

        assert route.call_count == 2
        assert json.loads(route.calls[1].request.content)["models"] != [CHAIN[0]]

    @respx.mock
    async def test_reasoning_only_output_is_never_rendered(self, sleeper: Recorder) -> None:
        """The reasoning is what OpenRouter logs as the generation's text.

        It must not become the reply: rule is that reasoning never reaches a
        chat, however tempting it looks when content is missing.
        """
        route = respx.post(ENDPOINT)
        route.side_effect = [
            empty_stop("the answer is 42"),
            empty_stop("the answer is 42"),
            sse(content("real reply"), finish(), "data: [DONE]"),
        ]

        answer = await text_of(make_chain(sleeper))
        assert answer == "real reply"
        assert "42" not in answer

    @respx.mock
    async def test_every_model_stopping_short_still_fails_cleanly(self, sleeper: Recorder) -> None:
        respx.post(ENDPOINT).mock(return_value=empty_stop())

        with pytest.raises(LLMUnavailable):
            await text_of(make_chain(sleeper))


def sent_models(call_index: int) -> list[str]:
    import json

    return list(json.loads(respx.calls[call_index].request.content)["models"])


LONG_CHAIN = ["p/primary", "f/one", "f/two", "f/three", "f/four"]


def _long_chain(sleeper: Recorder) -> ModelChain:
    """Five models, so chain[1:] batches into two: one to wall, one to skip."""
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=LONG_CHAIN,
        max_tokens=2048,
        sleep=sleeper,
    )


def walled(reset_seconds: float) -> httpx.Response:
    """A 429 whose X-RateLimit-Reset is far enough out to be a wall, not congestion."""
    return httpx.Response(
        429,
        headers={"x-ratelimit-reset": str(reset_seconds)},
        json={"error": {"message": "daily cap", "code": 429}},
    )


class TestAPlainPrimaryFailureFallsBackInsteadOfRetrying:
    """2026-09-22: a timeout or a 5xx is not congestion. Before this fix the
    stream path's stages were `[primary] * PRIMARY_ATTEMPTS` unconditionally,
    so the stage after a hard failure was another primary attempt: a timeout
    was retried up to PRIMARY_ATTEMPTS times, about 6 minutes at the 120s
    client timeout, before the healthy free chain ever got a turn.
    """

    @respx.mock
    async def test_a_timed_out_primary_falls_back_before_any_content(
        self, sleeper: Recorder
    ) -> None:
        respx.post(ENDPOINT).mock(
            side_effect=[
                httpx.ReadTimeout("too slow"),
                sse(content("from fallback"), finish(), "data: [DONE]"),
            ]
        )

        assert await text_of(make_chain(sleeper)) == "from fallback"
        # Exactly one primary request, then the fallback batch answers: no
        # second or third primary attempt in between. Checking the second
        # call's models (not just the count) is what catches a same-count
        # regression where the second call retries the primary instead.
        assert len(respx.calls) == 2
        assert sent_models(0) == ["p/primary"]
        assert sent_models(1) == ["f/one", "f/two"]

    @respx.mock
    async def test_a_hard_failed_primary_is_not_resurrected_by_the_fallback_wall(
        self, sleeper: Recorder
    ) -> None:
        """Point 3: the fallback-wall rewrite substitutes a primary attempt for
        a batch that is certain to be refused, but only while the primary is
        itself still usable. Before the fix it substituted a fourth primary
        call for the second, doomed fallback batch even though the primary had
        already failed hard on the very first attempt.
        """
        respx.post(ENDPOINT).mock(
            side_effect=[
                httpx.ReadTimeout("too slow"),
                walled(4 * 3600),
            ]
        )

        with pytest.raises(LLMUnavailable):
            await text_of(_long_chain(sleeper))

        # The failed primary, then exactly one fallback batch. The two skipped
        # primary retries, the second (walled) fallback batch, and a primary
        # substituted for it all make zero further requests.
        assert len(respx.calls) == 2
        assert sent_models(0) == ["p/primary"]
        assert sent_models(1) == ["f/one", "f/two", "f/three"]


@respx.mock
async def test_a_provider_error_after_text_is_final_and_raised(sleeper: Recorder) -> None:
    """Text is on screen, so nothing retries, but the turn must not read as complete."""
    errored = 'data: {"model":"p/primary","choices":[{"delta":{},"finish_reason":"error"}]}'
    respx.post(ENDPOINT).mock(return_value=sse(content("Lemme check"), errored, "data: [DONE]"))

    seen: list[str] = []
    with pytest.raises(LLMCutOff):
        async for event in make_chain(sleeper).stream(MESSAGES):
            if isinstance(event, ContentDelta):
                seen.append(event.text)

    assert seen == ["Lemme check"]
    assert len(respx.calls) == 1
