"""The retry-then-fallback policy.

PROJECT_PLAN.md Phase 2 names three scenarios as acceptance criteria:
429-then-success, null-content-then-success, and whole-chain-exhausted. Each
has a test here. Nothing touches the network, and nothing sleeps for real: the
chain takes an injected sleeper so backoff is asserted rather than waited out.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from gptbot.llm.budget import MAX_TOKENS_CEILING
from gptbot.llm.chain import PRIMARY_ATTEMPTS, ModelChain
from gptbot.llm.client import BASE_URL, OpenRouterClient
from gptbot.llm.errors import LLMBadRequest, LLMUnavailable
from gptbot.llm.limits import MAX_TOKENS_FLOOR, MODELS_ARRAY_CAP, batch_models

ENDPOINT = f"{BASE_URL}/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]
CHAIN = ["p/primary", "f/one", "f/two", "f/three", "f/four"]


def ok(model: str = "p/primary", content: str = "hello") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "provider": "Test",
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )


def throttled(retry_after: str | None = None) -> httpx.Response:
    headers = {"retry-after": retry_after} if retry_after else {}
    return httpx.Response(429, headers=headers, json={"error": {"message": "busy", "code": 429}})


def empty() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "p/primary",
            "choices": [{"message": {"content": None}, "finish_reason": "length"}],
        },
    )


class Recorder:
    """Stands in for asyncio.sleep and records what it was asked to wait."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
def sleeper() -> Recorder:
    return Recorder()


def make_chain(sleeper: Recorder, *, max_tokens: int = 2048) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=CHAIN,
        max_tokens=max_tokens,
        sleep=sleeper,
    )


def sent_models(call_index: int) -> list[str]:
    import json

    return list(json.loads(respx.calls[call_index].request.content)["models"])


@respx.mock
async def test_first_attempt_success_makes_one_call(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(return_value=ok())

    completion = await make_chain(sleeper).complete(MESSAGES)

    assert completion.text == "hello"
    assert len(respx.calls) == 1
    assert sleeper.delays == []


@respx.mock
async def test_rate_limited_then_success_on_the_primary(sleeper: Recorder) -> None:
    """Acceptance criterion: 429 then success, without touching the fallbacks."""
    respx.post(ENDPOINT).mock(side_effect=[throttled("5"), ok()])

    completion = await make_chain(sleeper).complete(MESSAGES)

    assert completion.model == "p/primary"
    assert len(respx.calls) == 2
    # Both attempts asked for the primary alone. Falling through immediately
    # would have cost a worse model for a delay that cleared on its own.
    assert sent_models(0) == ["p/primary"]
    assert sent_models(1) == ["p/primary"]
    assert len(sleeper.delays) == 1


@respx.mock
async def test_server_retry_after_is_preferred_over_local_backoff(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(side_effect=[throttled("5"), ok()])

    await make_chain(sleeper).complete(MESSAGES)

    # 5s hint plus up to 2s jitter, and nowhere near the 2s default for attempt 0.
    assert 5.0 <= sleeper.delays[0] <= 7.0


@respx.mock
async def test_local_backoff_used_when_no_hint_is_sent(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(side_effect=[throttled(), ok()])

    await make_chain(sleeper).complete(MESSAGES)

    assert 2.0 <= sleeper.delays[0] <= 4.0


@respx.mock
async def test_empty_completion_then_success_with_a_wider_budget(sleeper: Recorder) -> None:
    """Acceptance criterion: null content, then success once the budget grows."""
    respx.post(ENDPOINT).mock(side_effect=[empty(), ok()])

    completion = await make_chain(sleeper, max_tokens=1000).complete(MESSAGES)

    assert completion.text == "hello"
    import json

    first = json.loads(respx.calls[0].request.content)["max_tokens"]
    second = json.loads(respx.calls[1].request.content)["max_tokens"]
    assert first == 1000
    assert second == 2000
    # A wider budget is retried immediately: nothing is rate limited here.
    assert sleeper.delays == []


@respx.mock
async def test_whole_chain_exhausted_raises_unavailable(sleeper: Recorder) -> None:
    """Acceptance criterion: everything fails, and it fails honestly."""
    respx.post(ENDPOINT).mock(return_value=throttled("1"))

    with pytest.raises(LLMUnavailable):
        await make_chain(sleeper).complete(MESSAGES)

    # Every primary attempt, then the remaining four fallbacks in batches of
    # at most MODELS_ARRAY_CAP. Derived from the constant rather than written
    # out, so retuning the retry policy does not need this number edited.
    batches = batch_models(CHAIN[1:])
    assert len(respx.calls) == PRIMARY_ATTEMPTS + len(batches)
    assert sent_models(PRIMARY_ATTEMPTS) == ["f/one", "f/two", "f/three"]
    assert sent_models(PRIMARY_ATTEMPTS + 1) == ["f/four"]


@respx.mock
async def test_fallback_batches_never_exceed_the_api_cap(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(return_value=throttled("1"))

    with pytest.raises(LLMUnavailable):
        await make_chain(sleeper).complete(MESSAGES)

    import json

    for call in respx.calls:
        assert len(json.loads(call.request.content)["models"]) <= MODELS_ARRAY_CAP


@respx.mock
async def test_fallback_answers_after_the_primary_gives_up(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(side_effect=[throttled("1"), throttled("1"), ok(model="f/one")])

    completion = await make_chain(sleeper).complete(MESSAGES)

    assert completion.model == "f/one"
    assert len(respx.calls) == 3


@respx.mock
async def test_no_backoff_after_the_final_primary_attempt(sleeper: Recorder) -> None:
    """The 429 that ends the primary stage hands over without sleeping.

    Backoff buys the primary time to recover, so N attempts leave N-1 gaps
    between them and never one after the last. Measured live, that trailing
    pause was about 8.9s on every turn that fell back.
    """
    respx.post(ENDPOINT).mock(side_effect=[throttled()] * PRIMARY_ATTEMPTS + [ok(model="f/one")])

    completion = await make_chain(sleeper).complete(MESSAGES)

    assert completion.model == "f/one"
    assert len(sleeper.delays) == PRIMARY_ATTEMPTS - 1


@respx.mock
async def test_primary_recovering_on_its_last_attempt_keeps_the_primary(
    sleeper: Recorder,
) -> None:
    """What the extra attempt buys.

    A 429 costs under 1.5s to discover against the live pool, while giving up
    hands the turn to a weaker model, so the last attempt is where the retry
    budget either pays for itself or does not. Recovering there must answer
    from the primary and never open a fallback batch.
    """
    respx.post(ENDPOINT).mock(side_effect=[throttled()] * (PRIMARY_ATTEMPTS - 1) + [ok()])

    completion = await make_chain(sleeper).complete(MESSAGES)

    assert completion.model == "p/primary"
    assert len(respx.calls) == PRIMARY_ATTEMPTS
    assert sent_models(PRIMARY_ATTEMPTS - 1) == ["p/primary"]


@respx.mock
async def test_bad_request_fails_immediately_without_burning_the_chain(
    sleeper: Recorder,
) -> None:
    """A malformed request will be rejected by every model, so proving it is waste."""
    respx.post(ENDPOINT).mock(
        return_value=httpx.Response(400, json={"error": {"message": "bad", "code": 400}})
    )

    with pytest.raises(LLMBadRequest):
        await make_chain(sleeper).complete(MESSAGES)

    assert len(respx.calls) == 1


class TestAPlainPrimaryFailureFallsBackInsteadOfRaising:
    """2026-09-22: a timeout or a 5xx is not congestion (that's a 429, covered
    above) and asking the same model again fixes nothing. Before this fix
    `except LLMError: if tools is None: raise` failed the whole turn on the
    first timeout or 502, without giving the free fallbacks a chance, even
    though they draw on a separate budget from the paid primary.
    """

    @respx.mock
    async def test_a_timed_out_primary_falls_back_and_is_called_once(
        self, sleeper: Recorder
    ) -> None:
        respx.post(ENDPOINT).mock(side_effect=[httpx.ReadTimeout("too slow"), ok(model="f/one")])

        completion = await make_chain(sleeper).complete(MESSAGES)

        assert completion.model == "f/one"
        assert len(respx.calls) == 2
        assert sent_models(0) == ["p/primary"]
        assert sent_models(1) == ["f/one", "f/two", "f/three"]

    @respx.mock
    async def test_a_502_from_the_primary_falls_back(self, sleeper: Recorder) -> None:
        respx.post(ENDPOINT).mock(
            side_effect=[
                httpx.Response(502, json={"error": {"message": "bad gateway", "code": 502}}),
                ok(model="f/one"),
            ]
        )

        completion = await make_chain(sleeper).complete(MESSAGES)

        assert completion.model == "f/one"
        assert len(respx.calls) == 2

    @respx.mock
    async def test_a_bad_request_with_no_tool_offered_still_raises_at_once(
        self, sleeper: Recorder
    ) -> None:
        """Guards the unchanged rule: only LLMBadRequest skips the retry loop
        entirely. A plain LLMError instead falls back, never raises."""
        respx.post(ENDPOINT).mock(
            return_value=httpx.Response(400, json={"error": {"message": "bad", "code": 400}})
        )

        with pytest.raises(LLMBadRequest):
            await make_chain(sleeper).complete(MESSAGES)

        assert len(respx.calls) == 1


@respx.mock
async def test_budget_stops_widening_at_the_ceiling(sleeper: Recorder) -> None:
    """A budget already at the ceiling cannot grow, so it must not loop."""
    respx.post(ENDPOINT).mock(return_value=empty())

    with pytest.raises(LLMUnavailable):
        await make_chain(sleeper, max_tokens=MAX_TOKENS_CEILING).complete(MESSAGES)

    import json

    assert json.loads(respx.calls[0].request.content)["max_tokens"] == MAX_TOKENS_CEILING
    # One primary attempt (the second is skipped, widening is impossible),
    # then the fallback batches.
    assert len(respx.calls) == 3


@respx.mock
async def test_configured_budget_below_the_floor_is_raised(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(return_value=ok())

    await make_chain(sleeper, max_tokens=10).complete(MESSAGES)

    import json

    assert json.loads(respx.calls[0].request.content)["max_tokens"] == MAX_TOKENS_FLOOR


async def test_empty_chain_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        ModelChain(OpenRouterClient("k"), chain=[], max_tokens=800)


@respx.mock
async def test_single_model_chain_has_no_fallback_stage(sleeper: Recorder) -> None:
    respx.post(ENDPOINT).mock(return_value=throttled("1"))
    chain = ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=["p/only"],
        max_tokens=800,
        sleep=sleeper,
    )

    with pytest.raises(LLMUnavailable):
        await chain.complete(MESSAGES)

    # The primary attempts and nothing else: there is no chain[1:] to batch.
    assert len(respx.calls) == PRIMARY_ATTEMPTS


class TestLedBy:
    """Re-heading the chain for a chat that has pinned a model.

    A pin changes which model is tried first and nothing else: retry then
    fallback, the batching cap, and the quota wall all keep working on the
    reordered list because it is still just a list.
    """

    def chain(self) -> ModelChain:
        return ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()), chain=CHAIN, max_tokens=2048
        )

    def test_the_pinned_model_leads(self) -> None:
        assert self.chain().led_by("f/two").chain[0] == "f/two"

    def test_the_rest_keep_their_configured_order(self) -> None:
        """Only the pin moves. The chain below it is still the operator's order."""
        assert self.chain().led_by("f/two").chain == [
            "f/two",
            "p/primary",
            "f/one",
            "f/three",
            "f/four",
        ]

    def test_pinning_the_existing_head_is_a_no_op(self) -> None:
        assert self.chain().led_by("p/primary").chain == CHAIN

    def test_an_unknown_model_leaves_the_chain_alone(self) -> None:
        """Not an error at this layer: the caller decides what a stale pin means."""
        assert self.chain().led_by("gone/withdrawn").chain == CHAIN

    def test_it_does_not_mutate_the_original(self) -> None:
        """One chain object serves concurrent chats, so this must return a new one."""
        chain = self.chain()
        chain.led_by("f/two")
        assert chain.chain == CHAIN

    def test_the_budget_and_effort_survive_the_reorder(self) -> None:
        original = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=CHAIN,
            max_tokens=2048,
            reasoning_effort="medium",
        )
        pinned = original.led_by("f/two")
        assert pinned.max_tokens == original.max_tokens
        assert pinned.reasoning_effort == "medium"

    @respx.mock
    async def test_the_pinned_model_is_the_one_actually_requested(self, sleeper: Recorder) -> None:
        """The reorder has to reach the wire, not just the chain property."""
        respx.post(ENDPOINT).mock(return_value=ok(model="f/two"))
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=CHAIN,
            max_tokens=2048,
            sleep=sleeper,
        )

        await chain.led_by("f/two").complete(MESSAGES)

        assert sent_models(0) == ["f/two"]


@respx.mock
async def test_a_fragment_ended_by_a_provider_error_goes_to_the_fallback(
    sleeper: Recorder,
) -> None:
    """A fragment is not an answer, buffered (a chime) or not."""
    cut = httpx.Response(
        200,
        json={
            "model": "p/primary",
            "choices": [{"message": {"content": "Half a thou"}, "finish_reason": "error"}],
        },
    )
    respx.post(ENDPOINT).mock(side_effect=[cut, ok(model="f/one", content="whole answer")])

    completion = await make_chain(sleeper).complete(MESSAGES)

    assert completion.text == "whole answer"
    assert completion.model == "f/one"
    # A provider failure is not retried on the same model, as with a timeout.
    assert sent_models(1)[0] == "f/one"
