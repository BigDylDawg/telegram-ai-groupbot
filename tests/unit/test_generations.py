"""Looking up a slow or off-flex reply in OpenRouter's own record (llm/generations.py)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from gptbot.llm import generations
from gptbot.llm.client import BASE_URL, OpenRouterClient
from gptbot.llm.errors import LLMError
from tests.unit.test_flex import flexing_chain
from tests.unit.test_search_chain import ENDPOINT, data, drain, sse

RECORD: dict[str, Any] = {
    "id": "gen-1",
    "latency": 21_400,
    "generation_time": 3_100,
    "provider_name": "Google AI Studio",
    "service_tier": None,
    "provider_responses": [
        {
            "provider_name": "Google AI Studio",
            "status": 429,
            "latency": 18_000,
            "routed_service_tier": "flex",
            "endpoint_id": "secret-ish",
        },
        {"provider_name": "Google AI Studio", "status": 200, "latency": 3_300},
    ],
}


class TestWhenToLook:
    def test_a_reply_that_left_flex_is_looked_up(self) -> None:
        assert (
            generations.reason_to_look(
                flex_preferred=True, provider="Google AI Studio", first_text_ms=4_000
            )
            == "left_flex"
        )

    def test_a_quick_flex_reply_is_not(self) -> None:
        assert (
            generations.reason_to_look(
                flex_preferred=True, provider="Google AI Studio/flex", first_text_ms=4_000
            )
            is None
        )

    def test_a_slow_one_is_whatever_served_it(self) -> None:
        assert (
            generations.reason_to_look(flex_preferred=False, provider="X", first_text_ms=20_000)
            == "slow"
        )

    def test_no_flex_asked_for_and_quick_is_not(self) -> None:
        assert (
            generations.reason_to_look(flex_preferred=False, provider=None, first_text_ms=None)
            is None
        )


def test_the_summary_keeps_timings_and_the_walk_only() -> None:
    summary = generations.summary(RECORD)

    assert summary["latency_ms"] == 21_400
    assert summary["generation_ms"] == 3_100
    assert summary["attempts"][0] == {
        "provider": "Google AI Studio",
        "status": 429,
        "latency_ms": 18_000,
        "tier": "flex",
    }
    assert "secret-ish" not in str(summary)


class Reader:
    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.asked = 0

    async def generation(self, generation_id: str) -> dict[str, Any] | None:
        self.asked += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[no-any-return]


async def no_sleep(_: float) -> None:
    return None


class TestTheLookUp:
    async def test_not_recorded_yet_is_asked_again(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        reader = Reader(None, RECORD)

        await generations.look_up(
            reader, "gen-1", reason="slow", model="m", first_text_ms=20_000, sleep=no_sleep
        )

        assert reader.asked == 2
        assert "generation_stats" in capsys.readouterr().out

    async def test_a_failure_is_logged_never_raised(self) -> None:
        reader = Reader(LLMError("HTTP 500"))

        await generations.look_up(
            reader, "gen-1", reason="slow", model="m", first_text_ms=None, sleep=no_sleep
        )

        assert reader.asked == 1

    async def test_it_gives_up_after_its_last_try(self) -> None:
        reader = Reader(*[None] * len(generations.DELAYS))

        await generations.look_up(
            reader, "gen-1", reason="slow", model="m", first_text_ms=None, sleep=no_sleep
        )

        assert reader.asked == len(generations.DELAYS)


class TestTheClientRead:
    @respx.mock
    async def test_a_record_is_returned(self) -> None:
        respx.get(f"{BASE_URL}/generation").mock(
            return_value=httpx.Response(200, json={"data": RECORD})
        )

        got = await OpenRouterClient("k", client=httpx.AsyncClient()).generation("gen-1")

        assert got == RECORD

    @respx.mock
    async def test_a_404_is_not_yet(self) -> None:
        respx.get(f"{BASE_URL}/generation").mock(return_value=httpx.Response(404))

        assert await OpenRouterClient("k", client=httpx.AsyncClient()).generation("x") is None

    @respx.mock
    async def test_anything_else_is_an_llm_error(self) -> None:
        respx.get(f"{BASE_URL}/generation").mock(return_value=httpx.Response(500))

        with pytest.raises(LLMError):
            await OpenRouterClient("k", client=httpx.AsyncClient()).generation("x")


def served(provider: str, tier: str | None = None) -> httpx.Response:
    routed: dict[str, Any] = {"id": "gen-7", "provider": provider}
    if tier:
        routed["service_tier"] = tier
    return sse(
        data({**routed, "model": "tools/primary", "choices": [{"delta": {"content": "hi"}}]}),
        data(
            {
                **routed,
                "model": "tools/primary",
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }
        ),
        "data: [DONE]",
    )


class TestTheChainAsks:
    @pytest.fixture
    def started(self, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        monkeypatch.setattr(
            generations,
            "look_up_later",
            lambda client, generation_id, **kwargs: calls.append({"id": generation_id, **kwargs}),
        )
        return calls

    @respx.mock
    async def test_a_reply_off_flex_is_looked_up(self, started: list[dict[str, Any]]) -> None:
        respx.post(ENDPOINT).mock(return_value=served("Google AI Studio"))

        await drain(flexing_chain())

        assert [call["id"] for call in started] == ["gen-7"]
        assert started[0]["reason"] == "left_flex"

    @respx.mock
    async def test_a_quick_flex_reply_is_not(self, started: list[dict[str, Any]]) -> None:
        respx.post(ENDPOINT).mock(return_value=served("Google AI Studio", "flex"))

        await drain(flexing_chain())

        assert started == []

    @respx.mock
    async def test_with_flex_off_a_quick_reply_is_not(self, started: list[dict[str, Any]]) -> None:
        respx.post(ENDPOINT).mock(return_value=served("Google AI Studio"))

        await drain(flexing_chain(enabled=False))

        assert started == []


@respx.mock
async def test_a_buffered_reply_keeps_its_generation_id() -> None:
    respx.post(ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "gen-3",
                "model": "m",
                "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )

    completion = await OpenRouterClient("k", client=httpx.AsyncClient()).complete(
        ["m"], [{"role": "user", "content": "hi"}], max_tokens=600, reasoning_effort="low"
    )

    assert completion.generation_id == "gen-3"
