"""Transport-level behaviour. All responses are mocked: no live calls."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from gptbot.llm.client import BASE_URL, OpenRouterClient, session_id
from gptbot.llm.errors import (
    EmptyCompletion,
    LLMBadRequest,
    LLMCutOff,
    LLMError,
    LLMRateLimited,
)
from gptbot.llm.limits import MODELS_ARRAY_CAP
from gptbot.llm.stream import ContentDelta

ENDPOINT = f"{BASE_URL}/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]


def ok_body(
    model: str = "dots-studio/dots-3-note-preview:free", content: str = "hello"
) -> dict[str, object]:
    return {
        "model": model,
        "provider": "Stealth",
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "completion_tokens_details": {"reasoning_tokens": 3},
            "prompt_tokens_details": {"cached_tokens": 8, "cache_write_tokens": 2},
        },
    }


@pytest.fixture
def client() -> OpenRouterClient:
    return OpenRouterClient("test-key", client=httpx.AsyncClient())


@respx.mock
async def test_successful_completion_is_parsed(client: OpenRouterClient) -> None:
    respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body()))

    completion = await client.complete(
        ["dots-studio/dots-3-note-preview:free"], MESSAGES, max_tokens=800
    )

    assert completion.text == "hello"
    assert completion.model == "dots-studio/dots-3-note-preview:free"
    assert completion.provider == "Stealth"
    assert completion.prompt_tokens == 10
    assert completion.reasoning_tokens == 3
    assert completion.cached_tokens == 8
    assert completion.cache_write_tokens == 2
    assert completion.total_tokens == 15


@respx.mock
async def test_serving_model_comes_from_the_response(client: OpenRouterClient) -> None:
    """With a models array the server chooses, so the request is only a preference."""
    respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body(model="b/actual")))

    completion = await client.complete(["a/asked", "b/actual"], MESSAGES, max_tokens=800)

    assert completion.model == "b/actual"


@respx.mock
async def test_request_sends_models_array_and_never_the_singular_field(
    client: OpenRouterClient,
) -> None:
    """An unrecognised singular `model` 400s before any fallback is attempted."""
    route = respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body()))

    await client.complete(["a/one", "b/two"], MESSAGES, max_tokens=800)

    sent = route.calls.last.request
    import json

    payload = json.loads(sent.content)
    assert payload["models"] == ["a/one", "b/two"]
    assert "model" not in payload


@respx.mock
async def test_reasoning_effort_is_sent_and_never_disabled(client: OpenRouterClient) -> None:
    """reasoning.enabled=false is a 400 on the primary model."""
    route = respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body()))

    await client.complete(["a/one"], MESSAGES, max_tokens=800, reasoning_effort="low")

    import json

    payload = json.loads(route.calls.last.request.content)
    assert payload["reasoning_effort"] == "low"
    assert "reasoning" not in payload


@respx.mock
async def test_null_content_raises_empty_completion(client: OpenRouterClient) -> None:
    """The signature failure: the budget went to reasoning, not to an answer."""
    respx.post(ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "dots-studio/dots-3-note-preview:free",
                "choices": [{"message": {"content": None}, "finish_reason": "length"}],
            },
        )
    )

    with pytest.raises(EmptyCompletion) as caught:
        await client.complete(["dots-studio/dots-3-note-preview:free"], MESSAGES, max_tokens=20)

    assert caught.value.finish_reason == "length"


@respx.mock
async def test_http_429_raises_rate_limited_with_retry_after(client: OpenRouterClient) -> None:
    respx.post(ENDPOINT).mock(
        return_value=httpx.Response(
            429, headers={"retry-after": "5"}, json={"error": {"message": "busy", "code": 429}}
        )
    )

    with pytest.raises(LLMRateLimited) as caught:
        await client.complete(["a/one"], MESSAGES, max_tokens=800)

    assert caught.value.retry_after == 5.0


@respx.mock
async def test_429_inside_a_200_body_is_still_rate_limited(client: OpenRouterClient) -> None:
    """OpenRouter reports an exhausted chain this way, with HTTP 200."""
    respx.post(ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={
                "error": {
                    "message": "rate-limited upstream",
                    "code": 429,
                    "metadata": {"limit_source": "upstream_provider_shared_pool"},
                }
            },
        )
    )

    with pytest.raises(LLMRateLimited):
        await client.complete(["a/one"], MESSAGES, max_tokens=800)


@respx.mock
async def test_400_raises_bad_request(client: OpenRouterClient) -> None:
    respx.post(ENDPOINT).mock(
        return_value=httpx.Response(400, json={"error": {"message": "bad", "code": 400}})
    )

    with pytest.raises(LLMBadRequest):
        await client.complete(["a/one"], MESSAGES, max_tokens=800)


@respx.mock
async def test_timeout_becomes_a_typed_error(client: OpenRouterClient) -> None:
    respx.post(ENDPOINT).mock(side_effect=httpx.TimeoutException("too slow"))

    with pytest.raises(LLMError, match="timed out"):
        await client.complete(["a/one"], MESSAGES, max_tokens=800)


async def test_oversized_models_array_is_refused_before_the_request(
    client: OpenRouterClient,
) -> None:
    """Catch the cap locally rather than as an opaque 400 from the API."""
    too_many = [f"m/{i}" for i in range(MODELS_ARRAY_CAP + 1)]

    with pytest.raises(ValueError, match="cap"):
        await client.complete(too_many, MESSAGES, max_tokens=800)


async def test_empty_models_array_is_refused(client: OpenRouterClient) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        await client.complete([], MESSAGES, max_tokens=800)


@respx.mock
async def test_api_key_is_sent_as_a_bearer_token(client: OpenRouterClient) -> None:
    route = respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body()))

    await client.complete(["a/one"], MESSAGES, max_tokens=800)

    assert route.calls.last.request.headers["authorization"] == "Bearer test-key"


class TestPreviousErrors:
    """Which entries of a batch the server burned before giving up.

    OpenRouter walks a `models` array itself, so a batch failing says nothing
    about how far it got. `previous_errors` is the only report of that, and it
    arrives only on a failure: a success names the serving model and nothing
    about what it skipped.
    """

    @staticmethod
    def _body(*providers: str) -> dict[str, object]:
        return {
            "error": {
                "message": "busy",
                "code": 429,
                "metadata": {"previous_errors": [{"provider_name": p} for p in providers]},
            }
        }

    @respx.mock
    async def test_http_error_reports_the_providers_already_burned(self) -> None:
        respx.post(ENDPOINT).mock(
            return_value=httpx.Response(429, json=self._body("ZAI", "Google"))
        )
        async with OpenRouterClient("k") as client:
            with pytest.raises(LLMRateLimited) as caught:
                await client.complete(["a", "b", "c"], MESSAGES, max_tokens=1000)
        assert caught.value.tried == ["ZAI", "Google"]

    @respx.mock
    async def test_in_band_stream_error_reports_them_too(self) -> None:
        """The frame carries the metadata, so the stream path must not drop it."""
        frame = json.dumps(self._body("ZAI", "Google"))
        respx.post(ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                text=f"data: {frame}\n\n",
                headers={"content-type": "text/event-stream"},
            )
        )
        async with OpenRouterClient("k") as client:
            with pytest.raises(LLMRateLimited) as caught:
                async for _ in client.stream(["a", "b", "c"], MESSAGES, max_tokens=1000):
                    pass
        assert caught.value.tried == ["ZAI", "Google"]

    @respx.mock
    async def test_absent_metadata_is_an_empty_list_not_a_crash(self) -> None:
        respx.post(ENDPOINT).mock(
            return_value=httpx.Response(429, json={"error": {"message": "busy", "code": 429}})
        )
        async with OpenRouterClient("k") as client:
            with pytest.raises(LLMRateLimited) as caught:
                await client.complete(["a"], MESSAGES, max_tokens=1000)
        assert caught.value.tried == []


class TestCostAccounting:
    """usage.cost, which the budget in Phase 8 is counted from.

    Probed live 2026-09-02: the field arrives on both the buffered and the
    streamed path, and only when the request asks for it. Nothing here
    computes a cost from tokens and a rate, deliberately: the rate recorded in
    this repo's own documents was wrong by a factor of two for a week.
    """

    @respx.mock
    async def test_the_request_asks_for_accounting(self, client: OpenRouterClient) -> None:
        """Without this the response carries counts and no cost."""
        route = respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body()))

        await client.complete(["a/model"], MESSAGES, max_tokens=800)

        assert json.loads(route.calls[0].request.content)["usage"] == {"include": True}

    @respx.mock
    async def test_cost_is_read_from_the_response(self, client: OpenRouterClient) -> None:
        body = ok_body()
        body["usage"] = {**body["usage"], "cost": 9.75e-06}  # type: ignore[dict-item]
        respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=body))

        completion = await client.complete(["a/model"], MESSAGES, max_tokens=800)

        assert completion.cost == 9.75e-06

    @respx.mock
    async def test_a_missing_cost_is_none_not_zero(self, client: OpenRouterClient) -> None:
        """Unreported and free are different facts, and the budget treats them so."""
        respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body()))

        completion = await client.complete(["a/model"], MESSAGES, max_tokens=800)

        assert completion.cost is None

    @respx.mock
    async def test_a_free_model_reports_zero_and_that_survives(
        self, client: OpenRouterClient
    ) -> None:
        body = ok_body()
        body["usage"] = {**body["usage"], "cost": 0}  # type: ignore[dict-item]
        respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=body))

        completion = await client.complete(["a/model"], MESSAGES, max_tokens=800)

        assert completion.cost == 0.0
        assert completion.cost is not None


class TestProviderErrorEndings:
    """`finish_reason: "error"` ends a fragment, never an answer.

    Until 2026-11-23 any text that came before it was taken as the whole reply.
    Five gemini-4-carbon replies of 63 to 126 characters with no usage block
    are thought to have ended this way.
    """

    @staticmethod
    def _body(content: str | None, finish_reason: str) -> dict[str, object]:
        return {
            "model": "g/carbon",
            "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        }

    @respx.mock
    async def test_a_buffered_fragment_is_a_cut_off(self, client: OpenRouterClient) -> None:
        respx.post(ENDPOINT).mock(
            return_value=httpx.Response(200, json=self._body("Lemme check th", "error"))
        )
        with pytest.raises(LLMCutOff) as caught:
            await client.complete(["g/carbon"], MESSAGES, max_tokens=1000)
        assert caught.value.chars == len("Lemme check th")

    @respx.mock
    async def test_no_content_at_all_is_still_an_empty_completion(
        self, client: OpenRouterClient
    ) -> None:
        """The existing retry-once policy for a provider that sent nothing is unchanged."""
        respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=self._body(None, "error")))
        with pytest.raises(EmptyCompletion) as caught:
            await client.complete(["g/carbon"], MESSAGES, max_tokens=1000)
        assert caught.value.finish_reason == "error"

    @respx.mock
    async def test_a_whole_answer_carries_its_finish_reason(self, client: OpenRouterClient) -> None:
        respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body()))
        completion = await client.complete(["g/carbon"], MESSAGES, max_tokens=1000)
        assert completion.finish_reason == "stop"

    @staticmethod
    def _sse(*frames: dict[str, object]) -> httpx.Response:
        body = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    @respx.mock
    async def test_a_stream_yields_the_text_then_raises(self) -> None:
        """The text is already on screen; raising is what gets it marked cut short."""
        respx.post(ENDPOINT).mock(
            return_value=self._sse(
                {"model": "g/carbon", "choices": [{"delta": {"content": "Lemme check"}}]},
                {"model": "g/carbon", "choices": [{"delta": {}, "finish_reason": "error"}]},
            )
        )
        seen: list[str] = []
        async with OpenRouterClient("k") as client:
            with pytest.raises(LLMCutOff) as caught:
                async for event in client.stream(["g/carbon"], MESSAGES, max_tokens=1000):
                    if isinstance(event, ContentDelta):
                        seen.append(event.text)
        assert seen == ["Lemme check"]
        assert caught.value.chars == len("Lemme check")

    @respx.mock
    async def test_a_tool_call_ending_in_error_is_not_acted_on(self) -> None:
        """Its arguments may be half sent, so nothing searches on them."""
        call = {"index": 0, "id": "c1", "function": {"name": "web_search", "arguments": '{"qu'}}
        respx.post(ENDPOINT).mock(
            return_value=self._sse(
                {"model": "g/carbon", "choices": [{"delta": {"tool_calls": [call]}}]},
                {"model": "g/carbon", "choices": [{"delta": {}, "finish_reason": "error"}]},
            )
        )
        async with OpenRouterClient("k") as client:
            with pytest.raises(LLMCutOff):
                async for _ in client.stream(["g/carbon"], MESSAGES, max_tokens=1000):
                    pass


class TestTheSession:
    """A chat's requests name a session, so they stay where its prompt cache is."""

    def test_it_is_stable_for_a_chat_and_differs_between_chats(self) -> None:
        assert session_id(-1001) == session_id(-1001)
        assert session_id(-1001) != session_id(-1002)

    def test_it_carries_nothing_that_leads_back_to_the_chat(self) -> None:
        chat = -1001234567890
        assert str(abs(chat)) not in session_id(chat)
        assert len(session_id(chat)) <= 256  # OpenRouter's limit

    @respx.mock
    async def test_a_named_session_is_sent(self, client: OpenRouterClient) -> None:
        route = respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body()))

        await client.complete(["p/primary"], MESSAGES, max_tokens=800, session="chat-abc")

        assert json.loads(route.calls[0].request.content)["session_id"] == "chat-abc"

    @respx.mock
    async def test_without_one_none_is_sent(self, client: OpenRouterClient) -> None:
        route = respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=ok_body()))

        await client.complete(["p/primary"], MESSAGES, max_tokens=800)

        assert "session_id" not in json.loads(route.calls[0].request.content)


CREDITS = f"{BASE_URL}/credits"


@respx.mock
async def test_the_balance_is_bought_less_used(client: OpenRouterClient) -> None:
    route = respx.get(CREDITS).mock(
        return_value=httpx.Response(200, json={"data": {"total_credits": 35, "total_usage": 29.7}})
    )

    balance = await client.balance()

    assert balance.bought == 35.0
    assert balance.used == 29.7
    assert balance.left == pytest.approx(5.3)
    assert route.calls.last.request.headers["Authorization"] == "Bearer test-key"


@respx.mock
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(401, json={"error": {"message": "No auth"}}),
        httpx.Response(200, json={"data": {"total_credits": 35}}),
        httpx.Response(200, json={"data": {"total_credits": "lots", "total_usage": 1}}),
        httpx.Response(200, json=[]),
        httpx.Response(200, text="not json"),
    ],
)
async def test_an_unreadable_balance_is_a_typed_error(
    client: OpenRouterClient, response: httpx.Response
) -> None:
    respx.get(CREDITS).mock(return_value=response)

    with pytest.raises(LLMError):
        await client.balance()


@respx.mock
@pytest.mark.parametrize(
    "failure", [httpx.TimeoutException("too slow"), httpx.ConnectError("refused")]
)
async def test_a_failed_balance_read_is_a_typed_error(
    client: OpenRouterClient, failure: Exception
) -> None:
    respx.get(CREDITS).mock(side_effect=failure)

    with pytest.raises(LLMError):
        await client.balance()
