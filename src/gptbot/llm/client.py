"""OpenRouter transport: one POST, typed failures out.

Deliberately not the OpenAI SDK. This layer needs direct access to three things
the SDK abstracts away: the `retry-after` header, the `previous_errors` list
that says which models a batch already burned through, and the distinction
between an HTTP 429 and a 200 whose body carries a 429 error. OpenRouter uses
both forms for the same condition.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import secrets
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from gptbot.llm.billed import with_bill
from gptbot.llm.documents import NATIVE_PDF_PLUGIN, has_document
from gptbot.llm.errors import (
    EmptyCompletion,
    LLMBadRequest,
    LLMCutOff,
    LLMError,
    LLMPaymentRequired,
    LLMRateLimited,
)
from gptbot.llm.image import RESOLUTION, GeneratedImage, ImageGeneration, ImageRequest
from gptbot.llm.limits import MODELS_ARRAY_CAP
from gptbot.llm.search import (
    SEARCH_STEP_PROMPT,
    Citation,
    ToolCall,
    WebSearch,
    citations_from,
    tool_calls_from,
)
from gptbot.llm.stream import (
    ContentDelta,
    StreamError,
    StreamFinished,
    TokenUsage,
    limit_source,
    parse,
    previous_providers,
    served_by_provider,
)
from gptbot.llm.workspace import Workspace
from gptbot.log import get_logger

log = get_logger(__name__)

# The finish_reason OpenRouter reports when the provider failed mid-generation.
# Whatever arrived before it is a fragment, never an answer (see LLMCutOff).
FINISH_ERROR = "error"

BASE_URL = "https://openrouter.ai/api/v1"

# `content` is either a plain string or a list of content parts, which is how
# the API carries an image alongside text.
Message = dict[str, Any]
ReasoningEffort = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class Completion:
    """A successful reply, plus what it cost and who actually served it."""

    text: str
    model: str
    provider: str | None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_tokens: int

    # USD, as OpenRouter billed it. None when the response carried no cost,
    # which is not the same as free: a free model reports 0.0. Probed
    # 2026-09-02, it arrives on both the buffered and the streamed path.
    cost: float | None = None

    # Pages a searched answer drew on, and how many searches the turn ran.
    # Empty and zero on the ordinary turn that did not search.
    citations: tuple[Citation, ...] = ()
    web_searches: int = 0

    # Function calls the model made instead of answering: web_search or
    # generate_image, on a request that offered it. `text` is empty whenever
    # there are any.
    tool_calls: tuple[ToolCall, ...] = ()

    # The picture a turn drew, set by the chain on the answer that follows it.
    # Its cost is not in this completion's: it is recorded under its own kind.
    image: GeneratedImage | None = None

    # Files code execution wrote on a Claude turn (Phase 20), as Files API
    # IDs, for the handler to send after the reply and then delete.
    files: tuple[str, ...] = ()

    # The sandbox a Claude turn ran code in (Phase 43), for a follow-up.
    workspace: Workspace | None = None

    # Prompt tokens written to the cache. See TokenUsage.cache_write.
    cache_write_tokens: int = 0

    # Why the answering request stopped, in OpenRouter's vocabulary (Claude's
    # stop_reason is mapped onto it). Logged on `completion` and `replied`:
    # until 2026-11-23 it was logged only on an empty, so a reply that a
    # provider ended in error read in the log like any other.
    finish_reason: str | None = None

    # OpenRouter's ID for the generation, for GET /generation (llm/generations.py).
    generation_id: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def tokens(self) -> TokenUsage | None:
        """The streamed path's view of this usage, or None if none was reported.

        Zero prompt tokens counts as unreported, for the reason given on
        `TokenUsage.from_payload`: every request carries a system prompt.
        """
        if self.prompt_tokens <= 0:
            return None
        return TokenUsage(
            prompt=self.prompt_tokens,
            completion=self.completion_tokens,
            reasoning=self.reasoning_tokens,
            cached=self.cached_tokens,
            cost=self.cost,
            web_searches=self.web_searches,
            cache_write=self.cache_write_tokens,
        )


# Drawn at start-up and never stored or sent: what makes a session id stable
# for a chat between turns while carrying nothing that leads back to it. A
# restart draws a new one, which costs each chat one cold cache at most.
_SESSION_KEY = secrets.token_bytes(32)


@dataclass(frozen=True)
class Balance:
    """The OpenRouter account's prepaid credit, as `GET /credits` reports it."""

    bought: float
    used: float

    @property
    def left(self) -> float:
        return self.bought - self.used


# A balance or generation read is a side line, never worth a long wait.
BALANCE_TIMEOUT = 15.0


def session_id(chat_id: int) -> str:
    """The `session_id` a chat's requests carry, so they stay where their cache is.

    A prompt cache lives with one provider, and the primary is served by more
    than one (Google AI Studio and Google Vertex for gemini-4-carbon, with
    separate caches). OpenRouter keeps a conversation on one provider from its
    first request when the request names a session, and otherwise only after
    it has seen a cache hit. Live, before this: 21 of 92 carbon replies read
    the cache, and three replies in 90 seconds all missed, the first on
    Vertex and the next two on AI Studio, 45 seconds apart. So a provider
    change explains some misses and not all of them; probe.py's
    session_stickiness check found the same on 2026-09-22. This is the lever
    that costs nothing, and the live hit rate says whether it was enough. A
    keyed hash rather than the chat ID, which is nothing a provider needs.

    Inert on a request that carries a provider order: OpenRouter's caching
    docs say sticky routing is not used then (read 2026-12-02). With
    LLM_PREFER_FLEX on, every request to a model with a flex tier carries one,
    so it is the order, not the session, that decides where carbon is served.
    """
    digest = hmac.new(_SESSION_KEY, str(chat_id).encode(), hashlib.sha256).hexdigest()
    return f"chat-{digest[:32]}"


class OpenRouterClient:
    """Stateless wrapper over the chat completions endpoint.

    Owns no retry policy. Deciding what to do about a 429 belongs in chain.py,
    which knows about the model chain; this class only reports what happened.
    """

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._timeout = timeout
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> OpenRouterClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    @property
    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            # Identifies the app in OpenRouter's dashboard. Not a secret.
            "X-Title": "GPTBot",
        }

    async def complete(
        self,
        models: list[str],
        messages: list[Message],
        *,
        max_tokens: int,
        reasoning_effort: ReasoningEffort = "low",
        tools: list[dict[str, Any]] | None = None,
        session: str | None = None,
        provider_order: Sequence[str] = (),
    ) -> Completion:
        """Request a completion from the first model in `models` that answers.

        `models` is sent as OpenRouter's `models` array, which the server walks
        itself. The singular `model` field is never sent: an unrecognised ID
        there fails the whole request with a 400 before any fallback runs.

        `tools` is sent as given: web_search, generate_image or both, on an
        attempt the chain has already decided may be offered them.
        """
        payload = self._payload(
            models,
            messages,
            max_tokens,
            reasoning_effort,
            stream=False,
            tools=tools,
            session=session,
            provider_order=provider_order,
        )

        try:
            response = await self._http.post(
                f"{BASE_URL}/chat/completions", json=payload, headers=self._headers()
            )
        except httpx.TimeoutException as exc:
            raise LLMError(f"request timed out after {self._timeout}s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"transport failure: {exc}") from exc

        return self._parse(response, models)

    def _payload(
        self,
        models: list[str],
        messages: list[Message],
        max_tokens: int,
        reasoning_effort: ReasoningEffort,
        *,
        stream: bool,
        tools: list[dict[str, Any]] | None = None,
        plugins: list[dict[str, Any]] | None = None,
        session: str | None = None,
        provider_order: Sequence[str] = (),
    ) -> dict[str, Any]:
        if not models:
            raise ValueError("models must not be empty")
        if has_document(messages):
            # A PDF read whole (Phase 25): the engine pinned, and no flex order.
            # Probed 2026-11-25 on gemini-4-carbon, flex then standard took 18s
            # and 71s to answer one, standard routing 3.8s, for a saving of a
            # tenth of a cent.
            plugins = [*(plugins or []), NATIVE_PDF_PLUGIN]
            provider_order = ()
        if len(models) > MODELS_ARRAY_CAP:
            raise ValueError(
                f"models has {len(models)} entries, the API cap is {MODELS_ARRAY_CAP}. "
                "Batch the chain with llm.limits.batch_models."
            )
        payload: dict[str, Any] = {
            "models": models,
            "messages": messages,
            "max_tokens": max_tokens,
            # Never send reasoning.enabled=false: the primary rejects it with a 400.
            "reasoning_effort": reasoning_effort,
            # Without this the response carries token counts and no cost, and
            # the budget in Phase 8 has nothing to count. Verified by
            # probe.py::check_usage_accounting rather than assumed.
            "usage": {"include": True},
        }
        if stream:
            payload["stream"] = True
            # Ask for usage in the final frame, so a streamed reply is as
            # observable as a buffered one.
            payload["stream_options"] = {"include_usage": True}
        if tools:
            # The functions an attempt the chain decided may be offered them.
            # See llm/search.py and llm/image.py.
            payload["tools"] = tools
        if plugins:
            # The search itself, as OpenRouter's web plugin, on the request that
            # runs it and on no other.
            payload["plugins"] = plugins
        if session:
            # Keeps a chat's requests on the provider holding its cache. See
            # session_id below.
            payload["session_id"] = session
        if provider_order:
            # Endpoints to try first, falling back to the rest: a capacity
            # error on a flex tier becomes the standard endpoint, not a failure.
            payload["provider"] = {"order": list(provider_order), "allow_fallbacks": True}
        return payload

    async def stream(
        self,
        models: list[str],
        messages: list[Message],
        *,
        max_tokens: int,
        reasoning_effort: ReasoningEffort = "low",
        tools: list[dict[str, Any]] | None = None,
        session: str | None = None,
        provider_order: Sequence[str] = (),
    ) -> AsyncIterator[ContentDelta | StreamFinished]:
        """Yield the answer as it arrives.

        Errors are raised, not yielded, so a caller handles a streamed failure
        exactly as it handles a buffered one. An error before the first delta
        is therefore indistinguishable from a plain failed request, which is
        what makes retrying it safe.
        """
        payload = self._payload(
            models,
            messages,
            max_tokens,
            reasoning_effort,
            stream=True,
            tools=tools,
            session=session,
            provider_order=provider_order,
        )

        try:
            async with self._http.stream(
                "POST", f"{BASE_URL}/chat/completions", json=payload, headers=self._headers()
            ) as response:
                if response.status_code >= 400:
                    # The body is a plain JSON error, not a stream.
                    await response.aread()
                    self._raise_for_error(response)

                saw_content = False
                content_chars = 0
                async for event in parse(response.aiter_lines()):
                    if isinstance(event, StreamError):
                        raise self._error_from(
                            event.code,
                            event.message,
                            retry_after=None,
                            tried=list(event.tried),
                            source=event.limit_source,
                        )
                    if isinstance(event, ContentDelta):
                        saw_content = True
                        content_chars += len(event.text)
                        yield event
                    else:
                        # A turn that asked to search has no content either,
                        # and is not a failure: the chain runs the search.
                        if not saw_content and not event.tool_calls:
                            # Same failure as a buffered null-content response:
                            # the whole turn went to reasoning. Whether that is
                            # because the budget ran out or because the model
                            # stopped on its own is `finish_reason`, and the
                            # two want different remedies.
                            raise with_bill(
                                EmptyCompletion(
                                    "stream produced no content "
                                    f"(finish_reason={event.finish_reason})",
                                    finish_reason=event.finish_reason,
                                    reasoning_chars=event.reasoning_chars,
                                ),
                                event.model or models[0],
                                event.provider,
                                event.usage,
                            )
                        if event.finish_reason == FINISH_ERROR:
                            # Text that arrived is already on screen, so after
                            # it this is final and the handler says the reply
                            # was cut short. A tool call ending this way is as
                            # untrustworthy: its arguments may be half sent.
                            raise with_bill(
                                LLMCutOff(
                                    "stream ended in a provider error "
                                    f"after {content_chars} characters",
                                    chars=content_chars,
                                ),
                                event.model or models[0],
                                event.provider,
                                event.usage,
                            )
                        yield event
        except httpx.TimeoutException as exc:
            raise LLMError(f"stream timed out after {self._timeout}s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"stream transport failure: {exc}") from exc

    def _error_from(
        self,
        code: int | None,
        message: str,
        *,
        retry_after: float | None,
        resets_in: float | None = None,
        tried: list[str] | None = None,
        source: str | None = None,
    ) -> LLMError:
        if code == 402:
            return LLMPaymentRequired(
                message, limit_source=source, retry_after=retry_after, tried=tried
            )
        if code == 429:
            return LLMRateLimited(
                message, retry_after=retry_after, resets_in=resets_in, tried=tried
            )
        if code == 400:
            return LLMBadRequest(message, tried=tried)
        return LLMError(f"{message} (code {code})", tried=tried)

    def _raise_for_error(self, response: httpx.Response) -> None:
        try:
            body = response.json()
        except ValueError:
            raise LLMError(f"HTTP {response.status_code} with a non-JSON body") from None
        error = body.get("error") or {}
        code = error.get("code") or response.status_code
        message = error.get("message") or f"HTTP {response.status_code}"
        raise self._error_from(
            code,
            message,
            retry_after=self._retry_after(response, error),
            resets_in=self._resets_in(response),
            tried=previous_providers(error),
            source=limit_source(error),
        )

    def _parse(self, response: httpx.Response, models: list[str]) -> Completion:
        try:
            body: dict[str, Any] = response.json()
        except ValueError as exc:
            raise LLMError(f"non-JSON response, HTTP {response.status_code}") from exc

        # An error can arrive as an HTTP status or inside a 200 body. Both mean
        # the same thing, so both are normalised here.
        error = body.get("error") or {}
        code = error.get("code") or response.status_code

        if error or response.status_code >= 400:
            message = error.get("message") or f"HTTP {response.status_code}"
            raise self._error_from(
                code,
                message,
                retry_after=self._retry_after(response, error),
                resets_in=self._resets_in(response),
                tried=previous_providers(error),
                source=limit_source(error),
            )

        choices = body.get("choices") or []
        if not choices:
            raise EmptyCompletion("response carried no choices")

        choice = choices[0]
        reply = choice.get("message") or {}
        content = reply.get("content")
        finish_reason = choice.get("finish_reason")
        tool_calls = tool_calls_from(reply.get("tool_calls"))
        served_by = body.get("model") or models[0]
        provider = served_by_provider(body.get("provider"), body.get("service_tier"))
        usage = body.get("usage") or {}

        if not content and not tool_calls:
            # The signature failure: the whole turn went to reasoning. A turn
            # that asked to search has no content either, and is not a failure.
            reasoning = reply.get("reasoning") or ""
            raise with_bill(
                EmptyCompletion(
                    f"model returned no content (finish_reason={finish_reason})",
                    finish_reason=finish_reason,
                    reasoning_chars=len(reasoning),
                ),
                served_by,
                provider,
                usage,
            )
        if finish_reason == FINISH_ERROR:
            # A fragment, not an answer: the chain tries the next attempt.
            # Until 2026-11-23 a chime posted one (126 characters, no usage).
            raise with_bill(
                LLMCutOff(
                    f"model output ended in a provider error after {len(content or '')} characters",
                    chars=len(content or ""),
                ),
                served_by,
                provider,
                usage,
            )

        completion_details = usage.get("completion_tokens_details") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}

        return Completion(
            text=content or "",
            # Read from the response, never assumed from the request: with a
            # models array the server chooses which one answered.
            model=served_by,
            generation_id=body.get("id") if isinstance(body.get("id"), str) else None,
            provider=provider,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_tokens=int(completion_details.get("reasoning_tokens") or 0),
            cached_tokens=int(prompt_details.get("cached_tokens") or 0),
            cache_write_tokens=int(prompt_details.get("cache_write_tokens") or 0),
            # Not `or 0`: a missing cost and a free reply are different facts
            # and the budget treats them differently.
            cost=None if usage.get("cost") is None else float(usage["cost"]),
            citations=tuple(dict.fromkeys(citations_from(reply.get("annotations")))),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
        )

    async def search(
        self,
        model: str,
        query: str,
        *,
        search: WebSearch,
        max_tokens: int,
        provider_order: Sequence[str] = (),
    ) -> tuple[list[Citation], TokenUsage | None]:
        """Run one web search through `model`, returning its pages and its cost.

        A request of its own, carrying the web plugin, whose reply is thrown
        away: only the plugin's annotations are used, and they arrive whether
        or not the model wrote anything useful. Measured 2026-09-15, Exa
        returned five pages with their text this way for $0.007. Raises the
        same typed errors as `complete`, so the caller decides what a failed
        search means for the turn.
        """
        payload = self._payload(
            [model],
            [
                {"role": "system", "content": SEARCH_STEP_PROMPT},
                {"role": "user", "content": query},
            ],
            max_tokens,
            "low",
            stream=False,
            plugins=[search.plugin()],
            provider_order=provider_order,
        )
        try:
            response = await self._http.post(
                f"{BASE_URL}/chat/completions", json=payload, headers=self._headers()
            )
        except httpx.TimeoutException as exc:
            raise LLMError(f"search timed out after {self._timeout}s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"search transport failure: {exc}") from exc

        try:
            body: dict[str, Any] = response.json()
        except ValueError as exc:
            raise LLMError(f"non-JSON search response, HTTP {response.status_code}") from exc
        error = body.get("error") or {}
        if error or response.status_code >= 400:
            raise self._error_from(
                error.get("code") or response.status_code,
                error.get("message") or f"HTTP {response.status_code}",
                retry_after=self._retry_after(response, error),
                resets_in=self._resets_in(response),
                tried=previous_providers(error),
                source=limit_source(error),
            )
        choices = body.get("choices") or []
        reply = (choices[0].get("message") or {}) if choices else {}
        citations = list(dict.fromkeys(citations_from(reply.get("annotations"))))
        return citations, TokenUsage.from_payload(body.get("usage") or {})

    async def generate_image(
        self, image: ImageGeneration, request: ImageRequest, *, reference: str | None = None
    ) -> GeneratedImage:
        """Draw one picture with `image.model`, or edit `reference`, a data URL.

        OpenRouter's /images endpoint rather than chat completions: it takes a
        prompt and returns the picture as base64 with the usage beside it, and
        bills all or nothing, so a failure here cost nothing. Raises the same
        typed errors as `complete`, so the caller decides what a failed picture
        means for the turn.
        """
        payload: dict[str, Any] = {
            "model": image.model,
            "prompt": request.prompt,
            "resolution": RESOLUTION,
            "aspect_ratio": request.aspect_ratio,
            "n": 1,
        }
        if reference is not None:
            payload["input_references"] = [{"type": "image_url", "image_url": {"url": reference}}]
        try:
            response = await self._http.post(
                f"{BASE_URL}/images", json=payload, headers=self._headers()
            )
        except httpx.TimeoutException as exc:
            raise LLMError(f"image timed out after {self._timeout}s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"image transport failure: {exc}") from exc

        try:
            body = response.json()
        except ValueError as exc:
            raise LLMError(f"non-JSON image response, HTTP {response.status_code}") from exc
        if not isinstance(body, dict):
            raise LLMError(f"unexpected image response, HTTP {response.status_code}")
        error = body.get("error") or {}
        if error or response.status_code >= 400:
            raise self._error_from(
                error.get("code") or response.status_code,
                error.get("message") or f"HTTP {response.status_code}",
                retry_after=self._retry_after(response, error),
                resets_in=self._resets_in(response),
                tried=previous_providers(error),
                source=limit_source(error),
            )
        items = [item for item in body.get("data") or [] if isinstance(item, dict)]
        encoded = items[0].get("b64_json") if items else None
        if not isinstance(encoded, str) or not encoded:
            raise LLMError("the image response carried no picture")
        try:
            # Plain base64 as measured; a data URL prefix is tolerated, not expected.
            data = base64.b64decode(encoded.rpartition("base64,")[2], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise LLMError("the image response carried an unreadable picture") from exc
        media_type = items[0].get("media_type")
        usage = body.get("usage") or {}
        return GeneratedImage(
            data=data,
            media_type=media_type
            if isinstance(media_type, str) and media_type.startswith("image/")
            else "image/png",
            model=image.model,
            prompt=request.prompt,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cost=None if usage.get("cost") is None else float(usage["cost"]),
            edited=reference is not None,
        )

    async def balance(self) -> Balance:
        """The account's prepaid credit: bought and used, in dollars.

        `GET /credits`, which bills nothing and works with the bot's own key
        (read 2026-12-02). For the owner's direct messages only, never a group:
        the bot's own budget is counted from `usage`, and this is the money
        actually left in the account. Raises LLMError on any failure.
        """
        try:
            response = await self._http.get(
                f"{BASE_URL}/credits", headers=self._headers(), timeout=BALANCE_TIMEOUT
            )
        except httpx.TimeoutException as exc:
            raise LLMError(f"balance timed out after {BALANCE_TIMEOUT}s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"balance transport failure: {exc}") from exc
        if response.status_code >= 400:
            raise LLMError(f"balance unreadable, HTTP {response.status_code}")
        try:
            data = response.json().get("data") or {}
            return Balance(bought=float(data["total_credits"]), used=float(data["total_usage"]))
        except (ValueError, AttributeError, KeyError, TypeError) as exc:
            raise LLMError("balance response unreadable") from exc

    async def generation(self, generation_id: str) -> dict[str, Any] | None:
        """OpenRouter's record of one generation, or None while it is not there yet.

        `GET /generation`, which bills nothing: latency, generation time, and
        every upstream attempt with its provider, status, latency and routed
        tier. A 404 is taken as not recorded yet, so the caller can ask again.
        Raises LLMError on any other failure.
        """
        try:
            response = await self._http.get(
                f"{BASE_URL}/generation",
                params={"id": generation_id},
                headers=self._headers(),
                timeout=BALANCE_TIMEOUT,
            )
        except httpx.TimeoutException as exc:
            raise LLMError(f"generation read timed out after {BALANCE_TIMEOUT}s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"generation read transport failure: {exc}") from exc
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise LLMError(f"generation unreadable, HTTP {response.status_code}")
        try:
            data = response.json().get("data")
        except (ValueError, AttributeError) as exc:
            raise LLMError("generation response unreadable") from exc
        if not isinstance(data, dict):
            raise LLMError("generation response carried no record")
        return data

    @staticmethod
    def _resets_in(response: httpx.Response) -> float | None:
        """Seconds until the limit that was hit clears, from X-RateLimit-Reset.

        The header's format is not documented: it has been seen as a Unix
        timestamp in milliseconds, as one in seconds, and as a plain delta. All
        three are accepted and normalised to seconds from now, because guessing
        wrong in either direction is worse than accepting all of them. A
        millisecond timestamp read as seconds would land tens of thousands of
        years out, so the magnitudes cannot be confused.

        Negative results are clamped to zero: a reset in the past means the
        limit has already cleared, not that time runs backwards.
        """
        header = response.headers.get("x-ratelimit-reset")
        if not header:
            return None
        try:
            value = float(header)
        except ValueError:
            return None

        now = time.time()
        if value > 1e11:  # milliseconds since the epoch
            seconds = value / 1000.0 - now
        elif value > 1e9:  # seconds since the epoch
            seconds = value - now
        else:  # already a delta
            seconds = value
        return max(0.0, seconds)

    @staticmethod
    def _retry_after(response: httpx.Response, error: dict[str, Any]) -> float | None:
        """The server's own hint about when to come back, if it sent one."""
        header = response.headers.get("retry-after")
        if header:
            try:
                return float(header)
            except ValueError:
                pass
        metadata = error.get("metadata") or {}
        raw = metadata.get("retry_after")
        if isinstance(raw, int | float):
            return float(raw)
        return None
