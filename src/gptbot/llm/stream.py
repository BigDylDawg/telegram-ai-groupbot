"""Server-sent events from the chat completions endpoint.

Two things about OpenRouter's stream are easy to get wrong, and both were
observed directly by scripts/probe.py rather than assumed:

1. The stream is padded with `: OPENROUTER PROCESSING` comment lines while the
   upstream model is still thinking. They are SSE comments, not data, and
   feeding one to a JSON parser is an immediate crash. A run of them is normal:
   the probe saw four before the first real token.
2. An error can arrive inside an otherwise healthy stream, as a `data:` frame
   carrying an `error` object rather than a `choices` array. A parser that only
   looks for choices treats that as an empty stream and reports nothing useful.

A turn that asks to search adds a third: the model's `web_search` call arrives
as `tool_calls` fragments on the deltas, with no content at all, and has to be
reassembled by index. It is collected here and never rendered.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from gptbot.llm.search import Citation, ToolCall, citations_from
from gptbot.llm.workspace import Workspace

DONE = "[DONE]"


@dataclass(frozen=True)
class ContentDelta:
    """A fragment of the answer."""

    text: str
    # The first words of another Claude model, carrying on a reply the first
    # one declined to finish, its last words already on screen and cut off
    # anywhere, mid-word included. See core/streaming.py `taken_over`.
    takes_over: bool = False
    # The pages this text was drawn from, where the model said. Claude's only.
    sources: tuple[Citation, ...] = ()


# What a reply is doing while it writes nothing: running code in Claude's
# sandbox, searching the web, reading a page, or thinking because it was asked to.
Work = Literal["code", "search", "read", "think", "history"]


@dataclass(frozen=True)
class Working:
    """A tool has started. Nothing of the answer, and not output: a retry is still safe."""

    kind: Work


@dataclass(frozen=True)
class StreamError:
    """An error frame delivered inside the stream."""

    message: str
    code: int | None
    # Providers the server already burned in this request. See LLMError.tried.
    tried: tuple[str, ...] = ()
    # Which limit refused it, on a 402. See LLMPaymentRequired.
    limit_source: str | None = None


@dataclass(frozen=True)
class TokenUsage:
    """What a completion actually cost, as the server reported it.

    `reasoning` is part of `completion`, not additional to it, and bills at the
    completion rate. That is the whole reason this type exists: a reply whose
    visible text is 169 tokens can be billed for 1083, and nothing in the
    rendered answer, its character count, or a local estimate can show that.
    """

    prompt: int
    completion: int
    reasoning: int
    cached: int

    # USD for this generation, from the stream's final usage frame. None when
    # the frame carried no cost, which is not the same as a free reply.
    cost: float | None = None

    # Searches the turn ran successfully. Their fee is already inside `cost`:
    # this is the count, for the log, since a searched reply costs several times
    # an unsearched one and nothing else in the line would say why.
    web_searches: int = 0

    # Prompt tokens this request wrote to the prompt cache, where the provider
    # says (OpenRouter's prompt_tokens_details.cache_write_tokens, Claude's
    # cache_creation_input_tokens). With `cached` it tells a miss on a cache
    # that exists from one never written.
    cache_write: int = 0

    @property
    def visible(self) -> int:
        """Completion tokens the user actually saw."""
        return max(self.completion - self.reasoning, 0)

    def plus(self, other: TokenUsage | None) -> TokenUsage:
        """This usage with another request's added, for a turn that took several.

        Costs add where they are known. A request that reported none adds
        nothing rather than making the whole turn's cost None, since the budget
        can only ever count what was measured.
        """
        if other is None:
            return self
        costs = [cost for cost in (self.cost, other.cost) if cost is not None]
        return TokenUsage(
            prompt=self.prompt + other.prompt,
            completion=self.completion + other.completion,
            reasoning=self.reasoning + other.reasoning,
            cached=self.cached + other.cached,
            cost=sum(costs) if costs else None,
            web_searches=self.web_searches + other.web_searches,
            cache_write=self.cache_write + other.cache_write,
        )

    @classmethod
    def from_payload(cls, usage: dict[str, Any]) -> TokenUsage | None:
        """None when the stream reported no usage, so the caller estimates.

        A frame claiming zero prompt tokens counts as no report. Every request
        carries at least the system prompt, so zero is not a measurement.
        Seen 2026-09-06 on a paid model: a real seven-character reply whose
        frame said 0 in, 0 out, cost 0, and it was stored as a measured free
        reply the budget could never see.
        """
        if not usage or not int(usage.get("prompt_tokens") or 0):
            return None
        completion_details = usage.get("completion_tokens_details") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        # Only the Claude client reports this: its search runs inside the
        # request, so the count arrives with the usage rather than from the
        # chain's own search step. OpenRouter usage has no such key.
        server_tools = usage.get("server_tool_use") or {}
        return cls(
            prompt=int(usage.get("prompt_tokens") or 0),
            completion=int(usage.get("completion_tokens") or 0),
            reasoning=int(completion_details.get("reasoning_tokens") or 0),
            cached=int(prompt_details.get("cached_tokens") or 0),
            cost=None if usage.get("cost") is None else float(usage["cost"]),
            web_searches=int(server_tools.get("web_search_requests") or 0),
            cache_write=int(prompt_details.get("cache_write_tokens") or 0),
        )


def combined_usage(*usages: TokenUsage | None) -> TokenUsage | None:
    """Every reported usage added together, or None if none was reported."""
    total: TokenUsage | None = None
    for usage in usages:
        if usage is not None:
            total = usage if total is None else total.plus(usage)
    return total


@dataclass(frozen=True)
class StreamFinished:
    """The final frame, carrying whatever metadata the stream reported."""

    model: str | None
    provider: str | None
    finish_reason: str | None
    usage: dict[str, Any]

    @property
    def tokens(self) -> TokenUsage | None:
        """This request's usage plus the turn's earlier requests, or None if unreported.

        None when this request's own frame is missing, even if earlier ones
        reported: the caller then estimates the whole turn and says so, rather
        than presenting a partial measurement as a complete one.
        """
        measured = TokenUsage.from_payload(self.usage)
        return None if measured is None else measured.plus(self.prior)

    # Reasoning is never rendered, but whether any arrived is the difference
    # between "the model produced nothing" and "the model produced only
    # thinking". An empty completion reads identically in the log otherwise.
    reasoning_chars: int = 0

    # Pages a searched answer drew on. Set by the chain on the answer that
    # follows a search; empty whenever nothing searched, which is most turns.
    citations: tuple[Citation, ...] = ()

    # Function calls the model made instead of answering, reassembled from
    # their fragments. Only ever web_search, on a request that offered it.
    tool_calls: tuple[ToolCall, ...] = ()

    # Files code execution wrote on a Claude turn (Phase 20), as Files API
    # IDs, as on Completion.
    files: tuple[str, ...] = ()

    # The sandbox a Claude turn ran code in (Phase 43), as on Completion.
    workspace: Workspace | None = None

    # Usage of the requests that came before this one in the same turn: the
    # call that asked to search, and the search. Folded into `tokens`.
    prior: TokenUsage | None = None

    # OpenRouter's ID for the generation, for GET /generation (llm/generations.py).
    generation_id: str | None = None


StreamEvent = ContentDelta | StreamError | StreamFinished


def served_by_provider(provider: object, service_tier: object) -> str | None:
    """The provider a response names, with its service tier when not the standard one.

    "Google AI Studio/flex" rather than a field of its own: the tier is what
    LLM_PREFER_FLEX chooses between, and flex and standard name the
    same provider, so without it a stored row could not say which one billed.
    OpenRouter reports Google's standard tier as "default".
    """
    if not isinstance(provider, str) or not provider:
        return None
    if isinstance(service_tier, str) and service_tier and service_tier != "default":
        return f"{provider}/{service_tier}"
    return provider


def previous_providers(error: dict[str, Any]) -> list[str]:
    """Provider names from `error.metadata.previous_errors`, newest last.

    OpenRouter reports these only on a failure, so a batch that succeeds says
    nothing about which entries it skipped. Shared with the buffered path so
    both report the same field.
    """
    previous = (error.get("metadata") or {}).get("previous_errors") or []
    names: list[str] = []
    for entry in previous:
        if not isinstance(entry, dict):
            continue
        name = entry.get("provider_name") or entry.get("model")
        if name:
            names.append(str(name))
    return names


def limit_source(error: dict[str, Any]) -> str | None:
    """`error.metadata.limit_source`: which limit a 402 ran into, when the server says."""
    source = (error.get("metadata") or {}).get("limit_source")
    return source if isinstance(source, str) else None


async def parse(lines: AsyncIterator[str]) -> AsyncIterator[StreamEvent]:
    """Turn raw SSE lines into events.

    Reasoning deltas are dropped rather than displayed. They are the model's
    scratchpad, they can be long, and on the primary model they cannot be
    switched off, so showing them would fill the chat with thinking-out-loud.
    """
    model: str | None = None
    provider: str | None = None
    generation_id: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    reasoning_chars = 0
    citations: list[Citation] = []
    # Tool call fragments by index: the id and name arrive once, the arguments
    # in pieces that only make sense joined.
    calls: dict[int, dict[str, str]] = {}

    async for raw in lines:
        line = raw.strip()
        if not line or line.startswith(":"):
            # Blank separator or a keepalive comment. Never JSON.
            continue
        if not line.startswith("data:"):
            continue

        payload = line[len("data:") :].strip()
        if payload == DONE:
            break

        try:
            frame = json.loads(payload)
        except ValueError:
            # A truncated frame is not worth killing the reply over.
            continue

        error = frame.get("error")
        if error:
            yield StreamError(
                message=error.get("message") or "stream error",
                code=error.get("code"),
                tried=tuple(previous_providers(error)),
                limit_source=limit_source(error),
            )
            return

        model = frame.get("model") or model
        if isinstance(frame.get("id"), str):
            generation_id = frame["id"]
        provider = served_by_provider(frame.get("provider"), frame.get("service_tier")) or provider

        for choice in frame.get("choices") or []:
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning")
            if reasoning:
                # Counted, never yielded: rule is that reasoning deltas do not
                # reach a chat.
                reasoning_chars += len(reasoning)
            citations.extend(citations_from(delta.get("annotations")))
            for fragment in delta.get("tool_calls") or []:
                if not isinstance(fragment, dict):
                    continue
                index = fragment.get("index")
                slot = calls.setdefault(
                    index if isinstance(index, int) else 0, {"id": "", "name": "", "arguments": ""}
                )
                slot["id"] = str(fragment.get("id") or slot["id"])
                function = fragment.get("function") or {}
                slot["name"] = str(function.get("name") or slot["name"])
                slot["arguments"] += str(function.get("arguments") or "")
            content = delta.get("content")
            if content:
                yield ContentDelta(content)

        if frame.get("usage"):
            usage = frame["usage"]

    yield StreamFinished(
        model=model,
        provider=provider,
        finish_reason=finish_reason,
        usage=usage,
        reasoning_chars=reasoning_chars,
        citations=tuple(dict.fromkeys(citations)),
        tool_calls=tuple(
            ToolCall(id=slot["id"] or None, name=slot["name"] or None, arguments=slot["arguments"])
            for _, slot in sorted(calls.items())
        ),
        generation_id=generation_id,
    )
