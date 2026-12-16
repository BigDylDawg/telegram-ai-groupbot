"""SSE parsing. The keepalive handling is the part that matters."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from gptbot.llm.stream import ContentDelta, StreamError, StreamFinished, TokenUsage, parse


async def lines_from(*lines: str) -> AsyncIterator[str]:
    for line in lines:
        yield line


def frame(**kwargs: object) -> str:
    return "data: " + json.dumps(kwargs)


def delta(text: str) -> str:
    return frame(model="p/primary", choices=[{"delta": {"content": text}}])


async def collect(*lines: str) -> list[object]:
    return [event async for event in parse(lines_from(*lines))]


async def test_content_deltas_are_yielded_in_order() -> None:
    events = await collect(delta("Hello"), delta(" world"), "data: [DONE]")
    assert [e.text for e in events if isinstance(e, ContentDelta)] == ["Hello", " world"]


async def test_keepalive_comments_are_skipped() -> None:
    """The probe saw four of these before the first token. Parsing one crashes."""
    events = await collect(
        ": OPENROUTER PROCESSING",
        ": OPENROUTER PROCESSING",
        delta("hi"),
        ": OPENROUTER PROCESSING",
        "data: [DONE]",
    )
    assert [e.text for e in events if isinstance(e, ContentDelta)] == ["hi"]


async def test_blank_lines_are_skipped() -> None:
    events = await collect("", delta("hi"), "", "data: [DONE]")
    assert len([e for e in events if isinstance(e, ContentDelta)]) == 1


async def test_reasoning_deltas_are_not_shown() -> None:
    """Reasoning cannot be disabled on the primary. Showing it would fill the chat."""
    events = await collect(
        frame(choices=[{"delta": {"reasoning": "let me think about this"}}]),
        delta("the answer"),
        "data: [DONE]",
    )
    assert [e.text for e in events if isinstance(e, ContentDelta)] == ["the answer"]


async def test_error_frame_inside_a_stream_is_reported() -> None:
    events = await collect(delta("partial"), frame(error={"message": "busy", "code": 429}))
    errors = [e for e in events if isinstance(e, StreamError)]
    assert errors and errors[0].code == 429


async def test_error_frame_stops_the_stream() -> None:
    events = await collect(frame(error={"message": "x", "code": 500}), delta("never seen"))
    assert not [e for e in events if isinstance(e, ContentDelta)]


async def test_malformed_frame_is_skipped_not_fatal() -> None:
    events = await collect("data: {not json", delta("survived"), "data: [DONE]")
    assert [e.text for e in events if isinstance(e, ContentDelta)] == ["survived"]


async def test_final_event_carries_metadata() -> None:
    events = await collect(
        delta("hi"),
        frame(
            model="p/primary",
            provider="Stealth",
            choices=[{"delta": {}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 5},
        ),
        "data: [DONE]",
    )
    finished = events[-1]
    assert isinstance(finished, StreamFinished)
    assert finished.model == "p/primary"
    assert finished.finish_reason == "stop"
    assert finished.usage == {"prompt_tokens": 5}


async def test_empty_stream_still_finishes() -> None:
    events = await collect("data: [DONE]")
    assert len(events) == 1
    assert isinstance(events[0], StreamFinished)


async def test_done_terminates_before_later_frames() -> None:
    events = await collect(delta("a"), "data: [DONE]", delta("after done"))
    assert [e.text for e in events if isinstance(e, ContentDelta)] == ["a"]


def reasoning(text: str) -> str:
    return frame(model="p/primary", choices=[{"delta": {"reasoning": text}}])


class TestReasoningIsCountedButNeverYielded:
    """Reasoning must not reach a chat, but its size has to reach the log.

    A completion carrying 8000 characters of thinking and no content is a very
    different failure from one the provider returned empty, and without this
    the two are indistinguishable after the fact.
    """

    async def test_reasoning_deltas_are_not_content(self) -> None:
        events = await collect(reasoning("thinking"), delta("hi"), "data: [DONE]")
        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["hi"]

    async def test_reasoning_length_reaches_the_final_frame(self) -> None:
        events = await collect(reasoning("12345"), reasoning("678"), "data: [DONE]")
        finished = next(e for e in events if isinstance(e, StreamFinished))
        assert finished.reasoning_chars == 8

    async def test_no_reasoning_counts_zero(self) -> None:
        events = await collect(delta("hi"), "data: [DONE]")
        finished = next(e for e in events if isinstance(e, StreamFinished))
        assert finished.reasoning_chars == 0


class TestTokenUsageFromTheUsageFrame:
    """Reasoning is billed and invisible, so it has to be read, never inferred.

    It is part of `completion_tokens`, not additional to it, and bills at the
    completion rate. Measured on gemini-3.7-flash at high effort: 920 reasoning
    tokens behind 163 visible ones, 85% of the completion the user never sees
    and no estimate of the rendered text can reach.
    """

    async def test_reasoning_and_cached_are_read_from_the_frame(self) -> None:
        events = await collect(
            delta("hi"),
            frame(
                choices=[{"delta": {}, "finish_reason": "stop"}],
                usage={
                    "prompt_tokens": 16007,
                    "completion_tokens": 1083,
                    "completion_tokens_details": {"reasoning_tokens": 920},
                    "prompt_tokens_details": {"cached_tokens": 11824},
                },
            ),
            "data: [DONE]",
        )
        tokens = next(e for e in events if isinstance(e, StreamFinished)).tokens
        assert tokens is not None
        assert tokens.completion == 1083
        assert tokens.reasoning == 920
        assert tokens.cached == 11824
        # The part the user actually saw, which is what `chars` reflects.
        assert tokens.visible == 163

    async def test_no_usage_frame_yields_no_counts(self) -> None:
        """The caller estimates in this case, and must be able to tell."""
        events = await collect(delta("hi"), "data: [DONE]")
        assert next(e for e in events if isinstance(e, StreamFinished)).tokens is None

    async def test_a_reply_with_no_reasoning_reports_zero(self) -> None:
        events = await collect(
            delta("hi"),
            frame(
                choices=[{"delta": {}, "finish_reason": "stop"}],
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            ),
            "data: [DONE]",
        )
        tokens = next(e for e in events if isinstance(e, StreamFinished)).tokens
        assert tokens is not None
        assert tokens.reasoning == 0
        assert tokens.visible == tokens.completion

    async def test_visible_never_goes_negative(self) -> None:
        """A provider reporting more reasoning than completion must not underflow."""
        events = await collect(
            frame(
                choices=[{"delta": {}, "finish_reason": "stop"}],
                usage={
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "completion_tokens_details": {"reasoning_tokens": 40},
                },
            ),
            "data: [DONE]",
        )
        tokens = next(e for e in events if isinstance(e, StreamFinished)).tokens
        assert tokens is not None
        assert tokens.visible == 0


class TestStreamedCost:
    """The stream's final usage frame carries cost too, verified live."""

    def test_cost_is_read_from_the_usage_frame(self) -> None:
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "cost": 9.75e-06}
        assert TokenUsage.from_payload(usage) is not None
        parsed = TokenUsage.from_payload(usage)
        assert parsed is not None and parsed.cost == 9.75e-06

    def test_a_frame_without_cost_gives_none_not_zero(self) -> None:
        parsed = TokenUsage.from_payload({"prompt_tokens": 10, "completion_tokens": 5})
        assert parsed is not None and parsed.cost is None

    def test_a_free_model_reporting_zero_is_kept_as_zero(self) -> None:
        parsed = TokenUsage.from_payload({"prompt_tokens": 1, "completion_tokens": 1, "cost": 0})
        assert parsed is not None and parsed.cost == 0.0

    def test_a_frame_reporting_zero_prompt_tokens_is_no_report(self) -> None:
        """Seen live on a paid model: 0 in, 0 out, cost 0, for a real reply.

        Every request carries a system prompt, so zero is not a measurement.
        """
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0}
        assert TokenUsage.from_payload(usage) is None


async def test_two_calls_in_one_response_stay_two() -> None:
    """The shape gemini-4-carbon streamed, probed 2026-11-24: per call, a fragment
    carrying index, id and name, then one carrying index and the arguments."""

    def fragment(index: int, **fields: object) -> str:
        return frame(
            model="google/gemini-4-carbon",
            choices=[{"delta": {"tool_calls": [{"index": index, **fields}]}}],
        )

    events = await collect(
        fragment(0, id="call_a", type="function", function={"name": "web_search"}),
        fragment(0, function={"arguments": '{"query":"current weather in Tokyo"}'}),
        fragment(1, id="call_b", type="function", function={"name": "web_search"}),
        fragment(1, function={"arguments": '{"query":"most recent Formula 1 race winner"}'}),
        frame(
            model="google/gemini-4-carbon", choices=[{"delta": {}, "finish_reason": "tool_calls"}]
        ),
        "data: [DONE]",
    )

    done = events[-1]
    assert isinstance(done, StreamFinished)
    assert [(call.id, call.name, call.arguments) for call in done.tool_calls] == [
        ("call_a", "web_search", '{"query":"current weather in Tokyo"}'),
        ("call_b", "web_search", '{"query":"most recent Formula 1 race winner"}'),
    ]


async def test_a_non_default_tier_is_named_with_the_provider() -> None:
    """Flex and standard name the same provider; only the tier says which billed."""
    events = await collect(
        frame(model="p/primary", provider="Google AI Studio", service_tier="flex", choices=[]),
        delta("hi"),
        "data: [DONE]",
    )
    done = events[-1]
    assert isinstance(done, StreamFinished)
    assert done.provider == "Google AI Studio/flex"


async def test_the_default_tier_is_the_provider_alone() -> None:
    events = await collect(
        frame(model="p/primary", provider="Google AI Studio", service_tier="default", choices=[]),
        delta("hi"),
        "data: [DONE]",
    )
    done = events[-1]
    assert isinstance(done, StreamFinished)
    assert done.provider == "Google AI Studio"


async def test_the_generation_id_is_kept() -> None:
    """For GET /generation, when a reply is worth explaining (llm/generations.py)."""
    events = await collect(
        frame(id="gen-9", model="m", choices=[{"delta": {"content": "hi"}}]),
        frame(id="gen-9", choices=[{"delta": {}, "finish_reason": "stop"}]),
        "data: [DONE]",
    )

    finished = events[-1]
    assert isinstance(finished, StreamFinished)
    assert finished.generation_id == "gen-9"
