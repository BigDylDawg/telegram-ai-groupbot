"""Which Claude models can be chosen, and what each one is sent (Phase 42).

The listing is the Models API's shape, served by a mock transport.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest

from gptbot import bot
from gptbot.handlers import chat as chat_handler
from gptbot.llm.claude import (
    BASIC_FETCH_TOOL_TYPE,
    BASIC_SEARCH_TOOL_TYPE,
    CLAUDE_PRICES,
    CODE_TOOL_TYPE,
    FALLBACKS_BETA,
    FETCH_TOOL_TYPE,
    SEARCH_TOOL_TYPE,
    ClaudeClient,
    claude_cost,
)
from gptbot.llm.claude_models import matching, named
from gptbot.llm.errors import LLMError
from gptbot.llm.search import SEARCH_TOOL
from gptbot.llm.stream import ContentDelta
from tests.unit.claude_listing import LISTING, knowing_client, listed, page
from tests.unit.test_claude_client import (
    MESSAGES,
    Server,
    collect,
    events_for,
    message,
    sse,
    text,
)

HAIKU_45 = "anthropic:claude-haiku-4-5-20251001"


async def sent(model: str, effort: str, **options: Any) -> dict[str, Any]:
    """The request body `model` is sent by a client that has read the listing."""
    server = Server(message([text("ok")], model=model.removeprefix("anthropic:")))
    client = await knowing_client(server, web_fetch=True, code_execution=True)
    await client.complete(model, MESSAGES, max_tokens=2000, effort=effort, **options)
    return server.requests[0]


class TestTheRequestFitsTheModel:
    async def test_a_model_is_sent_the_effort_asked_for(self) -> None:
        body = await sent("anthropic:claude-fable-5-2", "xhigh")
        assert body["output_config"] == {"effort": "xhigh"}

    async def test_a_level_the_model_lacks_becomes_the_nearest_below(self) -> None:
        """Sonnet 4.6 answers 400 to xhigh, which would lose every one of its turns."""
        body = await sent("anthropic:claude-sonnet-4-6", "xhigh")
        assert body["output_config"] == {"effort": "high"}

    async def test_a_model_without_effort_is_sent_none(self) -> None:
        body = await sent(HAIKU_45, "medium")
        assert "output_config" not in body
        assert "thinking" not in body

    async def test_structured_output_survives_without_an_effort(self) -> None:
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        body = await sent(HAIKU_45, "medium", output_schema=schema)
        assert "effort" not in body["output_config"]
        assert body["output_config"]["format"]["type"] == "json_schema"

    async def test_thinking_is_asked_for_where_it_can_be(self) -> None:
        """Opus 4.6 to 4.8 and Sonnet 4.6 do not think at all unless asked."""
        body = await sent("anthropic:claude-sonnet-4-6", "medium")
        assert body["thinking"] == {"type": "adaptive"}

    async def test_only_a_model_with_fallbacks_asks_for_one(self) -> None:
        assert (await sent("anthropic:claude-opus-5-5", "medium"))["fallbacks"] == "default"
        assert "fallbacks" not in await sent("anthropic:claude-sonnet-4-6", "medium")

    async def test_the_web_tools_match_the_model(self) -> None:
        """Haiku 4.5 refuses the newer ones, checked by counting tokens on 2026-12-15."""
        new = await sent("anthropic:claude-opus-5-5", "medium", tools=[SEARCH_TOOL])
        old = await sent(HAIKU_45, "medium", tools=[SEARCH_TOOL])
        assert {SEARCH_TOOL_TYPE, FETCH_TOOL_TYPE} <= {t.get("type") for t in new["tools"]}
        assert [t.get("type") for t in old["tools"]] == [
            BASIC_SEARCH_TOOL_TYPE,
            BASIC_FETCH_TOOL_TYPE,
        ]
        assert CODE_TOOL_TYPE in {t.get("type") for t in new["tools"]}

    async def test_thinking_text_is_never_shown(self) -> None:
        """The 4.6 models return a summary of it unless told not to."""
        final = message([{"type": "thinking"}, text("Hello.")], model="claude-sonnet-4-6")
        events = events_for(final)
        events.insert(
            2,
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "They want a greeting."},
            },
        )
        reply = httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse(events)
        )
        client = await knowing_client(Server(reply))
        stream = client.stream(
            "anthropic:claude-sonnet-4-6", MESSAGES, max_tokens=2000, effort="medium"
        )
        shown = [e.text for e in await collect(stream) if isinstance(e, ContentDelta)]
        assert "".join(shown) == "Hello."

    async def test_before_the_listing_is_read_a_request_is_what_it_was(self) -> None:
        server = Server(message([text("ok")]))
        client = ClaudeClient(
            "k",
            http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(server)),
        )
        await client.complete(
            "anthropic:claude-opus-5-5", MESSAGES, max_tokens=2000, effort="medium"
        )
        body = server.requests[0]
        assert body["output_config"] == {"effort": "medium"}
        assert body["fallbacks"] == "default"
        assert "thinking" not in body
        assert FALLBACKS_BETA in server.headers[0]["anthropic-beta"]


class TestTheListing:
    async def test_every_listed_and_priced_model_is_offered(self) -> None:
        client = await knowing_client()
        assert [m.entry for m in client.offered()] == [f"anthropic:{m['id']}" for m in LISTING]

    async def test_an_unpriced_model_is_never_offered(self) -> None:
        """Its replies would be stored at no cost, which every total counts as $0."""
        client = client_listing([*LISTING, listed("claude-opus-9", "Claude Opus 9")])
        await client.refresh_models()
        assert "anthropic:claude-opus-9" not in [m.entry for m in client.offered()]
        assert client.unpriced() == ["anthropic:claude-opus-9"]

    async def test_a_retired_model_is_dropped_and_a_deprecated_one_kept(self) -> None:
        client = client_listing(
            [
                listed("claude-opus-4-5-20251101", "Claude Opus 4.5", lifecycle="deprecated"),
                listed("claude-opus-5", "Claude Opus 5", lifecycle="retired"),
            ]
        )
        await client.refresh_models()
        assert [m.entry for m in client.offered()] == ["anthropic:claude-opus-4-5-20251101"]

    async def test_a_failed_or_empty_read_keeps_the_last_one(self) -> None:
        answers = [page(), httpx2.Response(500, json={}), page([])]
        client = ClaudeClient(
            "k",
            http_client=anthropic.DefaultAsyncHttpxClient(
                transport=httpx2.MockTransport(lambda _request: answers.pop(0))
            ),
        )
        await client.refresh_models()
        for _ in range(2):
            with pytest.raises(LLMError):
                await client.refresh_models()
        assert len(client.offered()) == len(LISTING)

    async def test_the_job_reads_it_and_survives_a_failure(self) -> None:
        answers = [httpx2.Response(500, json={}), page()]
        client = ClaudeClient(
            "k",
            http_client=anthropic.DefaultAsyncHttpxClient(
                transport=httpx2.MockTransport(lambda _request: answers.pop(0))
            ),
        )
        context = MagicMock()
        context.application.bot_data = {chat_handler.CLAUDE_KEY: client}
        await bot._refresh_claude_models(context)  # noqa: SLF001
        assert not client.models_read
        await bot._refresh_claude_models(context)  # noqa: SLF001
        assert client.models_read


def client_listing(models: list[dict[str, Any]]) -> ClaudeClient:
    return ClaudeClient(
        "k",
        http_client=anthropic.DefaultAsyncHttpxClient(
            transport=httpx2.MockTransport(lambda _request: page(models))
        ),
    )


class TestTypedNames:
    @pytest.mark.parametrize(
        ("typed", "entry"),
        [
            ("opus 5", "claude-opus-5"),
            ("Opus 5.5", "claude-opus-5-5"),
            ("claude haiku 4.5", "claude-haiku-4-5-20251001"),
            ("claude-fable-5-2", "claude-fable-5-2"),
            ("anthropic:claude-sonnet-4-6", "claude-sonnet-4-6"),
        ],
    )
    async def test_a_whole_name_means_one_model(self, typed: str, entry: str) -> None:
        found = named((await knowing_client()).offered(), typed)
        assert found is not None and found.entry == f"anthropic:{entry}"

    async def test_part_of_a_name_may_mean_several(self) -> None:
        models = (await knowing_client()).offered()
        assert named(models, "sonnet") is None
        assert [m.short_name for m in matching(models, "sonnet")] == ["Sonnet 5.5", "Sonnet 4.6"]
        assert matching(models, "") == []


class TestPrices:
    def usage(self, **counts: int) -> Any:
        base = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        return MagicMock(**{**base, **counts}, cache_creation=None, server_tool_use=None)

    def test_haiku_costs_more_past_a_hundred_thousand_tokens(self) -> None:
        """The size that counts is the whole prompt, cache reads and writes included."""
        small = self.usage(input_tokens=100_000, output_tokens=1000)
        large = self.usage(input_tokens=1, cache_read_input_tokens=100_000, output_tokens=1000)
        assert claude_cost("claude-haiku-5-5", small) == pytest.approx(0.01 + 0.0005)
        assert claude_cost("claude-haiku-5-5", large) == pytest.approx(
            (0.50 + 100_000 * 0.05 + 1000 * 2.50) / 1_000_000
        )

    def test_a_large_prompt_on_any_other_model_costs_the_same_rate(self) -> None:
        assert claude_cost("claude-opus-5-5", self.usage(input_tokens=200_000)) == pytest.approx(
            0.8
        )

    def test_every_model_in_the_listing_is_priced(self) -> None:
        assert {m["id"] for m in LISTING} <= CLAUDE_PRICES.keys()
