"""The Claude API transport. Every response is served by a mock transport: no live calls.

The SDK runs on httpx2, which respx does not patch, so these tests hand the
client the SDK's own HTTP client over httpx2.MockTransport instead. The
shapes served here are the ones Phase 0 (scripts/probe.py, anthropic_*) saw
from the live API on 2026-10-26.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import anthropic
import httpx2
import pytest

from gptbot.llm import claude
from gptbot.llm.claude import (
    CLAUDE_PRICES,
    CODE_TOOL_TYPE,
    FALLBACKS_BETA,
    FETCH_TOOL_TYPE,
    SEARCH_MAX_USES,
    SEARCH_TOOL_TYPE,
    WITHDRAW_BETA,
    ClaudeClient,
    claude_tools,
    to_claude,
    withdraws_tools,
)
from gptbot.llm.errors import (
    EmptyCompletion,
    LLMBadRequest,
    LLMCreditExhausted,
    LLMCutOff,
    LLMError,
    LLMRateLimited,
    LLMRefused,
)
from gptbot.llm.history import HISTORY_TOOL
from gptbot.llm.image import IMAGE_TOOL
from gptbot.llm.search import SEARCH_TOOL
from gptbot.llm.stream import ContentDelta, StreamFinished

ROOT = Path(__file__).resolve().parents[2]
HEAD = "anthropic:claude-opus-5-5"
MESSAGES: list[dict[str, Any]] = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Sam (@sam_k, id 1001): hi"},
]

Handler = Callable[[httpx2.Request], httpx2.Response]


def usage(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_creation_input_tokens": 1000,
        "cache_read_input_tokens": 4000,
        "output_tokens_details": {"thinking_tokens": 5},
    }
    return {**base, **overrides}


def message(
    content: list[dict[str, Any]],
    *,
    stop_reason: str = "end_turn",
    model: str = "claude-opus-5-5",
    stop_details: dict[str, Any] | None = None,
    **usage_overrides: Any,
) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "stop_details": stop_details,
        "usage": usage(**usage_overrides),
    }


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def events_for(final: dict[str, Any]) -> list[dict[str, Any]]:
    """The SSE events that build `final`, block by block, as the API streams them."""
    start = {**final, "content": [], "stop_reason": None, "stop_details": None}
    events: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
    for index, block in enumerate(final["content"]):
        kind = block["type"]
        if kind == "text":
            events.append(
                {"type": "content_block_start", "index": index, "content_block": text("")}
            )
            # Citations first, as the live API sends them (2026-12-17).
            events.extend(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "citations_delta", "citation": citation},
                }
                for citation in block.get("citations") or []
            )
            events.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "text_delta", "text": block["text"]},
                }
            )
        elif kind == "thinking":
            events.append(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                }
            )
            events.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "signature_delta", "signature": "sig"},
                }
            )
        elif kind in ("tool_use", "server_tool_use"):
            events.append(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {**block, "input": {}},
                }
            )
            events.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(block["input"]),
                    },
                }
            )
        else:
            events.append({"type": "content_block_start", "index": index, "content_block": block})
        events.append({"type": "content_block_stop", "index": index})
    events.append(
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": final["stop_reason"],
                "stop_sequence": None,
                "stop_details": final["stop_details"],
            },
            "usage": final["usage"],
        }
    )
    events.append({"type": "message_stop"})
    return events


def sse(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class Server:
    """Serves queued responses in order and records every request body."""

    def __init__(self, *responses: httpx2.Response | dict[str, Any]) -> None:
        self.queue = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(dict(request.headers))
        reply = self.queue.pop(0)
        if isinstance(reply, httpx2.Response):
            return reply
        if body.get("stream"):
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse(events_for(reply))
            )
        return httpx2.Response(200, json=reply)


def client_for(server: Handler, **options: Any) -> ClaudeClient:
    return ClaudeClient(
        "test-key",
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(server)),
        **options,
    )


def error(status: int, kind: str, text: str, **extra: Any) -> httpx2.Response:
    body = {"type": "error", "error": {"type": kind, "message": text, **extra}}
    headers = {"retry-after": "7"} if status == 429 and not extra else {}
    return httpx2.Response(status, json=body, headers=headers)


async def collect(stream: Any) -> list[Any]:
    return [event async for event in stream]


class RecordingLog:
    """Stands in for the module's logger, keeping level, event and fields."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def warning(self, event: str, **fields: Any) -> None:
        self.calls.append(("warning", event, fields))

    def info(self, event: str, **fields: Any) -> None:
        self.calls.append(("info", event, fields))


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> RecordingLog:
    recorder = RecordingLog()
    monkeypatch.setattr(claude, "log", recorder)
    return recorder


ARTICLE = "https://example.com/article"


def fetched_page(url: str = ARTICLE) -> list[dict[str, Any]]:
    """A page the fetch tool read, in the shape the fetch tool docs give."""
    return [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_3",
            "name": "web_fetch",
            "input": {"url": url},
        },
        {
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtoolu_3",
            "content": {
                "type": "web_fetch_result",
                "url": url,
                "retrieved_at": "2026-10-26T10:30:00Z",
                "content": {
                    "type": "document",
                    "source": {"type": "text", "media_type": "text/plain", "data": "The text."},
                    "title": "Article Title",
                    "citations": {"enabled": True},
                },
            },
        },
    ]


def quoting(document_index: int) -> dict[str, Any]:
    """Answer text citing a fetched document: char_location, which carries no URL."""
    return {
        "type": "text",
        "text": "The article says the moon is far.",
        "citations": [
            {
                "type": "char_location",
                "document_index": document_index,
                "document_title": "Article Title",
                "start_char_index": 0,
                "end_char_index": 9,
                "cited_text": "The text.",
            }
        ],
    }


def failed_search(code: str) -> list[dict[str, Any]]:
    """A search the server ran and could not answer, then the model's words."""
    return [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_1",
            "name": "web_search",
            "input": {"query": "anthropic ipo"},
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {"type": "web_search_tool_result_error", "error_code": code},
        },
        text("I could not look that up."),
    ]


class TestTranslation:
    def test_system_messages_become_the_cached_system_prompt(self) -> None:
        system, turns = to_claude(MESSAGES)

        assert system == [
            {
                "type": "text",
                "text": "You are a helpful assistant.",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        assert turns == [{"role": "user", "content": [text("Sam (@sam_k, id 1001): hi")]}]

    def test_stored_history_ends_in_the_second_breakpoint(self) -> None:
        """The current turn carries the date, chatter and recall, so it sits after."""
        _, turns = to_claude(
            [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "[Today is ...]\ncurrent"},
            ]
        )

        assert turns[1]["content"][-1] == {
            **text("reply"),
            "cache_control": {"type": "ephemeral"},
        }
        assert "cache_control" not in turns[0]["content"][-1]
        assert "cache_control" not in turns[2]["content"][-1]

    def test_a_trimmed_history_opening_on_the_bot_is_dropped(self) -> None:
        _, turns = to_claude(
            [
                {"role": "system", "content": "S"},
                {"role": "assistant", "content": "an orphaned reply"},
                {"role": "user", "content": "hi"},
            ]
        )

        assert [turn["role"] for turn in turns] == ["user"]

    def test_empty_turns_are_dropped(self) -> None:
        _, turns = to_claude([{"role": "user", "content": "  "}, {"role": "user", "content": "hi"}])

        assert turns == [{"role": "user", "content": [text("hi")]}]

    def test_a_photo_goes_inline(self) -> None:
        _, turns = to_claude(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
                    ],
                }
            ]
        )

        assert turns[0]["content"][1] == {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"},
        }

    def test_search_becomes_the_server_tool_and_pictures_stay_the_bots(self) -> None:
        tools = claude_tools([SEARCH_TOOL, IMAGE_TOOL])

        assert tools[0] == {
            "type": SEARCH_TOOL_TYPE,
            "name": "web_search",
            "max_uses": SEARCH_MAX_USES,
            "allowed_callers": ["direct"],
        }
        # Room to retry a search that failed: at one, the model could only
        # tell the chat it had hit a limit (2026-10-26).
        assert SEARCH_MAX_USES == 3
        assert tools[1]["name"] == "generate_image"
        assert tools[1]["input_schema"] == IMAGE_TOOL["function"]["parameters"]

    def test_link_reading_rides_last(self) -> None:
        tools = claude_tools([SEARCH_TOOL, IMAGE_TOOL], fetch=True)

        assert [tool.get("type", tool["name"]) for tool in tools] == [
            SEARCH_TOOL_TYPE,
            "generate_image",
            FETCH_TOOL_TYPE,
        ]

    def test_the_web_tools_are_never_called_from_code(self) -> None:
        """From code, one call past max_uses fails the whole run: five searches
        in one script against a cap of three returned nothing (2026-12-16)."""
        tools = claude_tools([SEARCH_TOOL, IMAGE_TOOL], fetch=True, code=True)

        called = {tool["name"]: tool.get("allowed_callers") for tool in tools}
        assert called == {
            "web_search": ["direct"],
            "generate_image": None,
            "web_fetch": ["direct"],
            "code_execution": None,
        }

    def test_the_older_web_tools_are_sent_as_they_were(self) -> None:
        tools = claude_tools([SEARCH_TOOL], fetch=True, dynamic=False)

        assert all("allowed_callers" not in tool for tool in tools)

    def test_code_execution_rides_last(self) -> None:
        """After fetch, so a chat without it keeps the cached front of the tool list."""
        tools = claude_tools([SEARCH_TOOL, IMAGE_TOOL], fetch=True, code=True)

        assert [tool.get("type", tool["name"]) for tool in tools] == [
            SEARCH_TOOL_TYPE,
            "generate_image",
            FETCH_TOOL_TYPE,
            CODE_TOOL_TYPE,
        ]
        assert tools[-1] == {"type": CODE_TOOL_TYPE, "name": "code_execution"}

    def test_link_reading_turns_citations_on(self) -> None:
        """Off by default for fetch, so an answer about a posted page could not quote it."""
        fetch = claude_tools([SEARCH_TOOL], fetch=True)[-1]

        assert fetch["type"] == FETCH_TOOL_TYPE
        assert fetch["citations"] == {"enabled": True}

    def test_blocked_domains_ride_search_and_fetch(self) -> None:
        tools = claude_tools(
            [SEARCH_TOOL, IMAGE_TOOL], fetch=True, blocked=("pinterest.com", "spam.example")
        )
        assert tools[0]["blocked_domains"] == ["pinterest.com", "spam.example"]
        assert tools[-1]["blocked_domains"] == ["pinterest.com", "spam.example"]
        assert "blocked_domains" not in tools[1]

    def test_no_blocked_domains_sends_no_field(self) -> None:
        tools = claude_tools([SEARCH_TOOL], fetch=True)
        assert all("blocked_domains" not in tool for tool in tools)

    def test_a_search_location_rides_the_search_tool_alone(self) -> None:
        tools = claude_tools(
            [SEARCH_TOOL, IMAGE_TOOL],
            fetch=True,
            location={"city": "Springfield", "country": "ZZ"},
        )

        assert tools[0] == {
            "type": SEARCH_TOOL_TYPE,
            "name": "web_search",
            "max_uses": SEARCH_MAX_USES,
            "allowed_callers": ["direct"],
            "user_location": {"type": "approximate", "city": "Springfield", "country": "ZZ"},
        }
        assert all("user_location" not in tool for tool in tools[1:])
        assert tools[1]["name"] == "generate_image"

    def test_no_location_sends_none(self) -> None:
        assert "user_location" not in claude_tools([SEARCH_TOOL], location={})[0]
        assert "user_location" not in claude_tools([SEARCH_TOOL])[0]

    async def test_the_client_sends_the_location_it_was_given(self) -> None:
        server = Server(message([text("Sunny.")]))

        await client_for(server, search_location={"timezone": "Etc/UTC"}).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert server.requests[0]["tools"][0]["user_location"] == {
            "type": "approximate",
            "timezone": "Etc/UTC",
        }


class TestComplete:
    async def test_a_reply_is_parsed_and_priced(self) -> None:
        server = Server(
            message([{"type": "thinking", "thinking": "", "signature": "s"}, text("Hello")])
        )
        client = client_for(server)

        completion = await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="high")

        assert completion.text == "Hello"
        assert completion.model == HEAD
        assert completion.provider == "anthropic"
        # Input, cache writes and cache reads together, as OpenRouter counts.
        assert completion.prompt_tokens == 100 + 1000 + 4000
        assert completion.cached_tokens == 4000
        assert completion.cache_write_tokens == 1000
        assert completion.completion_tokens == 20
        assert completion.reasoning_tokens == 5
        expected = (100 * 4.0 + 1000 * 5.0 + 4000 * 0.20 + 20 * 20.0) / 1_000_000
        assert completion.cost == pytest.approx(expected)

    async def test_the_request_carries_effort_and_fallbacks_and_no_sampling(self) -> None:
        server = Server(message([text("Hello")]))

        await client_for(server).complete(HEAD, MESSAGES, max_tokens=2000, effort="high")

        body = server.requests[0]
        assert body["model"] == "claude-opus-5-5"
        assert body["output_config"] == {"effort": "high"}
        assert body["fallbacks"] == "default"
        assert FALLBACKS_BETA in server.headers[0]["anthropic-beta"]
        assert "temperature" not in body
        assert "thinking" not in body

    async def test_the_served_model_comes_from_the_response(self) -> None:
        """With refusal fallbacks the server may answer from another model."""
        server = Server(message([text("Hello")], model="claude-opus-5"))

        completion = await client_for(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low"
        )

        assert completion.model == "anthropic:claude-opus-5"
        # Priced at the model that answered, not the one asked.
        expected = (100 * 5.0 + 1000 * 6.25 + 4000 * 0.50 + 20 * 25.0) / 1_000_000
        assert completion.cost == pytest.approx(expected)

    async def test_an_unpriced_model_is_unknown_and_said(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from gptbot import log as log_module

        log_module.configure(level="INFO")
        server = Server(message([text("Hello")], model="claude-opus-9"))

        completion = await client_for(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low"
        )

        # Unknown rather than zero, which every total would count as free.
        assert completion.cost is None
        assert "claude_unpriced" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5-5",
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-sonnet-5-5",
            "claude-sonnet-5",
        ],
    )
    def test_every_fallback_target_is_priced(self, model: str) -> None:
        """The models a refusal fallback has answered from, or can."""
        assert model in CLAUDE_PRICES

    async def test_leading_variation_selectors_are_dropped(self) -> None:
        server = Server(message([text("︀︀Pink")]))

        completion = await client_for(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low"
        )

        assert completion.text == "Pink"

    async def test_a_refusal_is_its_own_failure(self) -> None:
        server = Server(
            message(
                [text("partial")],
                stop_reason="refusal",
                stop_details={"type": "refusal", "category": "cyber", "explanation": None},
            )
        )

        with pytest.raises(LLMRefused) as caught:
            await client_for(server).complete(HEAD, MESSAGES, max_tokens=2000, effort="low")

        assert caught.value.category == "cyber"
        assert not isinstance(caught.value, EmptyCompletion)

    async def test_a_starved_turn_is_an_empty_completion_that_can_widen(self) -> None:
        server = Server(message([], stop_reason="max_tokens", output_tokens=20))

        with pytest.raises(EmptyCompletion) as caught:
            await client_for(server).complete(HEAD, MESSAGES, max_tokens=600, effort="high")

        assert caught.value.starved
        assert caught.value.reasoning_tokens == 5

    async def test_a_turn_that_stops_with_nothing_is_not_starved(self) -> None:
        server = Server(message([], stop_reason="end_turn"))

        with pytest.raises(EmptyCompletion) as caught:
            await client_for(server).complete(HEAD, MESSAGES, max_tokens=600, effort="high")

        assert not caught.value.starved

    async def test_a_picture_call_is_a_tool_call_not_an_empty_reply(self) -> None:
        call = {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "generate_image",
            "input": {"prompt": "a cat"},
        }
        server = Server(message([call], stop_reason="tool_use"))

        completion = await client_for(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL, IMAGE_TOOL]
        )

        assert completion.text == ""
        assert [(c.id, c.name, json.loads(c.arguments)) for c in completion.tool_calls] == [
            ("toolu_1", "generate_image", {"prompt": "a cat"})
        ]
        assert server.requests[0]["tools"][0]["type"] == SEARCH_TOOL_TYPE

    async def test_a_paused_turn_is_resumed_and_counted_whole(self) -> None:
        server = Server(
            message([text("Checking. ")], stop_reason="pause_turn"),
            message([text("It is 3.15.")]),
        )

        completion = await client_for(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low"
        )

        assert completion.text == "Checking. It is 3.15."
        assert completion.completion_tokens == 40
        resumed = server.requests[1]["messages"]
        assert resumed[-1]["role"] == "assistant"
        assert resumed[-1]["content"][0]["text"] == "Checking. "

    async def test_a_searched_reply_cites_and_counts_its_search(self) -> None:
        server = Server(
            message(
                [
                    {
                        "type": "server_tool_use",
                        "id": "srvtoolu_1",
                        "name": "web_search",
                        "input": {"query": "python release"},
                    },
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": "srvtoolu_1",
                        "content": [
                            {
                                "type": "web_search_result",
                                "url": "https://www.python.org/downloads/",
                                "title": "Download Python",
                                "encrypted_content": "x",
                                "page_age": None,
                            },
                            {
                                "type": "web_search_result",
                                "url": "https://example.com/news",
                                "title": "News",
                                "encrypted_content": "y",
                                "page_age": None,
                            },
                        ],
                    },
                    {
                        "type": "text",
                        "text": "Python 3.15 is out.",
                        "citations": [
                            {
                                "type": "web_search_result_location",
                                "url": "https://www.python.org/downloads/",
                                "title": "Download Python",
                                "cited_text": "Python 3.15.0",
                                "encrypted_index": "z",
                            }
                        ],
                    },
                ],
                server_tool_use={"web_search_requests": 1},
            )
        )

        completion = await client_for(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert completion.web_searches == 1
        # The page the answer cited, not every page the search returned.
        assert [c.url for c in completion.citations] == ["https://www.python.org/downloads/"]
        assert completion.cost == pytest.approx(
            (100 * 4.0 + 1000 * 5.0 + 4000 * 0.20 + 20 * 20.0) / 1_000_000 + 0.01
        )

    async def test_a_failed_search_is_logged_by_its_code_and_never_its_query(
        self, log: RecordingLog
    ) -> None:
        """Measured 2026-10-26: a reply said it "hit my search limit" while the
        replied line showed only web_searches=0, which a turn that never
        searched shows too. The code is what tells a busy service from a cap."""
        server = Server(message(failed_search("too_many_requests")))

        completion = await client_for(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert completion.web_searches == 0
        assert log.calls == [
            (
                "warning",
                "claude_server_tool_failed",
                {
                    "model": HEAD,
                    "tool": "web_search",
                    "error_code": "too_many_requests",
                    "tool_uses": 1,
                    "searches": 0,
                    "continuations": 0,
                },
            )
        ]
        assert "anthropic ipo" not in repr(log.calls)

    async def test_a_search_that_worked_logs_nothing(self, log: RecordingLog) -> None:
        server = Server(message([text("Done.")], server_tool_use={"web_search_requests": 1}))

        await client_for(server).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

        assert log.calls == []

    async def test_structured_output_is_requested_when_a_schema_is_given(self) -> None:
        server = Server(
            message([text('{"speak": false, "reply_to": null}')], model="claude-haiku-5-5")
        )
        schema = {"type": "object", "properties": {"speak": {"type": "boolean"}}}

        await client_for(server).complete(
            "anthropic:claude-haiku-5-5",
            MESSAGES,
            max_tokens=1000,
            effort="low",
            output_schema=schema,
        )

        assert server.requests[0]["output_config"] == {
            "effort": "low",
            "format": {"type": "json_schema", "schema": schema},
        }

    async def test_an_answer_that_never_matched_its_schema_is_a_billed_failure(self) -> None:
        """What arrived can be half an object, which must not be read as the answer."""
        server = Server(
            message(
                [text('{"speak": tr')],
                model="claude-opus-5-6",
                stop_reason="schema_enforcement_failed",
            )
        )

        with pytest.raises(LLMCutOff) as caught:
            await client_for(server).complete(
                "anthropic:claude-opus-5-6",
                MESSAGES,
                max_tokens=1000,
                effort="low",
                output_schema={"type": "object"},
            )

        assert caught.value.chars == len('{"speak": tr')
        assert caught.value.billed is not None
        assert caught.value.billed.model == "anthropic:claude-opus-5-6"

    async def test_link_reading_never_rides_beside_structured_output(self) -> None:
        """Fetch citations and an output format together are a 400."""
        server = Server(message([text('{"speak": false, "reply_to": null}')]))

        await client_for(server, web_fetch=True).complete(
            HEAD,
            MESSAGES,
            max_tokens=1000,
            effort="low",
            tools=[SEARCH_TOOL],
            output_schema={"type": "object"},
        )

        assert [tool["name"] for tool in server.requests[0]["tools"]] == ["web_search"]


class TestFetchedPageCitations:
    """LLM_WEB_FETCH with citations: a quoted page is credited by the URL the server fetched."""

    async def complete(self, content: list[dict[str, Any]]) -> Any:
        server = Server(message(content))
        return await client_for(server, web_fetch=True).complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
        )

    async def test_a_quoted_page_is_credited_by_its_fetched_url(self) -> None:
        completion = await self.complete([*fetched_page(), quoting(0)])

        assert [(c.url, c.title) for c in completion.citations] == [(ARTICLE, "Article Title")]

    async def test_a_citation_naming_no_fetched_page_credits_nothing(self) -> None:
        completion = await self.complete([*fetched_page(), quoting(1)])

        assert completion.citations == ()

    async def test_a_page_read_but_not_quoted_is_not_listed(self) -> None:
        """Whoever posted the link has it; only search results fill an uncited footer."""
        completion = await self.complete([*fetched_page(), text("It is about the moon.")])

        assert completion.citations == ()

    async def test_a_failed_fetch_is_no_document(self) -> None:
        failed = {
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtoolu_4",
            "content": {"type": "web_fetch_tool_result_error", "error_code": "url_not_accessible"},
        }
        completion = await self.complete([failed, *fetched_page(), quoting(0)])

        assert [c.url for c in completion.citations] == [ARTICLE]

    async def test_a_page_outside_the_web_is_never_a_link(self) -> None:
        completion = await self.complete([*fetched_page("ftp://example.com/file"), quoting(0)])

        assert completion.citations == ()

    async def test_a_search_result_citation_never_reaches_the_footer(self) -> None:
        """search_result_location names a source, not a URL (Phase 18's blocks)."""
        cited = {
            "type": "text",
            "text": "Marlo said so.",
            "citations": [
                {
                    "type": "search_result_location",
                    "source": "https://example.com/not-a-page-anyone-fetched",
                    "title": "Recent messages",
                    "cited_text": "said so",
                    "search_result_index": 0,
                    "start_block_index": 0,
                    "end_block_index": 0,
                }
            ],
        }
        completion = await self.complete([cited])

        assert completion.citations == ()

    async def test_a_streamed_quote_is_credited_too(self) -> None:
        server = Server(message([*fetched_page(), quoting(0)]))

        events = await collect(
            client_for(server, web_fetch=True).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        )

        finished = events[-1]
        assert isinstance(finished, StreamFinished)
        assert [c.url for c in finished.citations] == [ARTICLE]


class TestFailures:
    async def call(self, reply: httpx2.Response) -> None:
        await client_for(Server(reply)).complete(HEAD, MESSAGES, max_tokens=2000, effort="low")

    async def test_a_rate_limit_carries_its_retry_after(self) -> None:
        with pytest.raises(LLMRateLimited) as caught:
            await self.call(error(429, "rate_limit_error", "slow down"))

        assert caught.value.retry_after == 7.0

    async def test_the_tier_spend_cap_is_a_wall_with_its_date(self) -> None:
        reply = error(
            429,
            "rate_limit_error",
            "You have reached your API usage limits ... You will regain access on "
            "2026-12-01 at 00:00 UTC.",
            details={"error_code": "enforced_spend_limit_reached"},
        )

        with pytest.raises(LLMCreditExhausted) as caught:
            await self.call(reply)

        assert caught.value.until == dt.datetime(2026, 12, 1, tzinfo=dt.UTC)

    async def test_running_out_of_credit_is_a_wall_not_a_bad_request(self) -> None:
        reply = error(
            400,
            "invalid_request_error",
            "Your credit balance is too low to access the Anthropic API. Please go to "
            "Plans & Billing to upgrade or purchase credits.",
        )

        with pytest.raises(LLMCreditExhausted) as caught:
            await self.call(reply)

        assert caught.value.until is None

    async def test_an_owners_spend_limit_is_a_wall(self) -> None:
        reply = error(
            400,
            "invalid_request_error",
            "You have reached your specified workspace API usage limits. You will regain "
            "access on 2026-11-26 at 00:00 UTC.",
        )

        with pytest.raises(LLMCreditExhausted):
            await self.call(reply)

    async def test_any_other_400_is_a_bad_request(self) -> None:
        with pytest.raises(LLMBadRequest):
            await self.call(error(400, "invalid_request_error", "messages: bad"))

    async def test_overloaded_is_a_plain_failure(self) -> None:
        with pytest.raises(LLMError) as caught:
            await self.call(error(529, "overloaded_error", "Overloaded"))

        assert not isinstance(caught.value, LLMRateLimited | LLMBadRequest)

    async def test_a_refused_key_is_a_plain_failure(self) -> None:
        with pytest.raises(LLMError) as caught:
            await self.call(error(401, "authentication_error", "invalid x-api-key"))

        assert not isinstance(caught.value, LLMBadRequest)

    async def test_a_timeout_is_a_plain_failure(self) -> None:
        def slow(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ReadTimeout("slow", request=request)

        with pytest.raises(LLMError, match="timed out"):
            await client_for(slow).complete(HEAD, MESSAGES, max_tokens=2000, effort="low")

    @pytest.mark.parametrize(("room", "wait"), [(1000, 120), (6000, 260), (64000, 600)])
    async def test_a_whole_reply_is_waited_for_by_the_room_it_has(
        self, room: int, wait: int
    ) -> None:
        """At a flat two minutes a long answer was billed, never shown and never counted."""
        asked: list[dict[str, float]] = []

        def serve(request: httpx2.Request) -> httpx2.Response:
            asked.append(request.extensions["timeout"])
            return httpx2.Response(200, json=message([text("hello")]))

        await client_for(serve).complete(HEAD, MESSAGES, max_tokens=room, effort="low")

        assert asked[0]["read"] == pytest.approx(wait)
        assert asked[0]["connect"] == 10

    async def test_the_time_waited_is_the_time_reported(self) -> None:
        def slow(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ReadTimeout("slow", request=request)

        with pytest.raises(LLMError, match="timed out after 260s"):
            await client_for(slow).complete(HEAD, MESSAGES, max_tokens=6000, effort="low")

    async def test_the_sdk_never_retries_on_its_own(self) -> None:
        """The chain owns retrying; the SDK's default of two would stack on it."""
        server = Server(error(429, "rate_limit_error", "slow down"))

        with pytest.raises(LLMRateLimited):
            await client_for(server).complete(HEAD, MESSAGES, max_tokens=2000, effort="low")

        assert len(server.requests) == 1


TAKEOVER = {
    "type": "fallback",
    "from": {"model": "claude-fable-5-2"},
    "to": {"model": "claude-opus-4-8"},
    "trigger": {"type": "refusal", "category": "cyber"},
}


class TestStream:
    async def test_text_streams_and_the_finish_carries_the_usage(self) -> None:
        server = Server(
            message([{"type": "thinking", "thinking": "", "signature": ""}, text("Hello there")])
        )

        events = await collect(
            client_for(server).stream(HEAD, MESSAGES, max_tokens=2000, effort="high")
        )

        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["Hello there"]
        finished = events[-1]
        assert isinstance(finished, StreamFinished)
        assert finished.model == HEAD
        assert finished.finish_reason == "stop"
        tokens = finished.tokens
        assert tokens is not None
        assert (tokens.prompt, tokens.cached, tokens.reasoning) == (5100, 4000, 5)
        assert server.requests[0]["stream"] is True

    async def test_a_streamed_search_reports_its_count(self) -> None:
        server = Server(message([text("Done.")], server_tool_use={"web_search_requests": 1}))

        events = await collect(
            client_for(server).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        )

        finished = events[-1]
        assert isinstance(finished, StreamFinished)
        assert finished.tokens is not None and finished.tokens.web_searches == 1

    async def test_streamed_words_name_the_page_they_came_from(self) -> None:
        """One block to a passage, its page before its words (core/beside.py)."""
        cited = {
            "type": "text",
            "text": "It won",
            "citations": [
                {
                    "type": "web_search_result_location",
                    "url": "https://news.example/a",
                    "title": "News",
                    "encrypted_index": "x",
                    "cited_text": "It won",
                }
            ],
        }
        server = Server(message([text("Well, "), cited, text(".")]))

        events = await collect(
            client_for(server).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        )

        assert [
            (e.text, [page.url for page in e.sources])
            for e in events
            if isinstance(e, ContentDelta)
        ] == [("Well, ", []), ("It won", ["https://news.example/a"]), (".", [])]

    async def test_a_streamed_failed_fetch_is_logged(self, log: RecordingLog) -> None:
        server = Server(
            message(
                [
                    {
                        "type": "server_tool_use",
                        "id": "srvtoolu_2",
                        "name": "web_fetch",
                        "input": {"url": "https://example.com/private"},
                    },
                    {
                        "type": "web_fetch_tool_result",
                        "tool_use_id": "srvtoolu_2",
                        "content": {
                            "type": "web_fetch_tool_result_error",
                            "error_code": "url_not_accessible",
                        },
                    },
                    text("That page would not open."),
                ]
            )
        )

        events = await collect(
            client_for(server, web_fetch=True).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL]
            )
        )

        assert isinstance(events[-1], StreamFinished)
        assert [
            (event, fields["tool"], fields["error_code"]) for _, event, fields in log.calls
        ] == [("claude_server_tool_failed", "web_fetch", "url_not_accessible")]
        assert "example.com" not in repr(log.calls)

    async def test_a_streamed_picture_call_has_no_text_and_is_not_a_failure(self) -> None:
        call = {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "generate_image",
            "input": {"prompt": "a cat"},
        }
        server = Server(message([call], stop_reason="tool_use"))

        events = await collect(
            client_for(server).stream(
                HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[IMAGE_TOOL]
            )
        )

        assert len(events) == 1
        finished = events[0]
        assert isinstance(finished, StreamFinished)
        assert [c.name for c in finished.tool_calls] == ["generate_image"]

    async def test_another_model_taking_over_is_marked_and_logged(self, log: RecordingLog) -> None:
        """Two models' text used to join mid-word."""
        server = Server(message([text("An empty sandbox for running sc"), TAKEOVER, text("Still")]))

        events = await collect(
            client_for(server).stream(HEAD, MESSAGES, max_tokens=2000, effort="low")
        )

        assert [(e.text, e.takes_over) for e in events if isinstance(e, ContentDelta)] == [
            ("An empty sandbox for running sc", False),
            ("Still", True),
        ]
        (logged,) = [fields for _, name, fields in log.calls if name == "claude_took_over"]
        assert logged["answering"] == "claude-opus-4-8"
        assert logged["category"] == "cyber" and logged["shown"] is True

    async def test_a_model_that_declined_before_a_word_leaves_nothing_to_join(self) -> None:
        server = Server(message([TAKEOVER, text("Still nothing.")]))

        events = await collect(
            client_for(server).stream(HEAD, MESSAGES, max_tokens=2000, effort="low")
        )

        assert [(e.text, e.takes_over) for e in events if isinstance(e, ContentDelta)] == [
            ("Still nothing.", False)
        ]

    async def test_an_empty_stream_is_an_empty_completion(self) -> None:
        server = Server(message([], stop_reason="max_tokens"))

        with pytest.raises(EmptyCompletion) as caught:
            await collect(client_for(server).stream(HEAD, MESSAGES, max_tokens=600, effort="high"))

        assert caught.value.starved

    async def test_a_streamed_refusal_raises(self) -> None:
        server = Server(
            message([], stop_reason="refusal", stop_details={"type": "refusal", "category": None})
        )

        with pytest.raises(LLMRefused):
            await collect(client_for(server).stream(HEAD, MESSAGES, max_tokens=2000, effort="low"))

    async def test_an_error_inside_the_stream_raises_its_type(self) -> None:
        events = [
            events_for(message([text("Hi")]))[0],
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        ]
        reply = httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse(events)
        )

        with pytest.raises(LLMError) as caught:
            await collect(
                client_for(Server(reply)).stream(HEAD, MESSAGES, max_tokens=2000, effort="low")
            )

        assert not isinstance(caught.value, LLMRateLimited | LLMBadRequest)

    async def test_an_http_error_before_the_stream_raises_its_type(self) -> None:
        with pytest.raises(LLMRateLimited):
            await collect(
                client_for(Server(error(429, "rate_limit_error", "slow down"))).stream(
                    HEAD, MESSAGES, max_tokens=2000, effort="low"
                )
            )

    async def test_a_paused_stream_carries_on_in_the_same_reply(self) -> None:
        server = Server(
            message([text("Checking. ")], stop_reason="pause_turn"),
            message([text("It is 3.15.")]),
        )

        events = await collect(
            client_for(server).stream(HEAD, MESSAGES, max_tokens=2000, effort="low")
        )

        assert "".join(e.text for e in events if isinstance(e, ContentDelta)) == (
            "Checking. It is 3.15."
        )
        assert len(server.requests) == 2

    async def test_leading_selectors_never_reach_the_chat(self) -> None:
        server = Server(message([text("︀︀Pink")]))

        events = await collect(
            client_for(server).stream(HEAD, MESSAGES, max_tokens=2000, effort="low")
        )

        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["Pink"]


def answer(response_id: str, *, diagnostics: Any = None, **options: Any) -> dict[str, Any]:
    """A plain reply with its own id and, when given, the diagnostics the API attached."""
    reply = {**message([text("Hello")], **options), "id": response_id}
    if diagnostics is not None:
        reply["diagnostics"] = diagnostics
    return reply


class TestCacheDiagnostics:
    """A reply names the chat's previous one, and a miss the API explains is logged."""

    async def test_an_undiagnosed_request_sends_no_diagnostics(self) -> None:
        server = Server(answer("msg_a"))

        await client_for(server).complete(HEAD, MESSAGES, max_tokens=2000, effort="low")

        assert "diagnostics" not in server.requests[0]

    async def test_a_chat_opts_in_with_null_then_names_its_last_response(self) -> None:
        server = Server(answer("msg_a"), answer("msg_b"), answer("msg_c"))
        client = client_for(server)

        for _ in range(3):
            await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)

        assert [body["diagnostics"] for body in server.requests] == [
            {"previous_message_id": None},
            {"previous_message_id": "msg_a"},
            {"previous_message_id": "msg_b"},
        ]

    async def test_each_chat_and_each_model_is_its_own_conversation(self) -> None:
        server = Server(answer("msg_a"), answer("msg_b"), answer("msg_c", model="claude-haiku-5-5"))
        client = client_for(server)

        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)
        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=8)
        await client.complete(
            "anthropic:claude-haiku-5-5", MESSAGES, max_tokens=2000, effort="low", chat_id=7
        )

        assert [body["diagnostics"]["previous_message_id"] for body in server.requests] == [
            None,
            None,
            None,
        ]

    async def test_the_prompt_is_the_same_bytes_either_way(self) -> None:
        """Diagnostics is a top-level field: the cached prefix must not move."""
        server = Server(answer("msg_a"), answer("msg_b"))
        client = client_for(server)

        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL])
        await client.complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low", tools=[SEARCH_TOOL], chat_id=7
        )

        plain, diagnosed = server.requests
        diagnosed.pop("diagnostics")
        assert plain == diagnosed

    async def test_a_reported_miss_is_logged_by_its_reason_and_never_its_content(
        self, log: RecordingLog
    ) -> None:
        miss = {"cache_miss_reason": {"type": "tools_changed", "cache_missed_input_tokens": 5050}}
        server = Server(answer("msg_a"), answer("msg_b", diagnostics=miss))
        client = client_for(server)

        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)
        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)

        assert log.calls == [
            (
                "info",
                "claude_cache_diagnosis",
                {
                    "model": HEAD,
                    "chat_id": 7,
                    "reason": "tools_changed",
                    "missed_tokens": 5050,
                    "cached_tokens": 4000,
                    "written_tokens": 1000,
                    "continuation": 0,
                },
            )
        ]
        assert "Sam" not in repr(log.calls)

    async def test_a_reason_without_a_divergence_carries_no_token_estimate(
        self, log: RecordingLog
    ) -> None:
        gone = {"cache_miss_reason": {"type": "previous_message_not_found"}}
        server = Server(answer("msg_a", diagnostics=gone))

        await client_for(server).complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)

        [(_, event, fields)] = log.calls
        assert (event, fields["reason"], fields["missed_tokens"]) == (
            "claude_cache_diagnosis",
            "previous_message_not_found",
            None,
        )

    @pytest.mark.parametrize("diagnostics", [None, {"cache_miss_reason": None}])
    async def test_no_divergence_and_a_pending_comparison_log_nothing(
        self, log: RecordingLog, diagnostics: Any
    ) -> None:
        reply = answer("msg_a")
        reply["diagnostics"] = diagnostics
        server = Server(reply)

        await client_for(server).complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)

        assert log.calls == []

    async def test_a_resumed_turn_is_compared_with_the_part_it_extends(self) -> None:
        paused = {**message([text("Checking. ")], stop_reason="pause_turn"), "id": "msg_p"}
        server = Server(paused, answer("msg_q"), answer("msg_r"))
        client = client_for(server)

        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)
        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)

        assert [body["diagnostics"]["previous_message_id"] for body in server.requests] == [
            None,
            "msg_p",
            "msg_q",
        ]

    async def test_a_failed_request_leaves_the_last_response_in_place(self) -> None:
        server = Server(
            answer("msg_a"), error(529, "overloaded_error", "Overloaded"), answer("msg_b")
        )
        client = client_for(server)

        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)
        with pytest.raises(LLMError):
            await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)
        await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7)

        assert server.requests[2]["diagnostics"] == {"previous_message_id": "msg_a"}

    async def test_a_streamed_reply_is_diagnosed_from_its_first_event(
        self, log: RecordingLog
    ) -> None:
        miss = {"cache_miss_reason": {"type": "system_changed", "cache_missed_input_tokens": 900}}
        server = Server(answer("msg_a"), answer("msg_b", diagnostics=miss), answer("msg_c"))
        client = client_for(server)

        for _ in range(3):
            await collect(client.stream(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=7))

        assert [body["diagnostics"]["previous_message_id"] for body in server.requests] == [
            None,
            "msg_a",
            "msg_b",
        ]
        assert [(event, fields["reason"]) for _, event, fields in log.calls] == [
            ("claude_cache_diagnosis", "system_changed")
        ]

    async def test_only_so_many_conversations_are_remembered(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(claude, "DIAGNOSED_CONVERSATIONS", 2)
        server = Server(*(answer(f"msg_{n}") for n in range(5)))
        client = client_for(server)

        for chat in (1, 2, 1, 3, 1):
            await client.complete(HEAD, MESSAGES, max_tokens=2000, effort="low", chat_id=chat)

        # Chat 1 was used most recently each time, so chat 2 is the one let go.
        assert sorted(chat for chat, _ in client._previous) == [1, 3]
        assert server.requests[4]["diagnostics"] == {"previous_message_id": "msg_2"}


def test_the_probe_prices_claude_as_the_bot_does() -> None:
    """scripts/probe.py keeps its own copy, so the probe does not import the bot's."""
    spec = importlib.util.spec_from_file_location("probe_prices", ROOT / "scripts" / "probe.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        assert module.CLAUDE_PRICES == CLAUDE_PRICES
        assert module.CLAUDE_LONG_PRICES == claude.CLAUDE_LONG_PRICES
    finally:
        sys.modules.pop(spec.name, None)


class TestTheHourLongCache:
    """LLM_CLAUDE_CACHE_TTL=1h: both breakpoints live an hour, priced at 2x input."""

    HISTORY: list[dict[str, Any]] = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "current"},
    ]

    def test_both_breakpoints_carry_the_hour(self) -> None:
        system, turns = to_claude(self.HISTORY, cache_ttl="1h")

        hour = {"type": "ephemeral", "ttl": "1h"}
        assert system[0]["cache_control"] == hour
        assert turns[1]["content"][-1]["cache_control"] == hour

    def test_five_minutes_sends_the_apis_own_default(self) -> None:
        system, turns = to_claude(self.HISTORY, cache_ttl="5m")

        assert system[0]["cache_control"] == {"type": "ephemeral"}
        assert turns[1]["content"][-1]["cache_control"] == {"type": "ephemeral"}

    async def test_the_client_sends_the_lifetime_it_was_given(self) -> None:
        server = Server(message([text("Hello")]))

        await client_for(server, cache_ttl="1h").complete(
            HEAD, self.HISTORY, max_tokens=2000, effort="low"
        )

        body = server.requests[0]
        assert body["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    async def test_an_hour_long_write_is_priced_at_twice_the_input(self) -> None:
        server = Server(
            message(
                [text("Hello")],
                cache_creation_input_tokens=1000,
                cache_creation={"ephemeral_1h_input_tokens": 800, "ephemeral_5m_input_tokens": 200},
            )
        )

        completion = await client_for(server, cache_ttl="1h").complete(
            HEAD, MESSAGES, max_tokens=2000, effort="low"
        )

        expected = (100 * 4.0 + 800 * 8.0 + 200 * 5.0 + 4000 * 0.20 + 20 * 20.0) / 1_000_000
        assert completion.cost == pytest.approx(expected)

    def test_every_model_prices_the_hour_at_twice_its_input(self) -> None:
        for model, (base, five, hour, read, _out) in CLAUDE_PRICES.items():
            assert hour == pytest.approx(2 * base), model
            assert five == pytest.approx(1.25 * base), model
            assert read <= 0.1 * base, model


class TestWithdrawnTools:
    """The answer after a function: the same tools, taken back by a closing system message."""

    TURNS: ClassVar[list[dict[str, Any]]] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "draw a cat"},
    ]

    async def test_everything_before_the_current_turn_is_unchanged(self) -> None:
        server = Server(message([text("a")]), message([text("b")]))
        client = client_for(server, web_fetch=True, code_execution=True)
        for withdraw in (False, True):
            await client.complete(
                HEAD,
                self.TURNS,
                max_tokens=600,
                effort="low",
                tools=[SEARCH_TOOL],
                withdraw=withdraw,
            )

        asked, answered = server.requests
        assert answered["tools"] == asked["tools"]
        assert answered["system"] == asked["system"]
        assert answered["messages"][:-1] == asked["messages"]
        closing = answered["messages"][-1]
        assert closing["role"] == "system"
        assert [b["tool"]["name"] for b in closing["content"]] == [
            tool["name"] for tool in asked["tools"]
        ]
        assert {b["type"] for b in closing["content"]} == {"tool_removal"}
        assert WITHDRAW_BETA in server.headers[1]["anthropic-beta"]
        assert FALLBACKS_BETA in server.headers[1]["anthropic-beta"]
        assert WITHDRAW_BETA not in server.headers[0]["anthropic-beta"]

    @pytest.mark.parametrize("streamed", [True, False])
    async def test_a_call_to_a_withdrawn_tool_is_no_answer(self, streamed: bool) -> None:
        call = {"type": "tool_use", "id": "toolu_1", "name": "generate_image", "input": {}}
        client = client_for(Server(message([call], stop_reason="tool_use")))
        options: dict[str, Any] = {
            "max_tokens": 600,
            "effort": "low",
            "tools": [SEARCH_TOOL],
            "withdraw": True,
        }
        with pytest.raises(EmptyCompletion):
            if streamed:
                await collect(client.stream(HEAD, self.TURNS, **options))
            else:
                await client.complete(HEAD, self.TURNS, **options)

    @pytest.mark.parametrize("streamed", [True, False])
    async def test_one_tool_taken_back_leaves_the_rest_callable(self, streamed: bool) -> None:
        calls = [
            {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": {"prompt": "a"}}
            for name in ("search_history", "generate_image")
        ]
        server = Server(message(calls, stop_reason="tool_use"))
        client = client_for(server, code_execution=True)
        options: dict[str, Any] = {
            "max_tokens": 600,
            "effort": "low",
            "tools": [SEARCH_TOOL, HISTORY_TOOL],
            "withdraw": frozenset({"search_history"}),
            "container": "cont_1",
        }
        if streamed:
            answer = (await collect(client.stream(HEAD, self.TURNS, **options)))[-1]
        else:
            answer = await client.complete(HEAD, self.TURNS, **options)

        assert [call.name for call in answer.tool_calls] == ["generate_image"]
        sent = server.requests[0]
        closing = sent["messages"][-1]["content"]
        assert [block["tool"]["name"] for block in closing] == ["search_history"]
        # The code tool is still there, so the sandbox may be named.
        assert sent["container"] == "cont_1"

    def test_only_models_that_take_it(self) -> None:
        assert withdraws_tools("anthropic:claude-fable-5-2")
        assert not withdraws_tools("anthropic:claude-sonnet-5")
        assert not withdraws_tools("google/gemini-4-neon")


def test_a_dead_link_leaves_a_try_for_the_next() -> None:
    """A failed fetch counts toward the cap: at one, the good link beside it went unread."""
    fetch = claude_tools([SEARCH_TOOL], fetch=True)[-1]
    assert fetch["name"] == "web_fetch"
    assert fetch["max_uses"] == 3
    assert fetch["max_content_tokens"] == 10_000
