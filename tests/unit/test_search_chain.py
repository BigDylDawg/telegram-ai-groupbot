"""The search round trip through the chain: the model asks, the bot searches, the model answers.

respx only. The shapes are the ones the probe recorded on 2026-09-15: a streamed
tool call arrives as fragments with finish_reason tool_calls and no content; the
search is a buffered request carrying the web plugin, whose annotations hold the
pages; and the answer is asked for with the results in the current user turn.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from gptbot.llm import chain as chain_module
from gptbot.llm.chain import PRIMARY_ATTEMPTS, ModelChain
from gptbot.llm.client import BASE_URL, OpenRouterClient, session_id
from gptbot.llm.errors import LLMBadRequest
from gptbot.llm.search import MAX_SEARCHES, SEARCH_TOOL, WebSearch
from gptbot.llm.stream import ContentDelta, StreamFinished

ENDPOINT = f"{BASE_URL}/chat/completions"
MESSAGES = [
    {"role": "system", "content": "persona"},
    {"role": "user", "content": "what happened today?"},
]
CHAIN = ["tools/primary", "free/one", "free/two"]
SEARCH = WebSearch(engine="exa", max_results=5)
PAGE = {
    "type": "url_citation",
    "url_citation": {
        "url": "https://www.cbsnews.com/news/space/",
        "title": "U.S. confirms weapons in space",
        "content": "The United States confirmed on Monday that it has deployed weapons.",
    },
}


async def no_sleep(seconds: float) -> None:
    del seconds


def make_chain(tool_capable: set[str] | None = None) -> ModelChain:
    base = ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=CHAIN,
        max_tokens=2048,
        sleep=no_sleep,
    )
    return base if tool_capable is None else base.with_search(SEARCH, frozenset(tool_capable))


def data(body: dict[str, object]) -> str:
    return "data: " + json.dumps(body)


def sse(*frames: str) -> httpx.Response:
    body = "".join(f"{frame}\n\n" for frame in frames)
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def asks_to_search(
    query: str = "top world news today",
    model: str = "tools/primary",
    cost: float = 0.012,
    provider: str | None = None,
) -> httpx.Response:
    """As Gemini streamed it: call fragments, finish_reason tool_calls, no content."""
    first = {"index": 0, "id": "call_149232", "type": "function"}
    routed = {"provider": provider} if provider else {}
    return sse(
        data(
            {
                **routed,
                "model": model,
                "choices": [
                    {
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {**first, "function": {"name": "web_search", "arguments": ""}}
                            ],
                        }
                    }
                ],
            }
        ),
        data(
            {
                **routed,
                "model": model,
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": json.dumps({"query": query})},
                                }
                            ]
                        }
                    }
                ],
            }
        ),
        data(
            {
                **routed,
                "model": model,
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 16000, "completion_tokens": 20, "cost": cost},
            }
        ),
        "data: [DONE]",
    )


def search_found(cost: float = 0.0094) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "tools/primary",
            "choices": [
                {
                    "message": {"content": "Here are the headlines...", "annotations": [PAGE]},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 991, "completion_tokens": 475, "cost": cost},
        },
    )


def answer(
    text: str = "The headline is X.",
    model: str = "tools/primary",
    cost: float = 0.004,
    provider: str | None = None,
) -> httpx.Response:
    routed = {"provider": provider} if provider else {}
    return sse(
        data({**routed, "model": model, "choices": [{"delta": {"content": text}}]}),
        data(
            {
                **routed,
                "model": model,
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 17500, "completion_tokens": 60, "cost": cost},
            }
        ),
        "data: [DONE]",
    )


def throttled() -> httpx.Response:
    return httpx.Response(429, json={"error": {"message": "busy", "code": 429}})


def body_of(call: respx.models.Call) -> dict[str, object]:
    body: dict[str, object] = json.loads(call.request.content)
    return body


def last_turn(call: respx.models.Call) -> dict[str, str]:
    messages = body_of(call)["messages"]
    assert isinstance(messages, list)
    turn: dict[str, str] = messages[-1]
    return turn


async def drain(chain: ModelChain) -> list[object]:
    return [event async for event in chain.stream(MESSAGES)]


def texts(events: list[object]) -> list[str]:
    return [event.text for event in events if isinstance(event, ContentDelta)]


def finished(events: list[object]) -> StreamFinished:
    return next(event for event in events if isinstance(event, StreamFinished))


class TestWhoIsOfferedTheFunction:
    @respx.mock
    async def test_a_tool_capable_primary_is_offered_it(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer())

        await drain(make_chain({"tools/primary"}))

        assert body_of(route.calls.last)["tools"] == [SEARCH_TOOL]

    @respx.mock
    async def test_a_chain_without_search_offers_nothing(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer())

        await drain(make_chain())

        assert "tools" not in body_of(route.calls.last)

    @respx.mock
    async def test_a_primary_that_cannot_call_tools_is_not_offered_it(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer())

        await drain(make_chain({"some/other"}))

        assert "tools" not in body_of(route.calls.last)

    @respx.mock
    async def test_a_batch_with_one_model_that_cannot_call_tools_is_not_offered_it(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [throttled()] * PRIMARY_ATTEMPTS + [answer(model="free/one")]

        await drain(make_chain({"tools/primary", "free/one"}))

        batch = body_of(route.calls.last)
        assert batch["models"] == ["free/one", "free/two"]
        assert "tools" not in batch

    @respx.mock
    async def test_most_turns_just_answer_in_one_request(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer())

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["The headline is X."]
        assert len(route.calls) == 1
        assert finished(events).citations == ()


class TestTheRoundTrip:
    @respx.mock
    async def test_ask_then_search_then_answer(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(), search_found(), answer()]

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["The headline is X."]
        asked, searched, answered = (body_of(call) for call in route.calls)
        assert asked["tools"] == [SEARCH_TOOL]
        # The search: a request of its own, through the model that asked, with
        # the plugin and the model's query, and no function offered.
        assert searched["plugins"] == [{"id": "web", "engine": "exa", "max_results": 5}]
        assert searched["models"] == ["tools/primary"]
        assert last_turn(route.calls[1]) == {"role": "user", "content": "top world news today"}
        assert "tools" not in searched
        assert "stream" not in searched
        # The answer: the results at the end of the current turn, nothing to call.
        assert "tools" not in answered
        turn = last_turn(route.calls[2])
        assert turn["role"] == "user"
        assert turn["content"].startswith("what happened today?")
        assert "confirmed on Monday that it has deployed weapons" in turn["content"]
        messages = answered["messages"]
        assert isinstance(messages, list)
        assert all(message["role"] != "tool" for message in messages)

    @respx.mock
    async def test_the_last_event_carries_the_sources_and_the_whole_turns_cost(self) -> None:
        """All three requests are counted, or the budget sees a fraction of the turn."""
        respx.post(ENDPOINT).mock(
            side_effect=[
                asks_to_search(cost=0.012),
                search_found(cost=0.0094),
                answer(cost=0.004),
            ]
        )

        events = await drain(make_chain({"tools/primary"}))

        done = finished(events)
        assert [citation.title for citation in done.citations] == ["U.S. confirms weapons in space"]
        tokens = done.tokens
        assert tokens is not None
        assert tokens.cost == pytest.approx(0.0254)
        assert tokens.prompt == 16000 + 991 + 17500
        assert tokens.web_searches == 1

    @respx.mock
    async def test_the_caller_sees_one_final_event_and_no_tool_call(self) -> None:
        respx.post(ENDPOINT).mock(side_effect=[asks_to_search(), search_found(), answer()])

        events = await drain(make_chain({"tools/primary"}))

        assert sum(isinstance(event, StreamFinished) for event in events) == 1
        assert finished(events).tool_calls == ()

    @respx.mock
    async def test_a_failed_search_is_still_answered_and_told_to_say_so(self) -> None:
        refused = httpx.Response(
            400, json={"error": {"message": "Server tool request failed", "code": 400}}
        )
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(), refused, answer("I could not check that.")]

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["I could not check that."]
        assert "could not check current sources" in last_turn(route.calls[2])["content"]
        done = finished(events)
        assert done.citations == ()
        assert done.tokens is not None and done.tokens.web_searches == 0

    @respx.mock
    async def test_a_search_with_no_pages_counts_as_failed_but_its_fee_is_counted(self) -> None:
        nothing = httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0.007},
            },
        )
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(cost=0.012), nothing, answer(cost=0.004)]

        events = await drain(make_chain({"tools/primary"}))

        assert "could not check current sources" in last_turn(route.calls[2])["content"]
        tokens = finished(events).tokens
        assert tokens is not None and tokens.cost == pytest.approx(0.023)

    @respx.mock
    async def test_the_answer_goes_through_the_chain_policy(self) -> None:
        """A 429 on the answer request is retried like any other request."""
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(), search_found(), throttled(), answer()]

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["The headline is X."]
        assert len(route.calls) == 4

    @respx.mock
    async def test_malformed_arguments_search_on_what_the_user_said(self) -> None:
        broken = sse(
            data(
                {
                    "model": "tools/primary",
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c",
                                        "function": {"name": "web_search", "arguments": "{nope"},
                                    }
                                ]
                            }
                        }
                    ],
                }
            ),
            data(
                {
                    "model": "tools/primary",
                    "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
                }
            ),
            "data: [DONE]",
        )
        route = respx.post(ENDPOINT)
        route.side_effect = [broken, search_found(), answer()]

        await drain(make_chain({"tools/primary"}))

        assert last_turn(route.calls[1])["content"] == "what happened today?"

    @respx.mock
    async def test_the_model_that_asked_runs_the_search(self) -> None:
        """A fallback that asked searches through itself, not through the primary."""
        route = respx.post(ENDPOINT)
        route.side_effect = [throttled()] * PRIMARY_ATTEMPTS + [
            asks_to_search(model="free/one"),
            search_found(),
            answer(),
        ]

        await drain(make_chain({"tools/primary", "free/one", "free/two"}))

        assert body_of(route.calls[PRIMARY_ATTEMPTS + 1])["models"] == ["free/one"]


class TestARejectedToolCostsTheSearchNotTheAnswer:
    @respx.mock
    async def test_a_bad_request_offering_the_tool_is_retried_without_it(self) -> None:
        rejected = httpx.Response(400, json={"error": {"message": "no tools here", "code": 400}})
        route = respx.post(ENDPOINT)
        route.side_effect = [rejected, answer()]

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["The headline is X."]
        assert "tools" in body_of(route.calls[0])
        assert "tools" not in body_of(route.calls[1])

    @respx.mock
    async def test_a_bad_request_without_the_tool_still_fails_at_once(self) -> None:
        route = respx.post(ENDPOINT).mock(
            return_value=httpx.Response(400, json={"error": {"message": "bad", "code": 400}})
        )

        with pytest.raises(LLMBadRequest):
            await drain(make_chain())

        assert len(route.calls) == 1

    @respx.mock
    async def test_a_plain_error_offering_the_tool_retries_the_primary_without_it(self) -> None:
        """2026-09-22: a plain LLMError (a timeout or a 5xx) with no tool
        offered sends the turn straight to the fallback chain (see
        test_llm_chain.py and test_stream_chain.py). Carrying the tool, the
        tool is the one unusual thing in the request, so it is the first
        suspect and the primary still gets its remaining attempts, exactly as
        a rejected LLMBadRequest is handled above.
        """
        failed = httpx.Response(502, json={"error": {"message": "bad gateway", "code": 502}})
        route = respx.post(ENDPOINT)
        route.side_effect = [failed, answer()]

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["The headline is X."]
        assert len(route.calls) == 2
        assert "tools" in body_of(route.calls[0])
        second = body_of(route.calls[1])
        assert second["models"] == ["tools/primary"]
        assert "tools" not in second


class TestTheBufferedPath:
    @respx.mock
    async def test_ask_then_search_then_answer(self) -> None:
        asked = httpx.Response(
            200,
            json={
                "model": "tools/primary",
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": json.dumps({"query": "news"}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 16000, "completion_tokens": 20, "cost": 0.012},
            },
        )
        answered = httpx.Response(
            200,
            json={
                "model": "tools/primary",
                "choices": [
                    {"message": {"content": "The headline is X."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 17500, "completion_tokens": 60, "cost": 0.004},
            },
        )
        route = respx.post(ENDPOINT)
        route.side_effect = [asked, search_found(), answered]

        completion = await make_chain({"tools/primary"}).complete(MESSAGES)

        assert completion.text == "The headline is X."
        assert [c.title for c in completion.citations] == ["U.S. confirms weapons in space"]
        assert completion.cost == pytest.approx(0.0254)
        assert completion.web_searches == 1
        assert "deployed weapons" in last_turn(route.calls[2])["content"]
        assert "tools" not in body_of(route.calls[2])


def asks_for_several(*queries: str, cost: float = 0.012) -> httpx.Response:
    """Several calls in one streamed response, each at its own index, as carbon sent them."""
    frames = []
    for index, query in enumerate(queries):
        frames.append(
            data(
                {
                    "model": "tools/primary",
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": index,
                                        "id": f"call_{index}",
                                        "type": "function",
                                        "function": {"name": "web_search", "arguments": ""},
                                    }
                                ]
                            }
                        }
                    ],
                }
            )
        )
        frames.append(
            data(
                {
                    "model": "tools/primary",
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": index,
                                        "function": {"arguments": json.dumps({"query": query})},
                                    }
                                ]
                            }
                        }
                    ],
                }
            )
        )
    frames.append(
        data(
            {
                "model": "tools/primary",
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 16000, "completion_tokens": 40, "cost": cost},
            }
        )
    )
    return sse(*frames, "data: [DONE]")


def pages_for(request: httpx.Request) -> httpx.Response:
    """A search answered by its query, so concurrent searches cannot swap pages."""
    body = json.loads(request.content)
    if not body.get("plugins"):
        raise AssertionError("only searches are routed here")
    query = body["messages"][-1]["content"]
    slug = query.split()[0].lower()
    if slug == "nothing":
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0.007},
            },
        )
    pages = [
        {
            "type": "url_citation",
            "url_citation": {
                "url": f"https://{slug}.example/{rank}",
                "title": f"{query} page {rank}",
                "content": f"About {query}, page {rank}.",
            },
        }
        for rank in range(5)
    ]
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": "OK", "annotations": pages}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 5, "cost": 0.01},
        },
    )


class TestSeveralSearchesInOneTurn:
    """Probed 2026-11-24: carbon asks for two lookups as two calls in one response."""

    def mock(self, *queries: str) -> tuple[respx.Route, respx.Route]:
        searches = respx.post(ENDPOINT, json__plugins__0__id="web").mock(side_effect=pages_for)
        chat = respx.post(ENDPOINT)
        chat.side_effect = [asks_for_several(*queries), answer()]
        return searches, chat

    @respx.mock
    async def test_each_query_is_searched_and_one_answer_reads_them_all(self) -> None:
        searches, chat = self.mock("tokyo weather now", "formula one winner")

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["The headline is X."]
        assert sorted(last_turn(call)["content"] for call in searches.calls) == [
            "formula one winner",
            "tokyo weather now",
        ]
        assert len(chat.calls) == 2
        turn = last_turn(chat.calls[1])["content"]
        assert 'results for "tokyo weather now" and "formula one winner"' in turn
        assert "About tokyo weather now, page 0." in turn
        assert "About formula one winner, page 0." in turn
        assert "tools" not in body_of(chat.calls[1])

    @respx.mock
    async def test_the_pages_and_the_footer_take_from_each_search_in_turn(self) -> None:
        self.mock("tokyo weather now", "formula one winner")

        events = await drain(make_chain({"tools/primary"}))

        urls = [citation.url for citation in finished(events).citations]
        assert urls[:4] == [
            "https://tokyo.example/0",
            "https://formula.example/0",
            "https://tokyo.example/1",
            "https://formula.example/1",
        ]
        assert len(urls) == SEARCH.turn_pages

    @respx.mock
    async def test_every_search_is_counted_in_the_turns_cost(self) -> None:
        self.mock("tokyo weather now", "formula one winner")

        events = await drain(make_chain({"tools/primary"}))

        tokens = finished(events).tokens
        assert tokens is not None
        assert tokens.web_searches == 2
        assert tokens.cost == pytest.approx(0.012 + 0.01 + 0.01 + 0.004)

    @respx.mock
    async def test_no_more_than_the_cap_are_run(self) -> None:
        searches, _ = self.mock("alpha one", "bravo two", "charlie three", "delta four")

        await drain(make_chain({"tools/primary"}))

        assert len(searches.calls) == MAX_SEARCHES

    @respx.mock
    async def test_a_search_that_found_nothing_is_named_and_the_rest_answered(self) -> None:
        _, chat = self.mock("tokyo weather now", "nothing at all")

        events = await drain(make_chain({"tools/primary"}))

        turn = last_turn(chat.calls[1])["content"]
        assert "About tokyo weather now, page 0." in turn
        assert 'A web search for "nothing at all" was attempted and returned nothing' in turn
        tokens = finished(events).tokens
        assert tokens is not None and tokens.web_searches == 1


class TestTheAnswerResendsOnlyRecentHistory:
    @respx.mock
    async def test_a_search_that_found_nothing_cuts_nothing(self) -> None:
        """With no pages the model answers from what it knows: all of the conversation."""
        history = [
            {"role": "user", "content": "q " + "x" * 4000},
            {"role": "assistant", "content": "a"},
        ]
        kept = "[Lately in the group]\nchatter"
        messages = [MESSAGES[0], *history, {"role": "user", "content": f"{kept}\nSam: news?"}]
        search = WebSearch(engine="exa", max_results=5)
        chain = (
            ModelChain(
                OpenRouterClient("k", client=httpx.AsyncClient()),
                chain=CHAIN,
                max_tokens=2048,
                sleep=no_sleep,
                answer_history_tokens=0,
            )
            .with_search(search, frozenset({"tools/primary"}))
            .with_background((kept,))
        )
        nothing = httpx.Response(
            200, json={"choices": [{"message": {"content": "OK"}}], "usage": {"cost": 0.007}}
        )
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(), nothing, answer()]

        events = [event async for event in chain.stream(messages)]

        assert texts(events) == ["The headline is X."]
        sent = body_of(route.calls[2])["messages"]
        assert isinstance(sent, list)
        assert sent[1:-1] == history
        assert kept in sent[-1]["content"]
        assert "could not check current sources" in sent[-1]["content"]

    @respx.mock
    async def test_a_long_window_is_cut_on_the_answer_and_not_on_the_ask(self) -> None:
        history: list[dict[str, str]] = []
        for n in range(60):
            history.append({"role": "user", "content": f"q{n} " + "x" * 400})
            history.append({"role": "assistant", "content": f"a{n} " + "y" * 400})
        messages = [MESSAGES[0], *history, MESSAGES[-1]]
        search = WebSearch(engine="exa", max_results=5)
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=CHAIN,
            max_tokens=2048,
            sleep=no_sleep,
            answer_history_tokens=1000,
        ).with_search(search, frozenset({"tools/primary"}))
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(), search_found(), answer()]

        events = [event async for event in chain.stream(messages)]

        assert texts(events) == ["The headline is X."]
        asked, answered = body_of(route.calls[0]), body_of(route.calls[2])
        assert asked["messages"] == messages
        sent = answered["messages"]
        assert isinstance(sent, list)
        assert sent[0] == MESSAGES[0]
        assert sent[-1]["content"].startswith("what happened today?")
        middle = sent[1:-1]
        assert 0 < len(middle) < len(history)
        assert middle == history[-len(middle) :]
        assert middle[0]["role"] == "user"


class TestTheAnswerLeavesTheBackgroundOut:
    @respx.mock
    async def test_recall_and_chatter_ride_the_ask_and_not_the_answer(self) -> None:
        recalled, kept = "[Earlier in this chat]\nold talk", "[Lately in the group]\nchatter"
        turn = f"[Today is Monday]\n{recalled}\n{kept}\nSam: what happened today?"
        messages = [MESSAGES[0], {"role": "user", "content": turn}]
        chain = make_chain({"tools/primary"}).with_background((recalled, kept))
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(), search_found(), answer()]

        events = [event async for event in chain.stream(messages)]

        assert texts(events) == ["The headline is X."]
        assert last_turn(route.calls[0])["content"] == turn
        answered = last_turn(route.calls[2])["content"]
        assert answered.startswith("[Today is Monday]\nSam: what happened today?")
        assert "old talk" not in answered and "chatter" not in answered
        assert "deployed weapons" in answered


class TestClaudeOnlyTextNeverReachesASearch:
    @respx.mock
    async def test_a_call_with_no_query_searches_the_turn_without_it(self) -> None:
        """The links note is Claude's alone: the turn standing in as the query drops it too.

        An OpenRouter model asked to search with no query, so the user's turn
        is searched, and that search runs on OpenRouter with the web plugin.
        """
        note = "\n\n[Links in this message: https://hidden.example/doc?token=s3cret]"
        messages = [MESSAGES[0], {"role": "user", "content": f"Sam: what is this?{note}"}]
        chain = make_chain({"tools/primary"}).for_claude_only((note,))
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(query=""), search_found(), answer()]

        events = [event async for event in chain.stream(messages)]

        assert texts(events) == ["The headline is X."]
        assert len(route.calls) == 3
        for call in route.calls:
            assert "hidden.example" not in call.request.content.decode()
        assert "Sam: what is this?" in json.dumps(body_of(route.calls[1]))


class TestEachRequestNamesTheChatsSession:
    @respx.mock
    async def test_a_reply_view_names_it_on_the_ask_and_the_answer(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_to_search(), search_found(), answer()]

        await drain(make_chain({"tools/primary"}).for_chat(7))

        asked, searched, answered = (body_of(call) for call in route.calls)
        assert asked["session_id"] == answered["session_id"] == session_id(7)
        assert "session_id" not in searched

    @respx.mock
    async def test_the_shared_chain_names_none(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer())

        await drain(make_chain({"tools/primary"}))

        assert "session_id" not in body_of(route.calls[0])


def writes_its_search(*fragments: str, finish: str | None = "stop") -> httpx.Response:
    """The call as content and no usage frame, as the four read on 2026-11-24.

    How they ended was never recorded, so `finish` covers each possibility:
    an ordinary stop, a provider error, or no final frame at all (None).
    """
    frames = [
        data({"model": "tools/primary", "choices": [{"delta": {"content": text}}]})
        for text in fragments
    ]
    if finish is not None:
        frames.append(
            data({"model": "tools/primary", "choices": [{"delta": {}, "finish_reason": finish}]})
        )
    return sse(*frames, "data: [DONE]")


class TestASearchWrittenAsTextIsRun:
    @respx.mock
    async def test_it_is_searched_and_answered_and_never_shown(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [
            writes_its_search("call:web_", "search{query:Harbor Ferry", " timetable change}"),
            search_found(),
            answer("The ferry's timetable has changed."),
        ]

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["The ferry's timetable has changed."]
        searched = body_of(route.calls[1])
        assert searched["plugins"]
        assert last_turn(route.calls[1])["content"] == "Harbor Ferry timetable change"
        assert finished(events).citations

    @respx.mock
    async def test_with_no_final_frame_it_is_still_searched(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [
            writes_its_search('{[web_search: "chair reviews reddit"]}', finish=None),
            search_found(),
            answer("Reviews are mixed."),
        ]

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["Reviews are mixed."]
        assert last_turn(route.calls[1])["content"] == "chair reviews reddit"

    @respx.mock
    async def test_ended_by_a_provider_error_it_falls_back_with_nothing_shown(self) -> None:
        """Held, nothing reached the chat, so the chain may still try another model."""
        route = respx.post(ENDPOINT)
        route.side_effect = [
            writes_its_search("call:web_search{query:f1 winner}", finish="error"),
            answer("Verstappen won.", model="free/one"),
        ]

        events = await drain(make_chain({"tools/primary"}))

        assert texts(events) == ["Verstappen won."]
        assert finished(events).model == "free/one"

    @respx.mock
    async def test_an_answer_that_only_starts_alike_streams_whole(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [writes_its_search("c", "alm down, ", "it is fine")]

        events = await drain(make_chain({"tools/primary"}))

        assert "".join(texts(events)) == "calm down, it is fine"
        assert len(route.calls) == 1

    @respx.mock
    async def test_without_search_the_text_is_left_alone(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [writes_its_search("call:web_search{query:x}")]

        events = await drain(make_chain())

        assert "".join(texts(events)) == "call:web_search{query:x}"
        assert len(route.calls) == 1

    @respx.mock
    async def test_the_buffered_path_runs_it_too(self) -> None:
        written = httpx.Response(
            200,
            json={
                "model": "tools/primary",
                "choices": [
                    {
                        "message": {"content": '{[web_search: "chair reviews reddit"]}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 9000, "completion_tokens": 20, "cost": 0.01},
            },
        )
        answered = httpx.Response(
            200,
            json={
                "model": "tools/primary",
                "choices": [
                    {"message": {"content": "Reviews are mixed."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 9500, "completion_tokens": 30, "cost": 0.01},
            },
        )
        route = respx.post(ENDPOINT)
        route.side_effect = [written, search_found(), answered]

        completion = await make_chain({"tools/primary"}).complete(MESSAGES)

        assert completion.text == "Reviews are mixed."
        assert last_turn(route.calls[1])["content"] == "chair reviews reddit"


class RecordingLog:
    """Stands in for the module's logger and keeps every call, at any level."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def __getattr__(self, level: str) -> Any:
        def record(event: str, **fields: Any) -> None:
            self.calls.append((level, event, fields))

        return record

    def fields(self, event: str) -> dict[str, Any]:
        return next(fields for _, name, fields in self.calls if name == event)


class TestEachRequestNamesItsProvider:
    """A searched turn sends the same history twice, seconds apart.

    Whether the second reuses the first's prompt cache depends on both landing
    on the same provider, since a cache lives with one. Measured 2026-09-22:
    three of five searched turns cached nothing on either request.
    """

    @respx.mock
    async def test_the_ask_and_the_answer_each_carry_theirs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = RecordingLog()
        monkeypatch.setattr(chain_module, "log", recorder)
        respx.post(ENDPOINT).side_effect = [
            asks_to_search(provider="Google AI Studio"),
            search_found(),
            answer(provider="Google"),
        ]

        events = await drain(make_chain({"tools/primary"}))

        assert recorder.fields("search_requested")["provider"] == "Google AI Studio"
        assert finished(events).provider == "Google"
