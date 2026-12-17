"""The chain with a Claude head (Phase 17, PROJECT_PLAN.md 5.8).

The Claude client is a fake that records what it was asked and replays
outcomes; the OpenRouter entries underneath are respx fixtures, as in
test_llm_chain.py. No live calls and no real sleeping.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any, ClassVar

import httpx
import pytest
import respx

from gptbot.db import usage
from gptbot.db.session import Database
from gptbot.llm.budget import CLAUDE_MAX_TOKENS_CEILING
from gptbot.llm.chain import PRIMARY_ATTEMPTS, ModelChain
from gptbot.llm.claude import carries_server_tools
from gptbot.llm.client import BASE_URL, Completion, OpenRouterClient
from gptbot.llm.errors import (
    EmptyCompletion,
    LLMBadRequest,
    LLMCreditExhausted,
    LLMQuotaExhausted,
    LLMRateLimited,
    LLMRefused,
)
from gptbot.llm.image import IMAGE_TOOL_NAME, ImageGeneration
from gptbot.llm.search import ToolCall, WebSearch
from gptbot.llm.spend import CREDIT_RECHECK, CreditWall, credit_cycle_start, free_entries
from gptbot.llm.stream import ContentDelta, StreamFinished
from tests.unit.test_stream_chain import content, finish, sse

ENDPOINT = f"{BASE_URL}/chat/completions"
HEAD = "anthropic:claude-opus-5-5"
CHAIN = [HEAD, "f/one", "f/two"]
MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]


def answer(text: str = "from claude", model: str = HEAD) -> Completion:
    return Completion(
        text=text,
        model=model,
        provider="anthropic",
        prompt_tokens=10,
        completion_tokens=5,
        reasoning_tokens=0,
        cached_tokens=0,
        cost=0.001,
    )


def finished(model: str = HEAD, **extra: Any) -> StreamFinished:
    return StreamFinished(
        model=model,
        provider="anthropic",
        finish_reason="stop",
        usage={"prompt_tokens": 10, "completion_tokens": 5},
        **extra,
    )


def ok(model: str = "f/one", content: str = "from openrouter") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "provider": "Test",
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )


def ok_stream(model: str = "f/one", content: str = "from openrouter") -> httpx.Response:
    frames = [
        {"model": model, "choices": [{"delta": {"content": content}}]},
        {
            "model": model,
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    ]
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def spent() -> LLMCreditExhausted:
    return LLMCreditExhausted("Your credit balance is too low to access the Anthropic API.")


class FakeClaude:
    """Replays one outcome per request: a Completion, a list of stream events, or an error."""

    web_fetch = False
    code_execution = False

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def server_tools(
        self, *, structured: bool = False, functions: list[str] | None = None
    ) -> list[str]:
        # As ClaudeClient decides, from the same two switches.
        if structured or (functions is not None and not carries_server_tools(functions)):
            return []
        return [
            name
            for name, on in (("web_fetch", self.web_fetch), ("code_execution", self.code_execution))
            if on
        ]

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        effort: str,
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        chat_id: int | None = None,
        written: list[str] | None = None,
        withdraw: bool = False,
        container: str | None = None,
    ) -> Completion:
        self.calls.append(
            {
                "model": model,
                "max_tokens": max_tokens,
                "effort": effort,
                "tools": tools,
                "messages": messages,
                "output_schema": output_schema,
                "chat_id": chat_id,
                "written": written,
                "withdraw": withdraw,
                "container": container,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, Completion)
        if written is not None:
            # As the real client does, the moment the response lands.
            written.extend(outcome.files)
        return outcome

    def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        effort: str,
        tools: list[dict[str, Any]] | None = None,
        chat_id: int | None = None,
        written: list[str] | None = None,
        withdraw: bool = False,
        container: str | None = None,
    ) -> AsyncIterator[Any]:
        self.calls.append(
            {
                "model": model,
                "max_tokens": max_tokens,
                "effort": effort,
                "tools": tools,
                "messages": messages,
                "chat_id": chat_id,
                "written": written,
                "withdraw": withdraw,
                "container": container,
            }
        )
        outcome = self.outcomes.pop(0)

        async def events() -> AsyncIterator[Any]:
            if isinstance(outcome, Exception):
                raise outcome
            for event in outcome:
                if isinstance(event, Exception):
                    raise event
                yield event

        return events()


class Recorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def make_chain(
    claude: FakeClaude,
    *,
    chain: list[str] | None = None,
    credit: CreditWall | None = None,
    sleeper: Recorder | None = None,
    claude_max_tokens: int | None = None,
) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=chain or CHAIN,
        max_tokens=2000,
        reasoning_effort="low",
        sleep=sleeper or Recorder(),
        claude=claude,  # type: ignore[arg-type]
        claude_effort="high",
        claude_max_tokens=claude_max_tokens,
        credit=credit,
    )


def sent_models(index: int) -> list[str]:
    return list(json.loads(respx.calls[index].request.content)["models"])


async def collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [event async for event in stream]


class TestBuffered:
    @respx.mock
    async def test_the_claude_head_answers_without_touching_openrouter(self) -> None:
        claude = FakeClaude(answer())

        completion = await make_chain(claude).complete(MESSAGES)

        assert completion.model == HEAD
        assert len(respx.calls) == 0
        # Its own effort, not LLM_REASONING_EFFORT.
        assert claude.calls[0]["effort"] == "high"
        assert claude.calls[0]["model"] == HEAD

    @respx.mock
    async def test_spent_credit_hands_the_turn_on_and_walls_claude(self) -> None:
        respx.post(ENDPOINT).mock(return_value=ok())
        claude = FakeClaude(spent())
        credit = CreditWall()
        chain = make_chain(claude, credit=credit)

        completion = await chain.complete(MESSAGES)

        assert completion.model == "f/one"
        assert len(claude.calls) == 1
        assert sent_models(0) == ["f/one", "f/two"]
        assert credit.stands()

        # The next turn skips Claude, and the next entry leads alone, retries and all.
        await chain.complete(MESSAGES)
        assert len(claude.calls) == 1
        assert sent_models(1) == ["f/one"]

    @respx.mock
    async def test_the_wall_comes_down_when_its_time_passes(self) -> None:
        claude = FakeClaude(answer())
        credit = CreditWall(until=dt.datetime.now(tz=dt.UTC) - dt.timedelta(seconds=1))

        completion = await make_chain(claude, credit=credit).complete(MESSAGES)

        assert completion.model == HEAD

    @respx.mock
    async def test_the_wall_is_shared_by_every_view_of_the_chain(self) -> None:
        respx.post(ENDPOINT).mock(return_value=ok())
        claude = FakeClaude(spent())
        chain = make_chain(claude)

        await chain.led_by("f/two").led_by(HEAD).complete(MESSAGES)

        assert chain.credit.stands()

    @respx.mock
    async def test_a_refusal_hands_the_turn_on_without_a_retry(self) -> None:
        respx.post(ENDPOINT).mock(return_value=ok())
        claude = FakeClaude(LLMRefused("declined", category="cyber"))
        chain = make_chain(claude)

        completion = await chain.complete(MESSAGES)

        assert completion.model == "f/one"
        assert len(claude.calls) == 1
        assert not chain.credit.stands()

    @respx.mock
    async def test_a_claude_bad_request_does_not_fail_the_turn(self) -> None:
        """On Claude a 400 is about the translated request, not every model's."""
        respx.post(ENDPOINT).mock(return_value=ok())
        claude = FakeClaude(LLMBadRequest("messages: bad"))

        completion = await make_chain(claude).complete(MESSAGES)

        assert completion.model == "f/one"

    @respx.mock
    async def test_a_claude_rate_limit_is_retried_like_any_head(self) -> None:
        sleeper = Recorder()
        claude = FakeClaude(LLMRateLimited("slow down", retry_after=3.0), answer())

        completion = await make_chain(claude, sleeper=sleeper).complete(MESSAGES)

        assert completion.model == HEAD
        assert len(claude.calls) == 2
        assert 3.0 <= sleeper.delays[0] <= 5.0

    @respx.mock
    async def test_a_starved_claude_reply_widens_like_any_other(self) -> None:
        claude = FakeClaude(EmptyCompletion("empty", finish_reason="length"), answer())

        completion = await make_chain(claude).complete(MESSAGES)

        assert completion.model == HEAD
        assert len(claude.calls) == 2

    async def test_a_chain_of_claude_alone_says_when_the_credit_returns(self) -> None:
        credit = CreditWall(until=dt.datetime.now(tz=dt.UTC) + dt.timedelta(minutes=30))

        with pytest.raises(LLMQuotaExhausted) as caught:
            await make_chain(FakeClaude(), chain=[HEAD], credit=credit).complete(MESSAGES)

        assert caught.value.resets_in is not None and 1700 < caught.value.resets_in <= 1800

    async def test_running_out_on_a_claude_only_chain_says_when(self) -> None:
        with pytest.raises(LLMQuotaExhausted):
            await make_chain(FakeClaude(spent()), chain=[HEAD]).complete(MESSAGES)

    @respx.mock
    async def test_tools_reach_a_claude_entry_the_catalogue_does_not_list(self) -> None:
        claude = FakeClaude(answer())
        chain = make_chain(claude).with_search(WebSearch(), frozenset({"f/one"}))

        await chain.complete(MESSAGES)

        assert [tool["function"]["name"] for tool in claude.calls[0]["tools"]] == ["web_search"]

    @respx.mock
    async def test_link_reading_shows_in_what_the_attempt_was_offered(self) -> None:
        claude = FakeClaude(answer())
        claude.web_fetch = True
        chain = make_chain(claude).with_search(WebSearch(), frozenset())

        assert chain._offered([HEAD], [WebSearch().tool()]) == ["web_search", "web_fetch"]
        assert chain._offered(["f/one"], [WebSearch().tool()]) == ["web_search"]
        assert chain._offered([HEAD], None) is None

    @respx.mock
    async def test_code_execution_shows_in_what_the_attempt_was_offered(self) -> None:
        """A turn that ran code once logged a tool list without it."""
        claude = FakeClaude(answer())
        claude.web_fetch = True
        claude.code_execution = True
        chain = make_chain(claude).with_search(WebSearch(), frozenset())

        assert chain._offered([HEAD], [WebSearch().tool()]) == [
            "web_search",
            "web_fetch",
            "code_execution",
        ]
        assert chain._offered(["f/one"], [WebSearch().tool()]) == ["web_search"]
        # Neither rides beside structured output, so neither is logged there.
        assert chain._offered([HEAD], [WebSearch().tool()], structured=True) == ["web_search"]

    @respx.mock
    async def test_set_reminder_alone_is_logged_without_server_tools(self) -> None:
        """Offering only set_reminder adds neither, so the log names neither."""
        from gptbot.llm.reminder import REMINDER_TOOL

        claude = FakeClaude(answer())
        claude.web_fetch = True
        claude.code_execution = True
        chain = make_chain(claude)

        assert chain._offered([HEAD], [REMINDER_TOOL]) == ["set_reminder"]
        assert chain._offered([HEAD], [WebSearch().tool(), REMINDER_TOOL]) == [
            "web_search",
            "set_reminder",
            "web_fetch",
            "code_execution",
        ]


class TestStreamed:
    @respx.mock
    async def test_the_claude_head_streams(self) -> None:
        claude = FakeClaude([ContentDelta("Hi "), ContentDelta("there"), finished()])

        events = await collect(make_chain(claude).stream(MESSAGES))

        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["Hi ", "there"]
        assert isinstance(events[-1], StreamFinished) and events[-1].model == HEAD
        assert len(respx.calls) == 0

    @respx.mock
    async def test_spent_credit_before_any_text_streams_from_openrouter(self) -> None:
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        claude = FakeClaude(spent())
        chain = make_chain(claude)

        events = await collect(chain.stream(MESSAGES))

        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["from openrouter"]
        assert len(claude.calls) == 1
        assert chain.credit.stands()

    @respx.mock
    async def test_a_refusal_after_text_is_shown_is_final(self) -> None:
        claude = FakeClaude([ContentDelta("Sure, "), LLMRefused("declined")])

        with pytest.raises(LLMRefused):
            await collect(make_chain(claude).stream(MESSAGES))

        assert len(respx.calls) == 0

    @respx.mock
    async def test_a_refusal_before_text_streams_from_openrouter(self) -> None:
        respx.post(ENDPOINT).mock(return_value=ok_stream())
        claude = FakeClaude(LLMRefused("declined"))

        events = await collect(make_chain(claude).stream(MESSAGES))

        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["from openrouter"]
        assert len(claude.calls) == 1

    @respx.mock
    async def test_a_line_before_a_picture_call_is_kept_apart_from_the_answer(self) -> None:
        call = ToolCall(id="toolu_1", name=IMAGE_TOOL_NAME, arguments='{"prompt": "a cat"}')
        claude = FakeClaude(
            [ContentDelta("On it!"), finished(tool_calls=(call,))],
            [ContentDelta("No more pictures today."), finished()],
        )
        chain = make_chain(claude).with_images(
            ImageGeneration(model="img/model"), frozenset(), withheld="limit"
        )

        events = await collect(chain.stream(MESSAGES))

        assert [e.text for e in events if isinstance(e, ContentDelta)] == [
            "On it!",
            "\n\n",
            "No more pictures today.",
        ]
        # The answer is sent the same tools, withdrawn, so the cache is read.
        assert claude.calls[1]["tools"] == claude.calls[0]["tools"]
        assert [c["withdraw"] for c in claude.calls] == [False, True]


class TestToolsKeptForTheAnswer:
    """2026-12-16: the answer after a function reads the cache the asking request wrote."""

    CALL = ToolCall(id="toolu_1", name=IMAGE_TOOL_NAME, arguments='{"prompt": "a cat"}')
    LONG: ClassVar[list[dict[str, Any]]] = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "old " * 3000},
        {"role": "assistant", "content": "older reply"},
        {"role": "user", "content": "[Chatter]\ndraw a cat"},
    ]

    def drawing(self, claude: FakeClaude, *rest: str, head: str = HEAD) -> ModelChain:
        return (
            make_chain(claude)
            .headed_by(head, list(rest) or ["f/one"])
            .with_images(ImageGeneration(model="img/model"), frozenset(), withheld="limit")
            .with_background(("[Chatter]",))
        )

    async def run(self, chain: ModelChain, *, streamed: bool) -> str:
        if not streamed:
            return (await chain.complete(self.LONG)).text
        events = await collect(chain.stream(self.LONG))
        return "".join(e.text for e in events if isinstance(e, ContentDelta))

    def asks(self, streamed: bool, model: str = HEAD) -> Any:
        if streamed:
            return [finished(model=model, tool_calls=(self.CALL,))]
        return replace(answer("", model=model), tool_calls=(self.CALL,))

    def says(self, streamed: bool, text: str = "No picture today.", model: str = HEAD) -> Any:
        return (
            [ContentDelta(text), finished(model=model)] if streamed else answer(text, model=model)
        )

    @pytest.mark.parametrize("streamed", [True, False])
    async def test_the_answer_keeps_the_window_and_the_tools(self, streamed: bool) -> None:
        claude = FakeClaude(self.asks(streamed), self.says(streamed))

        assert await self.run(self.drawing(claude), streamed=streamed) == "No picture today."

        asked, answered = claude.calls
        assert answered["withdraw"] and not asked["withdraw"]
        assert answered["tools"] == asked["tools"]
        # Byte for byte up to the current turn, which is what the cache needs.
        assert answered["messages"][:-1] == asked["messages"][:-1]
        turn = answered["messages"][-1]["content"]
        assert "draw a cat" in turn and "[Chatter]" not in turn

    @pytest.mark.parametrize("streamed", [True, False])
    @pytest.mark.parametrize(
        "failure",
        [
            LLMBadRequest("tool_removal is not supported"),
            EmptyCompletion("nothing", finish_reason="tool_calls"),
        ],
    )
    async def test_a_refused_withdrawal_asks_the_same_model_the_old_way(
        self, failure: Exception, streamed: bool
    ) -> None:
        claude = FakeClaude(self.asks(streamed), failure, self.says(streamed))

        assert await self.run(self.drawing(claude), streamed=streamed) == "No picture today."

        last = claude.calls[-1]
        assert last["tools"] is None and not last["withdraw"]
        assert len(last["messages"]) == 2

    @respx.mock
    @pytest.mark.parametrize("streamed", [True, False])
    async def test_a_refused_withdrawal_under_the_head_is_retried_too(self, streamed: bool) -> None:
        failed = httpx.Response(502, json={"error": {"message": "down"}})
        respx.post(ENDPOINT).mock(return_value=failed)
        claude = FakeClaude(
            self.asks(streamed), LLMBadRequest("no tool_removal"), self.says(streamed)
        )

        text = await self.run(self.drawing(claude, HEAD, head="f/one"), streamed=streamed)

        assert text == "No picture today."
        assert [c["withdraw"] for c in claude.calls] == [False, True, False]

    @respx.mock
    @pytest.mark.parametrize("streamed", [True, False])
    async def test_the_failover_gets_the_lean_answer_with_no_tools(self, streamed: bool) -> None:
        reply = ok_stream() if streamed else ok()
        route = respx.post(ENDPOINT).mock(return_value=reply)
        claude = FakeClaude(self.asks(streamed), LLMRefused("declined"))

        assert await self.run(self.drawing(claude), streamed=streamed) == "from openrouter"

        body = json.loads(route.calls.last.request.content)
        assert "tools" not in body
        assert "old old" not in json.dumps(body["messages"])
        assert "tool_removal" not in json.dumps(body)

    @pytest.mark.parametrize(
        ("head", "served"),
        [
            # One that does not take it, and one whose own fallback answered.
            ("anthropic:claude-opus-4-7", "anthropic:claude-opus-4-7"),
            (HEAD, "anthropic:claude-opus-4-8"),
        ],
    )
    async def test_an_entry_with_no_cache_to_read_is_sent_no_tools(
        self, head: str, served: str
    ) -> None:
        claude = FakeClaude(self.asks(True, served), self.says(True))

        await self.run(self.drawing(claude, head=head), streamed=True)

        assert claude.calls[1]["tools"] is None and not claude.calls[1]["withdraw"]

    async def test_a_history_search_keeps_its_whole_turn(self) -> None:
        """Never lean: the search covers only what lies before the window."""
        call = ToolCall(id="toolu_1", name="search_history", arguments='{"query": "cats"}')

        async def found(_: Any) -> str | None:
            return None

        claude = FakeClaude([finished(tool_calls=(call,))], self.says(True))
        chain = self.drawing(claude).with_history(found, frozenset())

        await self.run(chain, streamed=True)

        # Only itself is taken back.
        assert claude.calls[1]["withdraw"] == {"search_history"}
        assert claude.calls[1]["tools"] == claude.calls[0]["tools"]
        assert "[Chatter]" in claude.calls[1]["messages"][-1]["content"]

    @pytest.mark.parametrize("streamed", [True, False])
    async def test_a_picture_can_be_asked_for_after_a_history_search(self, streamed: bool) -> None:
        """2026-12-16: asked to draw "this", it looked up what that was, then had no tools."""
        look = ToolCall(id="toolu_0", name="search_history", arguments='{"query": "cats"}')

        async def found(_: Any) -> str | None:
            return "[Earlier in this chat]\nSam: a ginger one\n[End]"

        looks = replace(answer(""), tool_calls=(look,), files=("f1",))
        claude = FakeClaude(
            [finished(tool_calls=(look,), files=("f1",))] if streamed else looks,
            self.asks(streamed),
            self.says(streamed),
        )
        drawn: list[str] = []

        def draw(request: Any) -> Any:
            drawn.append(request.prompt)
            return "started"

        chain = (
            make_chain(claude)
            .with_images(ImageGeneration(model="img/model"), frozenset(), withheld="funds")
            .with_history(found, frozenset())
            .with_drawing(draw)
        )

        if streamed:
            end = (await collect(chain.stream(self.LONG)))[-1]
            assert isinstance(end, StreamFinished) and end.tokens is not None
            spent = end.tokens.prompt
        else:
            end = await chain.complete(self.LONG)
            spent = end.prompt_tokens

        assert drawn == ["a cat"]
        # All three requests are billed, and what the first wrote is kept.
        assert spent == 30 and end.files == ("f1",)
        asked, looked, answered = claude.calls
        assert [c["withdraw"] for c in claude.calls] == [False, {"search_history"}, True]
        assert asked["tools"] == looked["tools"] == answered["tools"]
        assert asked["messages"][:-1] == looked["messages"][:-1] == answered["messages"][:-1]
        # What was found is still there for the answer.
        assert "a ginger one" in answered["messages"][-1]["content"]

    @pytest.mark.parametrize("streamed", [True, False])
    async def test_a_refused_part_withdrawal_still_offers_the_rest(self, streamed: bool) -> None:
        look = ToolCall(id="toolu_0", name="search_history", arguments='{"query": "cats"}')

        async def found(_: Any) -> str | None:
            return None

        claude = FakeClaude(
            [finished(tool_calls=(look,))] if streamed else replace(answer(""), tool_calls=(look,)),
            LLMBadRequest("no tool_removal"),
            self.says(streamed, "A cat."),
        )
        chain = self.drawing(claude).with_history(found, frozenset())

        assert await self.run(chain, streamed=streamed) == "A cat."

        last = claude.calls[-1]
        assert last["withdraw"] is False
        assert [t["function"]["name"] for t in last["tools"]] == [IMAGE_TOOL_NAME]


class TestFilesFromCode:
    """Phase 20: what code execution wrote, carried to the handler on every path."""

    CALL = ToolCall(id="toolu_1", name=IMAGE_TOOL_NAME, arguments='{"prompt": "a trophy"}')

    def drawing(self, claude: FakeClaude) -> ModelChain:
        return make_chain(claude).with_images(
            ImageGeneration(model="img/model"), frozenset(), withheld="limit"
        )

    @respx.mock
    async def test_code_run_before_a_picture_call_keeps_its_files(self) -> None:
        """Until 2026-10-27 the answer replaced them, so they were neither sent nor deleted."""
        claude = FakeClaude(
            replace(answer("Charting it."), tool_calls=(self.CALL,), files=("file_a",)),
            replace(answer("Chart's up, no trophy today."), files=()),
        )

        completion = await self.drawing(claude).complete(MESSAGES)

        assert completion.files == ("file_a",)

    @respx.mock
    async def test_streamed_too(self) -> None:
        claude = FakeClaude(
            [finished(tool_calls=(self.CALL,), files=("file_a",))],
            [ContentDelta("Chart's up, no trophy today."), finished()],
        )

        events = await collect(self.drawing(claude).stream(MESSAGES))

        assert isinstance(events[-1], StreamFinished)
        assert events[-1].files == ("file_a",)

    @respx.mock
    async def test_every_attempt_writes_into_the_turns_record(self) -> None:
        """Including one that fails after its code ran, so the handler can delete it."""
        written: list[str] = []
        claude = FakeClaude(answer(), [ContentDelta("hi"), finished()])
        recording = make_chain(claude).for_chat(7).recording_files(written)
        # Carried through every view composed after it, as the chat ID is.
        composed = recording.led_by(HEAD).with_search(WebSearch(), frozenset())

        await composed.complete(MESSAGES)
        await collect(composed.stream(MESSAGES))

        assert [call["written"] for call in claude.calls] == [written, written]
        assert all(call["written"] is written for call in claude.calls)
        assert make_chain(FakeClaude())._written is None  # noqa: SLF001


class TestCreditWall:
    def test_a_refusal_naming_no_time_walls_for_the_recheck_interval(self) -> None:
        now = dt.datetime(2026, 11, 1, 12, tzinfo=dt.UTC)
        wall = CreditWall()

        until = wall.raise_until(None, now=now)

        assert until == now + CREDIT_RECHECK
        assert wall.stands(now=now)
        assert not wall.stands(now=until)

    def test_a_named_time_is_kept(self) -> None:
        now = dt.datetime(2026, 11, 1, 12, tzinfo=dt.UTC)
        named = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)

        assert CreditWall().raise_until(named, now=now) == named

    def test_a_named_time_already_past_falls_back_to_the_recheck(self) -> None:
        now = dt.datetime(2026, 11, 1, 12, tzinfo=dt.UTC)

        assert CreditWall().raise_until(now - dt.timedelta(days=1), now=now) == now + CREDIT_RECHECK

    @pytest.mark.parametrize(
        ("now", "start"),
        [
            (dt.datetime(2026, 11, 30, 9, tzinfo=dt.UTC), dt.datetime(2026, 11, 26, tzinfo=dt.UTC)),
            (dt.datetime(2026, 11, 26, 0, tzinfo=dt.UTC), dt.datetime(2026, 11, 26, tzinfo=dt.UTC)),
            (dt.datetime(2026, 11, 10, 9, tzinfo=dt.UTC), dt.datetime(2026, 10, 26, tzinfo=dt.UTC)),
            (dt.datetime(2027, 1, 10, 9, tzinfo=dt.UTC), dt.datetime(2026, 12, 26, tzinfo=dt.UTC)),
        ],
    )
    def test_the_cycle_starts_on_the_reset_day(self, now: dt.datetime, start: dt.datetime) -> None:
        assert credit_cycle_start(26, now=now) == start


class TestCashAndCredit:
    async def test_the_cash_budget_leaves_claude_out(self, database: Database) -> None:
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=1,
                model=HEAD,
                prompt_tokens=1,
                completion_tokens=1,
                streamed=True,
                cost=2.0,
            )
            await usage.record(
                db,
                chat_id=1,
                model="f/one",
                prompt_tokens=1,
                completion_tokens=1,
                streamed=True,
                cost=0.5,
            )
            await db.commit()

        async with database.session() as db:
            assert await usage.month_to_date_cost(db) == pytest.approx(0.5)
            assert await usage.credit_spent_since(
                db, dt.datetime.now(tz=dt.UTC) - dt.timedelta(days=1)
            ) == pytest.approx(2.0)

    async def test_openrouters_anthropic_slug_is_cash(self, database: Database) -> None:
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=1,
                model="anthropic/claude-opus-5.5",
                prompt_tokens=1,
                completion_tokens=1,
                streamed=True,
                cost=1.0,
            )
            await db.commit()

        async with database.session() as db:
            assert await usage.month_to_date_cost(db) == pytest.approx(1.0)

    async def test_claude_entries_answer_past_the_cash_wall(self) -> None:
        class Listing:
            async def free_model_ids(self) -> set[str]:
                return {"f/two"}

        free, how = await free_entries(CHAIN, Listing())  # type: ignore[arg-type]

        assert (free, how) == ([HEAD, "f/two"], "catalogue")

    def test_the_primary_retry_count_is_unchanged(self) -> None:
        assert PRIMARY_ATTEMPTS == 3


class TestTheCheckChain:
    """checked_by: the chime check's own chain (Phase 17 step 4)."""

    def test_a_claude_check_fails_over_to_the_first_openrouter_entry(self) -> None:
        chain = make_chain(FakeClaude())

        check = chain.checked_by("anthropic:claude-haiku-5-5", effort="low", max_tokens=1000)

        assert check.chain == ["anthropic:claude-haiku-5-5", "f/one"]
        assert check.claude_effort == "low" and check.reasoning_effort == "low"
        assert check.max_tokens == 1000
        assert check.credit is chain.credit

    def test_an_openrouter_check_model_runs_alone(self) -> None:
        check = make_chain(FakeClaude()).checked_by("f/two", effort="low", max_tokens=1000)

        assert check.chain == ["f/two"]

    @respx.mock
    async def test_the_check_asks_claude_for_structured_output(self) -> None:
        claude = FakeClaude(answer('{"speak": false, "reply_to": null}'))
        check = make_chain(claude).checked_by(
            "anthropic:claude-haiku-5-5", effort="low", max_tokens=1000
        )
        schema = {"type": "object"}

        completion = await check.complete(MESSAGES, output_schema=schema)

        assert completion.text == '{"speak": false, "reply_to": null}'
        assert claude.calls[0]["output_schema"] == schema
        assert claude.calls[0]["model"] == "anthropic:claude-haiku-5-5"
        assert claude.calls[0]["effort"] == "low"
        assert len(respx.calls) == 0

    @respx.mock
    async def test_a_walled_claude_check_runs_on_openrouter(self) -> None:
        """A reply that found the credit spent stops the check trying Claude too."""
        respx.post(ENDPOINT).mock(return_value=ok(content='{"speak": false}'))
        claude = FakeClaude()
        chain = make_chain(claude)
        chain.credit.raise_until(None)

        completion = await chain.checked_by(
            "anthropic:claude-haiku-5-5", effort="low", max_tokens=1000
        ).complete(MESSAGES, output_schema={"type": "object"})

        assert completion.model == "f/one"
        assert claude.calls == []
        assert sent_models(0) == ["f/one"]


class TestTheReplyNamesItsChat:
    """Cache diagnostics: a reply view tells the Claude client which chat it answers."""

    @respx.mock
    async def test_a_reply_view_passes_the_chat_buffered_and_streamed(self) -> None:
        claude = FakeClaude(answer(), [ContentDelta("hi"), finished()])
        chain = make_chain(claude).for_chat(7)

        await chain.complete(MESSAGES)
        await collect(chain.stream(MESSAGES))

        assert [call["chat_id"] for call in claude.calls] == [7, 7]

    @respx.mock
    async def test_the_shared_chain_names_no_chat(self) -> None:
        claude = FakeClaude(answer())

        await make_chain(claude).complete(MESSAGES)

        assert claude.calls[0]["chat_id"] is None

    @respx.mock
    async def test_the_chat_survives_every_later_view(self) -> None:
        """Pin, vision, search and /retry all compose after it."""
        claude = FakeClaude(answer())
        chain = (
            make_chain(claude)
            .for_chat(7)
            .led_by("f/one")
            .led_by(HEAD)
            .restricted_to([HEAD, "f/one"])
            .with_search(WebSearch(), frozenset({"f/one"}))
            .excluding("f/one")
        )

        await chain.complete(MESSAGES)

        assert claude.calls[0]["chat_id"] == 7

    @respx.mock
    async def test_a_chime_check_is_not_part_of_the_conversation(self) -> None:
        """Its own prompt and model would read as a change on every reply."""
        claude = FakeClaude(answer("{}", model="anthropic:claude-haiku-5-5"))
        check = (
            make_chain(claude)
            .for_chat(7)
            .checked_by("anthropic:claude-haiku-5-5", effort="low", max_tokens=1000)
        )

        await check.complete(MESSAGES, output_schema={"type": "object"})

        assert claude.calls[0]["chat_id"] is None


class TestATurnIsNamedForItsChat:
    """handlers/chat.py::_prepare, which every reply, chime and /retry goes through."""

    def message(self) -> Any:
        from telegram import Chat, Message, User

        return Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=User(id=7, first_name="T", is_bot=False),
            text="hello",
        )

    async def test_with_a_claude_client_the_turn_names_its_chat(self, database: Database) -> None:
        from unittest.mock import MagicMock

        from gptbot.handlers import chat as chat_handler
        from gptbot.llm.claude import ClaudeClient

        claude = FakeClaude(answer())
        bot_data = {
            chat_handler.CHAIN_KEY: make_chain(claude),
            chat_handler.DB_KEY: database,
            chat_handler.CLAUDE_KEY: MagicMock(spec=ClaudeClient),
        }

        turn = await chat_handler._prepare(self.message(), bot_data)  # noqa: SLF001
        assert turn is not None
        await turn.chain.complete(MESSAGES)

        assert claude.calls[0]["chat_id"] == 7

    async def test_without_one_the_turn_is_still_named_for_its_chat(
        self, database: Database
    ) -> None:
        """An OpenRouter request names the chat's session, Claude client or not."""
        from gptbot.handlers import chat as chat_handler
        from gptbot.llm.client import session_id

        chain = make_chain(FakeClaude())
        bot_data = {chat_handler.CHAIN_KEY: chain, chat_handler.DB_KEY: database}

        turn = await chat_handler._prepare(self.message(), bot_data)  # noqa: SLF001

        assert turn is not None and turn.chain is not chain
        assert turn.chain._session == session_id(7)  # noqa: SLF001


class TestHistorySearchOnClaude:
    """search_history is an ordinary tool the bot runs on Claude too (Phase 22)."""

    async def test_offered_as_a_tool_and_its_call_is_run(self) -> None:
        from gptbot.llm.history import HISTORY_TOOL_NAME, HistoryRequest

        asked: list[HistoryRequest] = []

        async def search(request: HistoryRequest) -> str | None:
            asked.append(request)
            return "[12 Oct] Sam: the kites won"

        call = ToolCall(id="toolu_h", name=HISTORY_TOOL_NAME, arguments='{"query": "kite war"}')
        claude = FakeClaude(
            [finished(tool_calls=(call,))],
            [ContentDelta("The kites won."), finished()],
        )
        chain = make_chain(claude).with_history(search, frozenset())

        events = [event async for event in chain.stream(MESSAGES)]

        offered = claude.calls[0]["tools"]
        assert offered is not None
        assert [tool["function"]["name"] for tool in offered] == [HISTORY_TOOL_NAME]
        assert asked == [HistoryRequest("kite war")]
        assert "the kites won" in str(claude.calls[1]["messages"][-1]["content"])
        assert claude.calls[1]["withdraw"]
        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["The kites won."]


class TestClaudesOwnBudget:
    """LLM_CLAUDE_MAX_TOKENS: more room on Claude, LLM_MAX_TOKENS everywhere else."""

    async def test_unset_claude_gets_the_shared_budget(self) -> None:
        claude = FakeClaude(answer())

        await make_chain(claude).complete(MESSAGES)

        assert claude.calls[0]["max_tokens"] == 2000

    async def test_set_claude_gets_its_own_buffered_and_streamed(self) -> None:
        claude = FakeClaude(answer(), [ContentDelta("hi"), finished()])
        chain = make_chain(claude, claude_max_tokens=6000)

        await chain.complete(MESSAGES)
        _ = [event async for event in chain.stream(MESSAGES)]

        assert [call["max_tokens"] for call in claude.calls] == [6000, 6000]

    @respx.mock
    async def test_openrouter_keeps_the_shared_budget(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=ok())
        claude = FakeClaude(spent())

        await make_chain(claude, claude_max_tokens=6000).complete(MESSAGES)

        assert json.loads(route.calls.last.request.content)["max_tokens"] == 2000

    async def test_a_view_with_a_size_of_its_own_keeps_it_on_claude(self) -> None:
        """A /catchup summary or a daily note is sized for the job, not a reply."""
        claude = FakeClaude(answer())

        await make_chain(claude, claude_max_tokens=6000).with_max_tokens(1500).complete(MESSAGES)

        assert claude.calls[0]["max_tokens"] == 1500

    async def test_a_starved_claude_attempt_widens_from_its_own_budget(self) -> None:
        claude = FakeClaude(
            EmptyCompletion("thought it all", finish_reason="length", reasoning_tokens=6000),
            answer(),
        )

        await make_chain(claude, claude_max_tokens=6000).complete(MESSAGES)

        assert [call["max_tokens"] for call in claude.calls] == [6000, 12000]

    @respx.mock
    @pytest.mark.parametrize("streamed", [True, False])
    async def test_starved_twice_the_turn_is_handed_on(self, streamed: bool) -> None:
        """Until 2026-12-17 a third try was sent 8,192 after 8,000, and billed."""
        route = respx.post(ENDPOINT).mock(
            return_value=sse(content("ok"), finish(), "data: [DONE]") if streamed else ok()
        )
        starved = [EmptyCompletion("thought it all", finish_reason="length") for _ in range(3)]
        claude = FakeClaude(*starved)
        chain = make_chain(claude, claude_max_tokens=6000)

        if streamed:
            _ = [event async for event in chain.stream(MESSAGES)]
        else:
            await chain.complete(MESSAGES)

        assert [call["max_tokens"] for call in claude.calls] == [6000, 12000]
        assert route.call_count == 1

    async def test_a_budget_over_the_shared_ceiling_is_kept_and_doubled_to_claudes(self) -> None:
        claude = FakeClaude(EmptyCompletion("thought", finish_reason="length"), answer())

        await make_chain(claude, claude_max_tokens=10_000).complete(MESSAGES)

        sent = [call["max_tokens"] for call in claude.calls]
        assert sent == [10_000, CLAUDE_MAX_TOKENS_CEILING]
