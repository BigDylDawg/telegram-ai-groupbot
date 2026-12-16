"""Requests that were billed and gave no answer are counted (llm/billed.py)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import httpx
import pytest
import respx
from sqlalchemy import select

from gptbot.chat import weekly
from gptbot.db import usage
from gptbot.db.failed_spend import NO_CHAT, FailedSpend
from gptbot.db.models import FAILED, UsageRecord
from gptbot.db.session import Database
from gptbot.llm.billed import Billed
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import claude_cost
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.errors import EmptyCompletion, LLMError, LLMRefused, LLMUnavailable
from gptbot.llm.image import IMAGE_TOOL_NAME, ImageGeneration
from gptbot.llm.search import ToolCall
from gptbot.llm.stream import StreamFinished, TokenUsage
from tests.unit.test_claude_chain import HEAD, MESSAGES, FakeClaude, Recorder, answer, finished
from tests.unit.test_claude_client import MESSAGES as TURNS
from tests.unit.test_claude_client import (
    TAKEOVER,
    Server,
    client_for,
    collect,
    message,
    text,
)

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
SPENT = TokenUsage(prompt=900, completion=2000, reasoning=2000, cached=0, cost=0.05)


def failing(exc: LLMError, tokens: TokenUsage = SPENT) -> LLMError:
    exc.billed = Billed(HEAD, tokens, "anthropic")
    return exc


def chain_with(claude: FakeClaude, told: list[tuple[int | None, Billed]]) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=[HEAD, "f/one"],
        max_tokens=2000,
        sleep=Recorder(),
        claude=claude,  # type: ignore[arg-type]
        spend=lambda chat_id, billed: told.append((chat_id, billed)),
    )


async def ask(client: Any, *, streamed: bool) -> Any:
    options: dict[str, Any] = {"max_tokens": 2000, "effort": "low"}
    if streamed:
        return (await collect(client.stream(HEAD, TURNS, **options)))[-1]
    return await client.complete(HEAD, TURNS, **options)


def cost_of(result: Any) -> float:
    cost = result.tokens.cost if isinstance(result, StreamFinished) else result.cost
    assert isinstance(cost, float)
    return cost


@pytest.mark.parametrize("streamed", [True, False])
class TestWhatClaudeBills:
    async def test_a_budget_spent_on_thinking_says_what_it_cost(self, streamed: bool) -> None:
        server = Server(message([], stop_reason="max_tokens", output_tokens=2000))

        with pytest.raises(EmptyCompletion) as caught:
            await ask(client_for(server), streamed=streamed)

        billed = caught.value.billed
        assert billed is not None and billed.model == HEAD
        assert billed.tokens.completion == 2000
        assert billed.tokens.cost is not None and billed.tokens.cost > 0.04

    @pytest.mark.parametrize(
        ("category", "written", "charged"),
        [("cyber", 0, False), (None, 0, False), ("bio", 0, True), ("cyber", 40, True)],
    )
    async def test_a_refusal_is_charged_by_category_until_it_has_written(
        self, category: str | None, written: int, charged: bool, streamed: bool
    ) -> None:
        refused = message(
            [],
            stop_reason="refusal",
            stop_details={"type": "refusal", "category": category, "explanation": None},
            output_tokens=written,
        )

        with pytest.raises(LLMRefused) as caught:
            await ask(client_for(Server(refused)), streamed=streamed)

        billed = caught.value.billed
        assert billed is not None and billed.tokens.cost is not None
        assert (billed.tokens.cost > 0) is charged

    @pytest.mark.parametrize(
        ("written", "category", "charged"),
        [(0, "cyber", False), (0, "reasoning_extraction", True), (30, "cyber", True)],
    )
    async def test_a_model_that_declined_first_is_added_to_the_reply(
        self, written: int, category: str, charged: bool, streamed: bool
    ) -> None:
        """The shape in Anthropic's docs: the reply's own usage is the second model's alone."""
        zero = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        declined = {
            "type": "message",
            "model": "claude-opus-5-5",
            "input_tokens": 535,
            "output_tokens": written,
            **zero,
        }
        served = {
            "type": "fallback_message",
            "model": "claude-opus-4-8",
            "input_tokens": 412,
            "output_tokens": 264,
            **zero,
        }
        # The second model's own steps around a server tool are its own.
        step = {**served, "type": "message", "output_tokens": 7}
        takeover = {
            **TAKEOVER,
            "from": {"model": "claude-opus-5-5"},
            "trigger": {"type": "refusal", "category": category},
        }
        server = Server(
            message(
                [takeover, text("Hi!")],
                model="claude-opus-4-8",
                input_tokens=412,
                output_tokens=264,
                iterations=[declined, step, served],
                **zero,
            )
        )

        result = await ask(client_for(server), streamed=streamed)

        own = (412 * 5 + 264 * 25) / 1_000_000
        extra = (535 * 4 + written * 20) / 1_000_000 if charged else 0.0
        assert cost_of(result) == pytest.approx(own + extra)


@pytest.mark.parametrize("streamed", [True, False])
class TestTheChainReportsIt:
    async def run(self, chain: ModelChain, *, streamed: bool) -> None:
        if streamed:
            await collect(chain.stream(MESSAGES))
        else:
            await chain.complete(MESSAGES)

    async def test_an_empty_attempt_is_reported_and_the_next_one_answers(
        self, streamed: bool
    ) -> None:
        told: list[tuple[int | None, Billed]] = []
        claude = FakeClaude(
            failing(EmptyCompletion("nothing", finish_reason="length")),
            [finished()] if streamed else answer(),
        )

        await self.run(chain_with(claude, told).for_chat(7), streamed=streamed)

        assert [(chat, billed.tokens.cost) for chat, billed in told] == [(7, 0.05)]

    @respx.mock
    async def test_a_request_whose_answer_failed_is_reported(self, streamed: bool) -> None:
        """It asked for a picture, was billed, and nothing after it answered."""
        respx.post(ENDPOINT).mock(return_value=httpx.Response(502, json={"error": {}}))
        call = ToolCall(id="toolu_1", name=IMAGE_TOOL_NAME, arguments='{"prompt": "a cat"}')
        asks = (
            [finished(tool_calls=(call,))]
            if streamed
            else answer("").__class__(**{**vars(answer("")), "tool_calls": (call,)})
        )
        told: list[tuple[int | None, Billed]] = []
        claude = FakeClaude(asks, *(LLMError("down") for _ in range(4)))
        chain = chain_with(claude, told).with_images(
            ImageGeneration(model="img/model"), frozenset(), withheld="limit"
        )

        with pytest.raises(LLMUnavailable):
            await self.run(chain, streamed=streamed)

        (reported,) = told
        assert reported[0] is None and reported[1].tokens.prompt == 10

    async def test_one_that_cost_nothing_is_not(self, streamed: bool) -> None:
        told: list[tuple[int | None, Billed]] = []
        free = TokenUsage(prompt=900, completion=0, reasoning=0, cached=0, cost=0.0)
        claude = FakeClaude(
            failing(EmptyCompletion("nothing", finish_reason="length"), free),
            [finished()] if streamed else answer(),
        )

        await self.run(chain_with(claude, told), streamed=streamed)

        assert told == []


@respx.mock
async def test_openrouter_says_what_an_empty_one_cost() -> None:
    body = {
        "model": "p/paid",
        "provider": "Somewhere",
        "choices": [{"message": {"content": None}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 900, "cost": 0.009},
    }
    respx.post(ENDPOINT).mock(return_value=httpx.Response(200, json=body))
    client = OpenRouterClient("k", client=httpx.AsyncClient())

    with pytest.raises(EmptyCompletion) as caught:
        await client.complete(["p/paid"], MESSAGES, max_tokens=900)

    billed = caught.value.billed
    assert billed is not None
    assert (billed.model, billed.provider, billed.tokens.cost) == ("p/paid", "Somewhere", 0.009)


async def test_a_row_counts_as_spend_and_not_as_a_reply(database: Database) -> None:
    sink = FailedSpend(database)
    sink(7, Billed(HEAD, SPENT, "anthropic"))
    sink(None, Billed("p/paid", SPENT))
    await sink.drain()

    since = dt.datetime.now(tz=dt.UTC) - dt.timedelta(hours=1)
    async with database.session() as db:
        rows = list((await db.execute(select(UsageRecord))).scalars())
        assert {(row.chat_id, row.kind) for row in rows} == {(7, FAILED), (NO_CHAT, FAILED)}
        assert await usage.credit_spent_since(db, since) == pytest.approx(0.05)
        assert await usage.cash_spent_since(db, since) == pytest.approx(0.05)
        assert (await usage.summarise(db, 7)).replies == 0
        assert await usage.last_model(db, 7) is None


def test_the_owner_summary_names_it() -> None:
    assert FAILED in dict(weekly.OTHER_KINDS)


def test_the_prices_used_above_are_the_table() -> None:
    class Priced:
        input_tokens = 1_000_000
        output_tokens = 0
        cache_creation_input_tokens = cache_read_input_tokens = 0
        cache_creation = server_tool_use = None

    assert claude_cost("claude-opus-5-5", Priced()) == 4  # type: ignore[arg-type]
    assert claude_cost("claude-opus-4-8", Priced()) == 5  # type: ignore[arg-type]
