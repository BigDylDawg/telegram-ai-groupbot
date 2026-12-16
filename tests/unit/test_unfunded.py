"""OpenRouter refusing to pay, HTTP 402 (Phase 42, PROJECT_PLAN.md 5.27).

The account is what is refused, so the tools stay offered, nothing is retried,
and the refused models are skipped for every chat for a while. The refusals go
through the real client over respx, with made-up figures.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from telegram import Chat, Message, Update, User

from gptbot.db import preferences, usage
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands
from gptbot.llm.catalogue import Catalogue, smoke_test
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import BASE_URL, Completion, OpenRouterClient
from gptbot.llm.errors import (
    IN_FLIGHT_BUDGET,
    LLMOutOfFunds,
    LLMPaymentRequired,
    LLMQuotaExhausted,
    LLMRefused,
    LLMUnavailable,
)
from gptbot.llm.image import IMAGE_TOOL_NAME, ImageGeneration
from gptbot.llm.search import ToolCall, WebSearch
from gptbot.llm.spend import FUNDS_RECHECK, FundsWall, next_credit_refresh
from gptbot.llm.stream import ContentDelta
from tests.unit.test_chat_handler import make_context
from tests.unit.test_claude_chain import (
    ENDPOINT,
    HEAD,
    MESSAGES,
    FakeClaude,
    Recorder,
    answer,
    collect,
    finished,
    ok,
    ok_stream,
    sent_models,
    spent,
)
from tests.unit.test_modellist import MODELS_URL, catalogue_entry, listing
from tests.unit.test_traffic import OWNER, stats_command, stats_context

PAID = "p/paid"
FREE = "f/one"
CHAIN = [PAID, HEAD, FREE]
IMAGES = f"{BASE_URL}/images"
REFUSAL = "This request requires more credits, or fewer max_tokens."


def unpaid(
    source: str | None = "openrouter_credits", *, retry_after: str | None = None
) -> httpx.Response:
    error: dict[str, Any] = {"message": REFUSAL, "code": 402}
    if source is not None:
        error["metadata"] = {"limit_source": source}
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    return httpx.Response(402, headers=headers, json={"error": error})


def chain_of(
    claude: FakeClaude, *, chain: list[str] | None = None, sleeper: Recorder | None = None
) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=chain or CHAIN,
        max_tokens=2000,
        sleep=sleeper or Recorder(),
        claude=claude,  # type: ignore[arg-type]
        search=WebSearch(),
        tool_capable=frozenset({PAID, FREE}),
    )


async def ask(chain: ModelChain, *, streamed: bool) -> str:
    if not streamed:
        return (await chain.complete(MESSAGES)).text
    events = await collect(chain.stream(MESSAGES))
    return "".join(event.text for event in events if isinstance(event, ContentDelta))


def from_claude(streamed: bool) -> Any:
    return [ContentDelta("from claude"), finished()] if streamed else answer()


def from_openrouter(streamed: bool, model: str) -> httpx.Response:
    return ok_stream(model=model) if streamed else ok(model=model)


class TestTheError:
    @respx.mock
    async def test_a_refusal_is_its_own_error_and_says_which_limit(self) -> None:
        respx.post(ENDPOINT).mock(return_value=unpaid("openrouter_key_limit"))
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMPaymentRequired) as buffered:
            await client.complete([PAID], MESSAGES, max_tokens=600, reasoning_effort="low")
        with pytest.raises(LLMPaymentRequired) as streamed:
            await collect(client.stream([PAID], MESSAGES, max_tokens=600, reasoning_effort="low"))

        for caught in (buffered, streamed):
            assert caught.value.limit_source == "openrouter_key_limit"
            assert not caught.value.transient

    @respx.mock
    async def test_one_sent_inside_the_stream_reads_the_same(self) -> None:
        frame = {
            "error": {
                "message": REFUSAL,
                "code": 402,
                "metadata": {"limit_source": IN_FLIGHT_BUDGET},
            }
        }
        respx.post(ENDPOINT).mock(
            return_value=httpx.Response(200, text=f"data: {json.dumps(frame)}\n\n")
        )
        client = OpenRouterClient("k", client=httpx.AsyncClient())

        with pytest.raises(LLMPaymentRequired) as caught:
            await collect(client.stream([PAID], MESSAGES, max_tokens=600, reasoning_effort="low"))

        assert caught.value.transient


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
class TestTheChain:
    @respx.mock
    @pytest.mark.parametrize("source", ["openrouter_credits", "openrouter_key_limit", None])
    async def test_claude_answers_with_its_tools_after_one_call(
        self, streamed: bool, source: str | None
    ) -> None:
        """Until 2026-12-15 the tools were dropped, the model asked twice, every turn."""
        route = respx.post(ENDPOINT).mock(return_value=unpaid(source))
        claude = FakeClaude(from_claude(streamed), from_claude(streamed))
        sleeper = Recorder()
        chain = chain_of(claude, sleeper=sleeper)

        assert await ask(chain, streamed=streamed) == "from claude"
        assert route.call_count == 1
        assert sleeper.delays == []
        assert claude.calls[0]["tools"]

        # The next turn, in any chat, does not ask the refused model at all.
        assert await ask(chain.for_chat(9), streamed=streamed) == "from claude"
        assert route.call_count == 1
        assert claude.calls[1]["tools"]

    @respx.mock
    @pytest.mark.parametrize(
        "refusal",
        [unpaid(IN_FLIGHT_BUDGET), unpaid(None, retry_after="4")],
        ids=["in flight", "retry-after"],
    )
    async def test_one_that_clears_by_itself_skips_nothing_afterwards(
        self, streamed: bool, refusal: httpx.Response
    ) -> None:
        route = respx.post(ENDPOINT).mock(side_effect=[refusal, from_openrouter(streamed, PAID)])
        claude = FakeClaude(from_claude(streamed))
        chain = chain_of(claude)

        assert await ask(chain, streamed=streamed) == "from claude"
        assert claude.calls[0]["tools"]
        assert await ask(chain, streamed=streamed) == "from openrouter"
        assert route.call_count == 2

    @respx.mock
    async def test_a_refused_batch_is_asked_one_by_one(self, streamed: bool) -> None:
        """The refusal names no model, and the free entry beside the paid one can answer."""
        respx.post(ENDPOINT).mock(side_effect=[unpaid(), unpaid(), from_openrouter(streamed, FREE)])
        claude = FakeClaude(LLMRefused("declined"))
        chain = chain_of(claude, chain=[HEAD, PAID, FREE])

        assert await ask(chain, streamed=streamed) == "from openrouter"
        assert [sent_models(index) for index in range(3)] == [[PAID, FREE], [PAID], [FREE]]
        assert json.loads(respx.calls[2].request.content)["tools"]
        assert chain.funds.stands(PAID)
        assert not chain.funds.stands(FREE)

    @respx.mock
    async def test_free_models_are_skipped_only_once_refused_themselves(
        self, streamed: bool
    ) -> None:
        """A negative balance refuses them too, and each costs one fast call to learn."""
        route = respx.post(ENDPOINT).mock(return_value=unpaid())
        chain = chain_of(FakeClaude(LLMRefused("declined"), from_claude(streamed)))

        with pytest.raises(LLMUnavailable):
            await ask(chain, streamed=streamed)
        assert route.call_count == 2
        assert chain.funds.stands(FREE)

        assert await ask(chain, streamed=streamed) == "from claude"
        assert route.call_count == 2


class TestTheWall:
    def test_it_comes_down_after_the_recheck(self) -> None:
        now = dt.datetime(2026, 12, 15, tzinfo=dt.UTC)
        wall = FundsWall()
        wall.refuse(PAID, now)

        assert wall.stands(PAID, now + FUNDS_RECHECK - dt.timedelta(seconds=1))
        assert not wall.stands(PAID, now + FUNDS_RECHECK)
        assert not wall.stands(FREE, now)

    def test_every_view_shares_it(self) -> None:
        chain = chain_of(FakeClaude())
        check = chain.checked_by(HEAD, effort="low", max_tokens=600)
        chain.led_by(FREE).funds.refuse(PAID)

        assert chain.funds.stands(PAID)
        assert check.funds.stands(PAID)

    def test_the_view_without_them_is_led_by_what_is_left(self) -> None:
        chain = chain_of(FakeClaude())
        assert chain.without_walled() is chain

        chain.funds.refuse(PAID)
        assert chain.without_walled().chain == [HEAD, FREE]
        # And stays so through a later view, which starts from the same list.
        assert chain.without_walled().led_by(FREE).chain == [FREE, HEAD]

    def test_with_nothing_left_the_chain_is_unchanged(self) -> None:
        chain = chain_of(FakeClaude(), chain=[PAID])
        chain.funds.refuse(PAID)
        assert chain.without_walled().chain == [PAID]


class TestPictures:
    def asks_to_draw(self) -> Completion:
        call = ToolCall(id="1", name=IMAGE_TOOL_NAME, arguments='{"prompt": "a kite"}')
        return Completion(
            text="",
            model=HEAD,
            provider="anthropic",
            prompt_tokens=1,
            completion_tokens=1,
            reasoning_tokens=0,
            cached_tokens=0,
            tool_calls=(call,),
        )

    @respx.mock
    async def test_a_refused_picture_is_explained_and_not_tried_again(self) -> None:
        """Still offered: a model told it cannot draw would deny pictures it made."""
        route = respx.post(IMAGES).mock(return_value=unpaid())
        claude = FakeClaude(self.asks_to_draw(), answer(), self.asks_to_draw(), answer())
        chain = chain_of(claude, chain=[HEAD]).with_images(
            ImageGeneration(model="i/draw"), frozenset()
        )

        for _ in range(2):
            assert (await chain.complete(MESSAGES)).image is None

        assert route.call_count == 1
        for asked, told in ((0, 1), (2, 3)):
            offered = [tool["function"]["name"] for tool in claude.calls[asked]["tools"]]
            assert IMAGE_TOOL_NAME in offered
            assert "paused for now" in str(claude.calls[told]["messages"])


class TestTheTurn:
    """handlers/chat.py::_prepare: what leads is decided before the turn is composed."""

    def message(self) -> Message:
        return Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=User(id=7, first_name="T", is_bot=False),
            text="hello",
        )

    async def test_claude_really_leads_so_it_can_read_a_link(self, database: Database) -> None:
        chain = chain_of(FakeClaude())
        bot_data = {chat_handler.CHAIN_KEY: chain, chat_handler.DB_KEY: database}

        before = await chat_handler._prepare(self.message(), bot_data)  # noqa: SLF001
        chain.funds.refuse(PAID)
        after = await chat_handler._prepare(self.message(), bot_data)  # noqa: SLF001

        assert before is not None
        assert after is not None
        assert not chat_handler.claude_reads(before.chain)
        assert after.chain.chain == [HEAD, FREE]
        assert chat_handler.claude_reads(after.chain)

    async def test_a_pin_is_left_out_for_the_turn_and_kept(self, database: Database) -> None:
        chain = chain_of(FakeClaude(), chain=[HEAD, PAID, FREE])
        bot_data = {chat_handler.CHAIN_KEY: chain, chat_handler.DB_KEY: database}
        async with database.session() as db:
            await preferences.pin_model(db, 7, PAID)
        chain.funds.refuse(PAID)

        turn = await chat_handler._prepare(self.message(), bot_data)  # noqa: SLF001

        assert turn is not None
        assert turn.chain.chain == [HEAD, FREE]
        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == PAID

    @respx.mock
    async def test_claude_stands_in_for_a_catalogue_pin(self, database: Database) -> None:
        """Only the free chain sits beneath such a pin, and it would have answered."""
        free = respx.get(MODELS_URL, params__contains={"max_price": "0"})
        free.mock(return_value=listing(catalogue_entry(FREE)))
        respx.get(MODELS_URL).mock(
            return_value=listing(
                catalogue_entry("cat/pick", "0.000001", "0.000002"), catalogue_entry(FREE)
            )
        )
        chain = chain_of(FakeClaude())
        async with database.session() as db:
            await preferences.pin_model(db, 7, "cat/pick")

        async with httpx.AsyncClient() as client:
            bot_data = {
                chat_handler.CHAIN_KEY: chain,
                chat_handler.DB_KEY: database,
                chat_handler.CATALOGUE_KEY: Catalogue(
                    "k", max_input_price=2.0, max_output_price=5.0, client=client
                ),
            }
            before = await chat_handler._prepare(self.message(), bot_data)  # noqa: SLF001
            chain.funds.refuse("cat/pick")
            after = await chat_handler._prepare(self.message(), bot_data)  # noqa: SLF001

        assert before is not None
        assert after is not None
        assert before.chain.chain == ["cat/pick", FREE]
        assert after.chain.chain == [HEAD, FREE]


def daily_cap() -> httpx.Response:
    """The free tier's cap: the same 429 as congestion, with a far reset."""
    return httpx.Response(
        429,
        headers={"X-RateLimit-Reset": str(20 * 3600)},
        json={"error": {"message": "Rate limit exceeded", "code": 429}},
    )


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
class TestNothingLeft:
    @respx.mock
    async def test_found_out_mid_turn_or_known_before_it_reads_the_same(
        self, streamed: bool
    ) -> None:
        route = respx.post(ENDPOINT).mock(return_value=unpaid())
        chain = chain_of(FakeClaude(spent()))

        for calls in (2, 2):
            with pytest.raises(LLMOutOfFunds) as caught:
                await ask(chain, streamed=streamed)
            assert caught.value.credit
            assert route.call_count == calls

    @respx.mock
    async def test_without_claude_there_is_no_renewal_to_name(self, streamed: bool) -> None:
        respx.post(ENDPOINT).mock(return_value=unpaid())

        with pytest.raises(LLMOutOfFunds) as caught:
            await ask(chain_of(FakeClaude(), chain=[PAID, FREE]), streamed=streamed)

        assert not caught.value.credit

    @respx.mock
    async def test_the_daily_cap_is_named_when_only_it_is_left_to_wait_for(
        self, streamed: bool
    ) -> None:
        """Nothing clears "in a few seconds" here, which is what it used to say."""
        respx.post(ENDPOINT).mock(side_effect=[unpaid(), daily_cap()])

        with pytest.raises(LLMQuotaExhausted) as caught:
            await ask(chain_of(FakeClaude(spent())), streamed=streamed)

        assert not isinstance(caught.value, LLMOutOfFunds)
        assert caught.value.resets_in is not None
        assert caught.value.resets_in > 19 * 3600

    @respx.mock
    async def test_a_claude_that_merely_failed_still_means_shortly(self, streamed: bool) -> None:
        respx.post(ENDPOINT).mock(side_effect=[unpaid(), daily_cap()])

        with pytest.raises(LLMUnavailable):
            await ask(chain_of(FakeClaude(LLMRefused("declined"))), streamed=streamed)


class TestWhatTheChatIsTold:
    async def told(
        self, database: Database, monkeypatch: pytest.MonkeyPatch, chain: ModelChain
    ) -> str:
        sent = AsyncMock()
        monkeypatch.setattr(Message, "reply_text", sent)
        message = Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=User(id=7, first_name="T", is_bot=False),
            text="hello",
        )
        context = make_context(chain, database)
        context.application.bot_data[chat_handler.CREDIT_RESET_DAY_KEY] = 26
        await chat_handler.respond(Update(update_id=1, message=message), context)
        sent.assert_awaited_once()
        return str(sent.await_args.args[0])

    @respx.mock
    async def test_when_the_credit_renews_and_nothing_else(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        respx.post(ENDPOINT).mock(return_value=unpaid())

        told = await self.told(database, monkeypatch, chain_of(FakeClaude(spent())))

        renews = next_credit_refresh(26)
        assert f"renews on {renews.day} {renews:%B}." in told
        assert "shortly" not in told
        for leaked in ("http", "openrouter", "claude", PAID, FREE, "402"):
            assert leaked not in told.lower()

    @respx.mock
    async def test_without_a_renewal_that_it_needs_topping_up(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        respx.post(ENDPOINT).mock(return_value=unpaid())

        told = await self.told(database, monkeypatch, chain_of(FakeClaude(), chain=[PAID]))

        assert "topped up" in told
        assert "renews" not in told

    @respx.mock
    async def test_a_model_being_pinned_is_refused_for_the_right_reason(self) -> None:
        respx.post(ENDPOINT).mock(return_value=unpaid())

        smoke = await smoke_test(OpenRouterClient("k", client=httpx.AsyncClient()), PAID)

        assert smoke.failure == "there is not enough credit to call it right now"


class TestStats:
    def lines(self, chain: ModelChain) -> list[str]:
        return commands.render_unfunded({chat_handler.CHAIN_KEY: chain})

    def test_the_owner_sees_what_was_refused_and_until_when(self) -> None:
        chain = chain_of(FakeClaude())
        assert self.lines(chain) == []

        chain.funds.refuse(PAID)
        [line] = self.lines(chain)
        assert PAID in line
        assert "Tried again after" in line
        assert "$" not in line

    @pytest.mark.parametrize(
        ("chat_id", "user_id", "shown"),
        [(OWNER, OWNER, True), (-100, OWNER, False), (222, 222, False)],
        ids=["owner, direct", "owner, group", "someone else"],
    )
    async def test_only_the_owner_in_a_direct_chat_sees_it(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
        chat_id: int,
        user_id: int,
        shown: bool,
    ) -> None:
        sent = AsyncMock()
        monkeypatch.setattr(Message, "reply_text", sent)
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=chat_id,
                model=HEAD,
                prompt_tokens=1,
                completion_tokens=1,
                streamed=False,
            )
        chain = chain_of(FakeClaude())
        chain.funds.refuse(PAID)
        context = stats_context(database)
        context.application.bot_data[chat_handler.CHAIN_KEY] = chain

        await commands.stats(
            stats_command(
                chat_id=chat_id,
                chat_type=Chat.PRIVATE if chat_id > 0 else Chat.SUPERGROUP,
                user_id=user_id,
            ),
            context,
        )

        assert ("lack of funds" in sent.await_args.args[0]) is shown
