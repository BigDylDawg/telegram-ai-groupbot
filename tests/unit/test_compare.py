"""/compare: the chat's model and a picked one, side by side, through the real chain.

respx for OpenRouter. The handler is driven as a command and then a tap, with
the bot's sending stubbed, so what is under test is which models are asked,
what each is sent, and what reaches the chat and the database.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from sqlalchemy import select
from telegram import CallbackQuery, Chat, Message, Update, User
from telegram.error import RetryAfter, TelegramError

from gptbot.core import reply as reply_module
from gptbot.db.models import COMPARE, StoredMessage, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import compare
from gptbot.llm.catalogue import Catalogue, CatalogueModel
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import BASE_URL, OpenRouterClient

ENDPOINT = f"{BASE_URL}/chat/completions"
CHAIN = ["paid/primary", "free/one:free", "free/two:free"]


def answered(model: str, text: str, cost: float = 0.01) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 20, "cost": cost},
        },
    )


def by_model(request: httpx.Request) -> httpx.Response:
    model = json.loads(request.content)["models"][0]
    if model == "broken/model":
        return httpx.Response(500, json={"error": {"message": "down", "code": 500}})
    return answered(model, f"{model} says pineapple")


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    shown: list[str] = []

    async def fake_reply(message: Any, text: str, **kwargs: Any) -> Any:
        shown.append(text)
        return MagicMock()

    async def fake_reply_html(
        message: Any, rendered: str, source: str, *, link_preview_options: Any
    ) -> Any:
        # Telegram opens a previewed link itself, and a model wrote this text.
        assert link_preview_options.is_disabled
        shown.append(source)
        return MagicMock()

    monkeypatch.setattr(compare, "reply", fake_reply)
    monkeypatch.setattr(compare, "reply_html", fake_reply_html)
    monkeypatch.setattr(chat_handler, "reply", fake_reply)
    return shown


def context_for(database: Database, client: httpx.AsyncClient, *, budget: float = 0.0) -> Any:
    catalogue = Catalogue("k", max_input_price=4, max_output_price=10, client=client)
    catalogue._cached = [  # noqa: SLF001
        CatalogueModel("big/leader", "Leader", 1.0, 2.0, 100_000, False),
        CatalogueModel("small/free", "Free", 0.0, 0.0, 100_000, False),
    ]
    # Fresh, as /modellist would leave it: the command reads it, never the network.
    catalogue._expires_at = float("inf")  # noqa: SLF001
    context = MagicMock()
    context.bot.id = 42
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: ModelChain(
            OpenRouterClient("k", client=client), chain=CHAIN, max_tokens=2048
        ),
        chat_handler.DB_KEY: database,
        chat_handler.CATALOGUE_KEY: catalogue,
        chat_handler.BUDGET_KEY: 16000,
        chat_handler.BUDGET_USD_KEY: budget,
    }
    return context


def command(text: str, user_id: int = 7) -> Message:
    msg = Message(
        message_id=10,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=user_id, first_name="Sam", is_bot=False),
        text=text,
    )
    msg.set_bot(MagicMock(send_chat_action=AsyncMock()))
    return msg


def tap(data: str, user_id: int = 7) -> Update:
    query = MagicMock(spec=CallbackQuery)
    query.data = data
    query.from_user = User(id=user_id, first_name="Sam", is_bot=False)
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    query.message = MagicMock()
    update = MagicMock(spec=Update)
    update.callback_query = query
    return update


async def ask(context: Any, question: str) -> str:
    """Send /compare and return the token its buttons carry."""
    context.args = question.split()
    message = command(f"/compare {question}")
    await compare.compare(Update(update_id=1, message=message), context)
    (token,) = context.application.bot_data[compare.PENDING_KEY]
    return str(token)


def choices(context: Any, token: str) -> list[str]:
    return list(context.application.bot_data[compare.PENDING_KEY][token].choices)


class TestTheButtons:
    @respx.mock
    async def test_the_chain_then_the_catalogue_never_the_lead(
        self, database: Database, sent: list[str]
    ) -> None:
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            token = await ask(context, "best pizza topping?")

        assert choices(context, token) == [
            "free/one:free",
            "free/two:free",
            "big/leader",
            "small/free",
        ]
        assert "Comparing primary with which model?" in sent[-1]

    @respx.mock
    async def test_past_the_budget_only_free_models_are_offered(
        self, database: Database, sent: list[str]
    ) -> None:
        async with database.session() as db:
            db.add(
                UsageRecord(
                    chat_id=7,
                    model="paid/primary",
                    prompt_tokens=1,
                    completion_tokens=1,
                    cost=99.0,
                    kind="reply",
                    streamed=False,
                )
            )
        free = {"prompt": "0", "completion": "0"}
        respx.get(f"{BASE_URL}/models").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "free/one:free", "pricing": free},
                        {"id": "small/free", "pricing": free},
                    ]
                },
            )
        )
        async with httpx.AsyncClient() as client:
            context = context_for(database, client, budget=60.0)
            token = await ask(context, "best pizza topping?")

        assert "big/leader" not in choices(context, token)
        assert "small/free" in choices(context, token)

    async def test_no_question_says_how(self, database: Database, sent: list[str]) -> None:
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            context.args = []
            await compare.compare(Update(update_id=1, message=command("/compare")), context)
        assert sent == [compare.USAGE]


class TestATap:
    @respx.mock
    async def test_both_models_answer_tagged_and_nothing_else_is_asked(
        self, database: Database, sent: list[str]
    ) -> None:
        route = respx.post(ENDPOINT).mock(side_effect=by_model)
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            token = await ask(context, "best pizza topping?")
            await compare.on_compare_choice(tap(f"cmp:{token}:2"), context)

        asked = sorted(json.loads(call.request.content)["models"][0] for call in route.calls)
        assert asked == ["big/leader", "paid/primary"]
        answers = sent[-2:]
        assert answers[0].startswith("paid/primary says pineapple")
        assert "`paid/primary`" in answers[0]
        assert answers[1].startswith("big/leader says pineapple")
        # Both asked the same turn, the speaker's name on it, with no tools.
        bodies = [json.loads(call.request.content) for call in route.calls]
        assert all("tools" not in body for body in bodies)
        assert all("best pizza topping?" in str(body["messages"][-1]) for body in bodies)

    @respx.mock
    async def test_the_buttons_stay_greyed_with_the_pick_marked(
        self, database: Database, sent: list[str]
    ) -> None:
        respx.post(ENDPOINT).mock(side_effect=by_model)
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            token = await ask(context, "best pizza topping?")
            update = tap(f"cmp:{token}:2")
            await compare.on_compare_choice(update, context)

        edit = update.callback_query.edit_message_text.await_args
        assert edit.args[0] == "Comparing primary with leader."
        rows = edit.kwargs["reply_markup"].to_dict()["inline_keyboard"]
        buttons = [button for row in rows for button in row]
        assert [b["text"] for b in buttons] == ["one:free", "two:free", "✓ leader", "small/free"]
        for button in buttons:
            assert button["disabled"] == {} and "callback_data" not in button
        assert [len(row) for row in rows] == [2, 2]

    @respx.mock
    async def test_no_function_is_offered_even_to_models_that_take_tools(
        self, database: Database, sent: list[str]
    ) -> None:
        """Search, pictures, history and set_reminder (Phase 33) belong to a turn, not here."""
        route = respx.post(ENDPOINT).mock(side_effect=by_model)
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            catalogue = context.application.bot_data[chat_handler.CATALOGUE_KEY]
            catalogue._tool_ids = frozenset({"paid/primary", "big/leader"})  # noqa: SLF001
            token = await ask(context, "remind me tomorrow at 9 to call the dentist")
            await compare.on_compare_choice(tap(f"cmp:{token}:2"), context)

        bodies = [json.loads(call.request.content) for call in route.calls]
        assert len(bodies) == 2
        assert all("tools" not in body for body in bodies)

    @respx.mock
    async def test_both_are_spend_and_neither_is_conversation(
        self, database: Database, sent: list[str]
    ) -> None:
        respx.post(ENDPOINT).mock(side_effect=by_model)
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            token = await ask(context, "best pizza topping?")
            await compare.on_compare_choice(tap(f"cmp:{token}:2"), context)

        async with database.session() as db:
            rows = (await db.execute(select(UsageRecord))).scalars().all()
            stored = (await db.execute(select(StoredMessage))).scalars().all()
        assert sorted(row.model for row in rows) == ["big/leader", "paid/primary"]
        assert {row.kind for row in rows} == {COMPARE}
        assert stored == []

    @respx.mock
    async def test_a_failed_model_is_said_without_being_named_and_never_replaced(
        self, database: Database, sent: list[str]
    ) -> None:
        route = respx.post(ENDPOINT).mock(side_effect=by_model)
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            token = await ask(context, "q")
            context.application.bot_data[compare.PENDING_KEY][token].choices.append("broken/model")
            await compare.on_compare_choice(tap(f"cmp:{token}:4"), context)

        assert compare.FAILED_SECOND in sent
        assert all("broken" not in text for text in sent if text == compare.FAILED_SECOND)
        # No fallback to another model in its place.
        asked = {json.loads(call.request.content)["models"][0] for call in route.calls}
        assert asked == {"paid/primary", "broken/model"}

    async def test_someone_else_cannot_pick(self, database: Database, sent: list[str]) -> None:
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            token = await ask(context, "q")
            update = tap(f"cmp:{token}:0", user_id=99)
            await compare.on_compare_choice(update, context)

        update.callback_query.answer.assert_awaited_once_with(compare.NOT_YOURS, show_alert=True)
        assert token in context.application.bot_data[compare.PENDING_KEY]

    async def test_an_old_or_unknown_button_says_it_expired(
        self, database: Database, sent: list[str]
    ) -> None:
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            update = tap("cmp:nothing:0")
            await compare.on_compare_choice(update, context)

        update.callback_query.answer.assert_awaited_once_with(compare.EXPIRED, show_alert=True)


class TestAFreshProcess:
    @respx.mock
    async def test_the_catalogue_is_read_when_nothing_is_cached(
        self, database: Database, sent: list[str]
    ) -> None:
        """Only /modellist used to fill the cache, so a fresh bot offered the chain alone."""
        respx.get(f"{BASE_URL}/models").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "fresh/leader",
                            "name": "Fresh",
                            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                            "context_length": 100000,
                            "architecture": {
                                "input_modalities": ["text"],
                                "output_modalities": ["text"],
                            },
                            "supported_parameters": ["reasoning_effort"],
                        }
                    ]
                },
            )
        )
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            catalogue = context.application.bot_data[chat_handler.CATALOGUE_KEY]
            catalogue._cached, catalogue._expires_at = [], 0.0  # noqa: SLF001
            token = await ask(context, "q")

        assert "fresh/leader" in choices(context, token)

    @respx.mock
    async def test_a_listing_that_fails_leaves_the_chain(
        self, database: Database, sent: list[str]
    ) -> None:
        respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(503))
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            catalogue = context.application.bot_data[chat_handler.CATALOGUE_KEY]
            catalogue._cached, catalogue._expires_at = [], 0.0  # noqa: SLF001
            token = await ask(context, "q")

        assert choices(context, token) == ["free/one:free", "free/two:free"]


class TestAtTheTap:
    @respx.mock
    async def test_a_budget_spent_since_the_buttons_stops_a_paid_pick(
        self, database: Database, sent: list[str]
    ) -> None:
        free = {"prompt": "0", "completion": "0"}
        respx.get(f"{BASE_URL}/models").mock(
            return_value=httpx.Response(
                200, json={"data": [{"id": "free/one:free", "pricing": free}]}
            )
        )
        route = respx.post(ENDPOINT).mock(side_effect=by_model)
        async with httpx.AsyncClient() as client:
            context = context_for(database, client, budget=60.0)
            token = await ask(context, "q")
            async with database.session() as db:
                db.add(
                    UsageRecord(
                        chat_id=7,
                        model="paid/primary",
                        prompt_tokens=1,
                        completion_tokens=1,
                        cost=99.0,
                        kind="reply",
                        streamed=False,
                    )
                )
            index = choices(context, token).index("big/leader")
            await compare.on_compare_choice(tap(f"cmp:{token}:{index}"), context)

        assert compare.PAST_BUDGET in sent
        assert not route.calls

    @respx.mock
    async def test_a_search_written_as_text_is_said_not_shown(
        self, database: Database, sent: list[str]
    ) -> None:
        def writes_search(request: httpx.Request) -> httpx.Response:
            model = json.loads(request.content)["models"][0]
            if model == "big/leader":
                return answered(model, "call:web_search{query:pizza news}")
            return by_model(request)

        respx.post(ENDPOINT).mock(side_effect=writes_search)
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            token = await ask(context, "q")
            await compare.on_compare_choice(tap(f"cmp:{token}:2"), context)

        assert compare.SEARCHED in sent
        assert not any("call:web_search" in text for text in sent)

    @respx.mock
    async def test_slow_mode_delays_the_second_answer_never_loses_it(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-admin bot in a slow mode group, through the real reply path.

        Until 2026-11-25 the second answer, sent straight after the first, was
        refused with RetryAfter and lost, and so was the apology after it.
        """
        waits: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            waits.append(seconds)

        monkeypatch.setattr(reply_module, "_sleep", fake_sleep)
        respx.post(ENDPOINT).mock(side_effect=by_model)
        bot = MagicMock(send_chat_action=AsyncMock())
        # The keyboard, the first answer, the second refused once, then sent.
        bot.send_message = AsyncMock(side_effect=[MagicMock(), MagicMock(), RetryAfter(10), None])
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            context.args = ["q"]
            message = command("/compare q")
            message.set_bot(bot)
            await compare.compare(Update(update_id=1, message=message), context)
            (token,) = context.application.bot_data[compare.PENDING_KEY]
            await compare.on_compare_choice(tap(f"cmp:{token}:2"), context)

        assert waits == [11.0]
        texts = [call.kwargs["text"] for call in bot.send_message.await_args_list]
        assert texts[1].startswith("paid/primary says pineapple")
        assert texts[-1].startswith("big/leader says pineapple")

    @respx.mock
    async def test_one_answer_telegram_refuses_does_not_cost_the_other(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def refuses_the_first(message: Any, rendered: str, source: str, **_: Any) -> Any:
            if source.startswith("paid/primary"):
                raise TelegramError("Forbidden: something")
            sent.append(source)
            return MagicMock()

        monkeypatch.setattr(compare, "reply_html", refuses_the_first)
        respx.post(ENDPOINT).mock(side_effect=by_model)
        async with httpx.AsyncClient() as client:
            context = context_for(database, client)
            token = await ask(context, "q")
            await compare.on_compare_choice(tap(f"cmp:{token}:2"), context)

        assert sent[-1].startswith("big/leader says pineapple")


def test_labels_drop_the_vendor_unless_that_makes_a_twin() -> None:
    among = ["a/same", "b/same", "c/unique", "openrouter/free", "anthropic:claude-opus-5-5"]
    assert compare._label("c/unique", among) == "unique"  # noqa: SLF001
    assert compare._label("a/same", among) == "a/same"  # noqa: SLF001
    assert compare._label("openrouter/free", among) == "openrouter/free"  # noqa: SLF001
    assert compare._label("anthropic:claude-opus-5-5", among) == "claude-opus-5-5"  # noqa: SLF001


@respx.mock
async def test_an_answer_its_budget_stopped_says_so(database: Database, sent: list[str]) -> None:
    def cut_leader(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["models"][0]
        if model != "big/leader":
            return answered(model, "whole")
        return httpx.Response(
            200,
            json={
                "model": model,
                "choices": [{"message": {"content": "half an"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 2000},
            },
        )

    respx.post(ENDPOINT).mock(side_effect=cut_leader)
    async with httpx.AsyncClient() as client:
        context = context_for(database, client)
        token = await ask(context, "q")
        await compare.on_compare_choice(tap(f"cmp:{token}:2"), context)

    first, second = sent[-2:]
    assert "ran out of room" not in first
    assert second.startswith("half an\n\n[reply cut short: it ran out of room]")
