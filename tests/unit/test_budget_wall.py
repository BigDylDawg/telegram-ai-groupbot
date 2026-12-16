"""The monthly spend wall, end to end through the handler.

§5.2 calls this path load bearing rather than a backstop: the ceilings admit a
model that on all traffic would cost $37 to $74 a month against a $60 budget,
so it will run in an ordinary month. It gets a test that puts a chat over the
budget and asserts a free model answers, not only a unit test of the
comparison.
"""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from telegram import Chat, Message, Update, User

from gptbot.db import usage
from gptbot.db.models import UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.client import BASE_URL, Completion
from gptbot.llm.spend import Wall, free_entries

MODELS_URL = f"{BASE_URL}/models"
CHAIN = ["paid/primary", "free/one", "free/two"]


class RecordingChain:
    """Records which models actually got the turn.

    restricted_to returns a new object, as the real ModelChain does, so the
    record is shared between the original and every narrowed view of it.
    Otherwise a test asserting on the object it built would read None while
    the copy did the work, which is a property of the double and not of the
    handler.
    """

    def __init__(self, record: list[list[str]] | None = None) -> None:
        self._chain = list(CHAIN)
        self.record: list[list[str]] = record if record is not None else []

    @property
    def served_from(self) -> list[str] | None:
        return self.record[-1] if self.record else None

    @property
    def chain(self) -> list[str]:
        return list(self._chain)

    def led_by(self, model: str) -> RecordingChain:
        raise AssertionError("a pin must not survive the wall")

    def restricted_to(self, models: list[str]) -> RecordingChain:
        narrowed = RecordingChain(self.record)
        narrowed._chain = [m for m in self._chain if m in set(models)]
        if not narrowed._chain:
            raise ValueError("no model in the chain has the required capability")
        return narrowed

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    def with_reminders(self, setter: Any, tool_capable: frozenset[str]) -> Any:
        return self

    def with_changelog(self, reader: Any, tool_capable: frozenset[str]) -> Any:
        return self

    async def complete(self, messages: Any) -> Completion:
        self.record.append(list(self._chain))
        return Completion(
            text="an answer",
            model=self._chain[0],
            provider="Test",
            prompt_tokens=1,
            completion_tokens=1,
            reasoning_tokens=0,
            cached_tokens=0,
            cost=0.0,
        )


def free_catalogue(client: httpx.AsyncClient) -> Catalogue:
    return Catalogue("k", max_input_price=2.0, max_output_price=5.0, client=client)


def free_listing() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "data": [
                {"id": "free/one", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "free/two", "pricing": {"prompt": "0", "completion": "0"}},
            ]
        },
    )


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


def context_for(chain: Any, database: Database, catalogue: Any, budget: float) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: False,
        chat_handler.CATALOGUE_KEY: catalogue,
        chat_handler.BUDGET_USD_KEY: budget,
    }
    return context


def turn(chat_id: int = 7) -> Update:
    msg = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text="hello",
    )
    return Update(update_id=1, message=msg)


async def spend(database: Database, amount: float) -> None:
    async with database.session() as db:
        db.add(
            UsageRecord(
                chat_id=1,
                model="paid/primary",
                prompt_tokens=1,
                completion_tokens=1,
                cost=amount,
                streamed=False,
                created_at=dt.datetime.now(tz=dt.UTC),
            )
        )


class TestTheWallItself:
    def test_under_the_budget_is_not_reached(self) -> None:
        assert not Wall(spent=10.0, limit=60.0).reached

    def test_exactly_at_the_budget_is_reached(self) -> None:
        assert Wall(spent=60.0, limit=60.0).reached

    def test_a_zero_limit_disables_the_wall(self) -> None:
        """Not "block everything": zero means the operator did not set a cap."""
        assert not Wall(spent=1000.0, limit=0.0).reached
        assert not Wall(spent=1000.0, limit=0.0).enabled

    def test_remaining_never_goes_negative(self) -> None:
        assert Wall(spent=100.0, limit=60.0).remaining == 0.0

    def test_it_resets_on_the_first_of_next_month(self) -> None:
        wall = Wall(spent=60.0, limit=60.0)
        assert wall.resets_at(dt.datetime(2026, 9, 15, tzinfo=dt.UTC)) == dt.datetime(
            2026, 10, 1, tzinfo=dt.UTC
        )

    def test_it_resets_correctly_across_a_year_boundary(self) -> None:
        wall = Wall(spent=60.0, limit=60.0)
        assert wall.resets_at(dt.datetime(2026, 12, 20, tzinfo=dt.UTC)) == dt.datetime(
            2027, 1, 1, tzinfo=dt.UTC
        )

    def test_the_reset_is_described_in_days(self) -> None:
        wall = Wall(spent=60.0, limit=60.0)
        assert "16 days" in wall.describe_reset(dt.datetime(2026, 9, 15, tzinfo=dt.UTC))


class TestWhichModelsAreFree:
    @respx.mock
    async def test_the_catalogue_decides(self) -> None:
        """Not a ":free" suffix: openrouter/free carries none and is free."""
        respx.get(MODELS_URL).mock(return_value=free_listing())

        async with httpx.AsyncClient() as client:
            models, how = await free_entries(CHAIN, free_catalogue(client))

        assert models == ["free/one", "free/two"]
        assert how == "catalogue"

    @respx.mock
    async def test_an_unreachable_catalogue_falls_back_to_dropping_the_head(self) -> None:
        """The shape .env has always had, and the reason is recorded as an assumption."""
        respx.get(MODELS_URL).mock(return_value=httpx.Response(503))

        async with httpx.AsyncClient() as client:
            models, how = await free_entries(CHAIN, free_catalogue(client))

        assert models == ["free/one", "free/two"]
        assert how == "assumed"


class TestOverBudgetTurns:
    @respx.mock
    async def test_a_free_model_answers(self, database: Database, reply: AsyncMock) -> None:
        respx.get(MODELS_URL).mock(return_value=free_listing())
        await spend(database, 61.0)
        chain = RecordingChain()

        async with httpx.AsyncClient() as client:
            await chat_handler.respond(
                turn(), context_for(chain, database, free_catalogue(client), 60.0)
            )

        assert any("an answer" in str(call.args[0]) for call in reply.await_args_list)

    @respx.mock
    async def test_the_paid_primary_is_not_offered_the_turn(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """The point of the wall. A free reply beats a refusal, and beats a bill."""
        respx.get(MODELS_URL).mock(return_value=free_listing())
        await spend(database, 61.0)
        chain = RecordingChain()

        async with httpx.AsyncClient() as client:
            await chat_handler.respond(
                turn(), context_for(chain, database, free_catalogue(client), 60.0)
            )

        assert chain.served_from is not None
        assert "paid/primary" not in chain.served_from

    @respx.mock
    async def test_the_user_is_told_once_and_not_again(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(return_value=free_listing())
        await spend(database, 61.0)

        async with httpx.AsyncClient() as client:
            context = context_for(RecordingChain(), database, free_catalogue(client), 60.0)
            await chat_handler.respond(turn(), context)
            first = sum(
                "free models until it resets" in str(c.args[0]) for c in reply.await_args_list
            )
            await chat_handler.respond(turn(), context)
            total = sum(
                "free models until it resets" in str(c.args[0]) for c in reply.await_args_list
            )

        assert first == 1
        assert total == 1, "the notice repeated on a later turn"

    @respx.mock
    async def test_each_chat_is_told_separately(self, database: Database, reply: AsyncMock) -> None:
        respx.get(MODELS_URL).mock(return_value=free_listing())
        await spend(database, 61.0)

        async with httpx.AsyncClient() as client:
            context = context_for(RecordingChain(), database, free_catalogue(client), 60.0)
            await chat_handler.respond(turn(chat_id=7), context)
            await chat_handler.respond(turn(chat_id=-100), context)

        told = sum("free models until it resets" in str(c.args[0]) for c in reply.await_args_list)
        assert told == 2

    @respx.mock
    async def test_no_free_model_means_an_honest_refusal(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """The one case where the budget costs someone a reply."""
        respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json={"data": []}))
        await spend(database, 61.0)
        chain = RecordingChain()

        async with httpx.AsyncClient() as client:
            await chat_handler.respond(
                turn(), context_for(chain, database, free_catalogue(client), 60.0)
            )

        assert chain.served_from is None, "a model was called past the budget"
        assert any("no free model available" in str(call.args[0]) for call in reply.await_args_list)


class TestUnderBudgetTurns:
    async def test_the_catalogue_is_not_read_at_all(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """The ordinary path must not pay a listing request per turn."""
        await spend(database, 1.0)
        catalogue = MagicMock()
        catalogue.free_model_ids = AsyncMock(side_effect=AssertionError("read under budget"))

        await chat_handler.respond(turn(), context_for(RecordingChain(), database, catalogue, 60.0))

        catalogue.free_model_ids.assert_not_awaited()

    async def test_the_full_chain_serves(self, database: Database, reply: AsyncMock) -> None:
        await spend(database, 1.0)
        chain = RecordingChain()

        await chat_handler.respond(turn(), context_for(chain, database, MagicMock(), 60.0))

        assert chain.served_from == CHAIN

    async def test_an_unmeasured_month_does_not_trip_the_wall(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Rows from before 0004 have a null cost, not a huge one."""
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=1,
                model="m",
                prompt_tokens=1,
                completion_tokens=1,
                streamed=False,
            )
        chain = RecordingChain()

        await chat_handler.respond(turn(), context_for(chain, database, MagicMock(), 60.0))

        assert chain.served_from == CHAIN
