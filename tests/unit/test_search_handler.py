"""Search through the handler: sources shown, never stored, withheld past the budget."""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from telegram import Chat, Message, Update, User

from gptbot.db import history, preferences
from gptbot.db.models import UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.client import BASE_URL
from gptbot.llm.search import Citation, WebSearch
from gptbot.llm.stream import ContentDelta, StreamFinished, TokenUsage

MODELS_URL = f"{BASE_URL}/models"
PAGE_URL = "https://apnews.com/article/headline-x"


class SearchingChain:
    """Answers with a source, and records every set of models search was offered to.

    Views share the record with the object that made them, as the real
    ModelChain's views share its client, so a test can read what happened on
    whichever copy actually served the turn.
    """

    def __init__(self, offered: list[frozenset[str]] | None = None) -> None:
        self.offered: list[frozenset[str]] = offered if offered is not None else []
        self.payloads: list[Any] = []
        self._chain = ["tools/primary", "free/one"]

    @property
    def chain(self) -> list[str]:
        return list(self._chain)

    def restricted_to(self, models: list[str]) -> SearchingChain:
        narrowed = SearchingChain(self.offered)
        narrowed.payloads = self.payloads
        narrowed._chain = [m for m in self._chain if m in set(models)]
        if not narrowed._chain:
            raise ValueError("no model in the chain has the required capability")
        return narrowed

    def with_search(self, search: WebSearch, tool_capable: frozenset[str]) -> SearchingChain:
        self.offered.append(tool_capable)
        return self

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

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        self.payloads.append(messages)
        yield ContentDelta("The headline is X.")
        yield StreamFinished(
            model=self._chain[0],
            provider="Google",
            finish_reason="stop",
            usage={"prompt_tokens": 17500, "completion_tokens": 60, "cost": 0.004},
            citations=(Citation(url=PAGE_URL, title="Headline X, explained", content="Body"),),
            prior=TokenUsage(
                prompt=16991, completion=495, reasoning=0, cached=0, cost=0.0214, web_searches=1
            ),
        )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Capture reply_text, returning a Message so the renderer can edit it."""
    captured: list[str] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        captured.append(text)
        return Message(
            message_id=1000 + len(captured),
            date=dt.datetime.now(tz=dt.UTC),
            chat=self.chat,
            text=text,
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return captured


def tool_catalogue() -> Catalogue:
    """A catalogue whose background refresh has already landed."""
    catalogue = Catalogue("k", max_input_price=4.0, max_output_price=10.0)
    catalogue._tool_ids = frozenset({"tools/primary"})  # noqa: SLF001
    return catalogue


def make_context(
    chain: Any,
    database: Database,
    *,
    search: WebSearch | None = WebSearch(),  # noqa: B008 (frozen, so shared safely)
    budget_usd: float = 60.0,
) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.bot.edit_message_text = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: True,
        chat_handler.CATALOGUE_KEY: tool_catalogue(),
        chat_handler.BUDGET_USD_KEY: budget_usd,
        chat_handler.SEARCH_KEY: search,
    }
    return context


def make_update(bot: Any, text: str = "what happened today?") -> Update:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=text,
    )
    message.set_bot(bot)
    return Update(update_id=1, message=message)


def everything_shown(sent: list[str], context: MagicMock) -> list[str]:
    return sent + [call.args[0] for call in context.bot.edit_message_text.await_args_list]


async def spend(database: Database, amount: float) -> None:
    async with database.session() as db:
        db.add(
            UsageRecord(
                chat_id=1,
                model="tools/primary",
                prompt_tokens=1,
                completion_tokens=1,
                cost=amount,
                streamed=False,
                created_at=dt.datetime.now(tz=dt.UTC),
            )
        )


class TestTheSources:
    async def test_they_are_shown_under_the_answer_before_the_tag(
        self, database: Database, sent: list[str]
    ) -> None:
        context = make_context(SearchingChain(), database)

        await chat_handler.respond(make_update(context.bot), context)

        final = everything_shown(sent, context)[-1]
        assert f'<a href="{PAGE_URL}">apnews.com</a>' in final
        assert final.index("Sources:") < final.index("via <code>")
        assert final.endswith("via <code>tools/primary</code>")

    async def test_neither_they_nor_the_page_text_are_stored(
        self, database: Database, sent: list[str]
    ) -> None:
        """The footer is the bot's annotation. Stored, it would be fed back as the model's."""
        context = make_context(SearchingChain(), database)

        await chat_handler.respond(make_update(context.bot), context)

        async with database.session() as db:
            rows = await history.recent(db, 7)
        assert rows[1].content == "The headline is X."

    async def test_the_whole_turns_cost_is_recorded(
        self, database: Database, sent: list[str]
    ) -> None:
        """The ask and the search are spend too, so the budget has to see them."""
        context = make_context(SearchingChain(), database)

        await chat_handler.respond(make_update(context.bot), context)

        from sqlalchemy import select

        async with database.session() as db:
            record = (await db.execute(select(UsageRecord))).scalar_one()
        assert record.cost == pytest.approx(0.0254)
        # What the reply used, for the weekly summary (0028).
        assert (record.web_searches, record.pdf, record.link_read) == (1, False, False)

    async def test_the_current_turn_carries_the_date_and_history_does_not(
        self, database: Database, sent: list[str]
    ) -> None:
        chain = SearchingChain()
        context = make_context(chain, database)

        await chat_handler.respond(make_update(context.bot), context)

        assert str(chain.payloads[-1][-1]["content"]).startswith("[Today is ")
        async with database.session() as db:
            rows = await history.recent(db, 7)
        assert not rows[0].content.startswith("[Today is ")


class TestWhoIsOfferedSearch:
    async def test_under_the_budget_the_tool_capable_set_is_offered(
        self, database: Database, sent: list[str]
    ) -> None:
        chain = SearchingChain()
        context = make_context(chain, database)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.offered == [frozenset({"tools/primary"})]

    @respx.mock
    async def test_past_the_budget_nothing_is_offered(
        self, database: Database, sent: list[str]
    ) -> None:
        """A search is spend like any other, even when a free model asks for it."""
        listing = {"data": [{"id": "free/one", "pricing": {"prompt": "0", "completion": "0"}}]}
        respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json=listing))
        await spend(database, 61.0)
        chain = SearchingChain()
        context = make_context(chain, database)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.offered == []

    async def test_switched_off_nothing_is_offered(
        self, database: Database, sent: list[str]
    ) -> None:
        chain = SearchingChain()
        context = make_context(chain, database, search=None)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.offered == []

    async def test_a_chat_that_turned_it_off_is_offered_nothing_and_still_answered(
        self, database: Database, sent: list[str]
    ) -> None:
        """Stored by /search and read on the turn. A setting no turn reads does nothing."""
        async with database.session() as db:
            await preferences.set_search(db, 7, False)
        chain = SearchingChain()
        context = make_context(chain, database)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.offered == []
        assert "The headline is X." in everything_shown(sent, context)[-1]

    async def test_another_chat_turning_it_off_changes_nothing_here(
        self, database: Database, sent: list[str]
    ) -> None:
        async with database.session() as db:
            await preferences.set_search(db, -100200300, False)
        chain = SearchingChain()
        context = make_context(chain, database)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.offered == [frozenset({"tools/primary"})]
