"""Phase 22: the model asks to search the chat's older messages, and the bot does.

The request shapes are the ones gemini-4-carbon sent on 2026-11-24
(scripts/probe.py::check_history_tool): a query and, for "last month", a
from_date and to_date.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any, ClassVar

import httpx
import pytest
import respx

from gptbot.chat import recall as recollection
from gptbot.chat.tokens import estimate_tokens
from gptbot.db import history as stored
from gptbot.db import recall as recall_db
from gptbot.db.models import StoredMessage
from gptbot.db.session import Database
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.history import (
    HISTORY_TOOL,
    HISTORY_TOOL_NAME,
    HistoryRequest,
    history_request,
)
from gptbot.llm.search import SEARCH_TOOL, ToolCall, textual_call
from tests.unit.test_search_chain import (
    CHAIN,
    ENDPOINT,
    MESSAGES,
    SEARCH,
    answer,
    body_of,
    data,
    drain,
    last_turn,
    no_sleep,
    sse,
    texts,
)


def asks_history(arguments: dict[str, Any]) -> httpx.Response:
    call = {
        "index": 0,
        "id": "call_h",
        "type": "function",
        "function": {"name": HISTORY_TOOL_NAME, "arguments": json.dumps(arguments)},
    }
    return sse(
        data({"model": "tools/primary", "choices": [{"delta": {"tool_calls": [call]}}]}),
        data(
            {
                "model": "tools/primary",
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 9000, "completion_tokens": 20, "cost": 0.01},
            }
        ),
        "data: [DONE]",
    )


class Recorder:
    def __init__(self, found: str | None) -> None:
        self.found = found
        self.requests: list[HistoryRequest] = []

    async def __call__(self, request: HistoryRequest) -> str | None:
        self.requests.append(request)
        return self.found


def chain_with(searcher: Recorder, *, search: bool = False) -> ModelChain:
    chain = ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=CHAIN,
        max_tokens=2048,
        sleep=no_sleep,
        answer_history_tokens=0,
    )
    if search:
        chain = chain.with_search(SEARCH, frozenset({"tools/primary"}))
    return chain.with_history(searcher, frozenset({"tools/primary"}))


class TestTheRequest:
    def test_the_probed_shape_is_read(self) -> None:
        call = ToolCall(
            id="c",
            name=HISTORY_TOOL_NAME,
            arguments=json.dumps(
                {"query": "kite war", "from_date": "2026-10-01", "to_date": "2026-10-31"}
            ),
        )
        assert history_request([call]) == HistoryRequest(
            "kite war", dt.date(2026, 10, 1), dt.date(2026, 10, 31)
        )

    def test_a_period_alone_is_a_request_and_nothing_at_all_is_not(self) -> None:
        def call(arguments: dict[str, Any]) -> ToolCall:
            return ToolCall(id=None, name=HISTORY_TOOL_NAME, arguments=json.dumps(arguments))

        assert history_request([call({"query": "", "from_date": "2026-11-01"})]) is not None
        assert history_request([call({"query": " ", "from_date": "not a date"})]) is None
        assert history_request([ToolCall(id=None, name=HISTORY_TOOL_NAME, arguments="{")]) is None

    def test_a_reversed_period_is_put_right(self) -> None:
        call = ToolCall(
            id=None,
            name=HISTORY_TOOL_NAME,
            arguments=json.dumps(
                {"query": "x", "from_date": "2026-10-31", "to_date": "2026-10-01"}
            ),
        )
        request = history_request([call])
        assert request is not None and request.since == dt.date(2026, 10, 1)

    def test_written_out_as_text_it_is_still_a_call(self) -> None:
        call = textual_call('call:search_history{query:"kite war"}')
        assert call is not None and call.name == HISTORY_TOOL_NAME


class TestTheRoundTrip:
    @respx.mock
    async def test_offered_last_found_and_answered_with_the_find(self) -> None:
        searcher = Recorder("[Earlier in this chat]\n[12 Oct] Sam: the kites won\n[End]")
        route = respx.post(ENDPOINT)
        route.side_effect = [
            asks_history({"query": "kite war", "from_date": "2026-10-01", "to_date": "2026-10-31"}),
            answer("The kites won, in October."),
        ]

        events = await drain(chain_with(searcher, search=True))

        assert texts(events) == ["The kites won, in October."]
        asked = body_of(route.calls[0])
        assert asked["tools"][0] == SEARCH_TOOL
        assert asked["tools"][-1] == HISTORY_TOOL
        assert searcher.requests == [
            HistoryRequest("kite war", dt.date(2026, 10, 1), dt.date(2026, 10, 31))
        ]
        turn = last_turn(route.calls[1])["content"]
        assert "the kites won" in turn
        assert 'searched earlier messages in this chat for "kite war" from 01 Oct 2026' in turn
        # The others are still offered, and it cannot search again.
        assert body_of(route.calls[1])["tools"] == [SEARCH_TOOL]

    @respx.mock
    async def test_nothing_found_is_said(self) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_history({"query": "llamas"}), answer("I don't have that.")]

        await drain(chain_with(Recorder(None)))

        assert "nothing matched" in last_turn(route.calls[1])["content"]

    @respx.mock
    async def test_the_answer_keeps_the_whole_window(self) -> None:
        """The search covers only what lies before the window, so the window must stay whole."""
        history = [
            {"role": "user", "content": "q " + "x" * 4000},
            {"role": "assistant", "content": "a"},
        ]
        messages = [MESSAGES[0], *history, MESSAGES[-1]]
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_history({"query": "kites"}), answer("ok")]

        chain = chain_with(Recorder("[found]"))
        [event async for event in chain.stream(messages)]

        assert body_of(route.calls[1])["messages"][1:-1] == history

    @respx.mock
    async def test_a_failing_search_is_answered_as_finding_nothing(self) -> None:
        async def broken(request: HistoryRequest) -> str | None:
            raise RuntimeError("database gone")

        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=CHAIN,
            max_tokens=2048,
            sleep=no_sleep,
        ).with_history(broken, frozenset({"tools/primary"}))
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_history({"query": "kites"}), answer("Not sure.")]

        events = await drain(chain)

        assert texts(events) == ["Not sure."]
        assert "nothing matched" in last_turn(route.calls[1])["content"]


async def keep(database: Database, chat_id: int, text: str, at: dt.datetime) -> StoredMessage:
    async with database.session() as db:
        row = await stored.append(
            db, chat_id=chat_id, role="user", content=text, speaker="Sam (id 7)"
        )
        await db.flush()
        row.created_at = at
        reply = await stored.append(db, chat_id=chat_id, role="assistant", content="noted")
        await db.flush()
        reply.created_at = at
    return row


class TestTheSearchByPeriod:
    async def test_words_within_a_period(self, database: Database) -> None:
        await keep(database, 7, "the kite war begins", dt.datetime(2026, 9, 20, tzinfo=dt.UTC))
        await keep(database, 7, "kite war round two", dt.datetime(2026, 10, 12, tzinfo=dt.UTC))
        async with database.session() as db:
            found = await recall_db.search(
                db, 7, ["kite"], since=dt.date(2026, 10, 1), until=dt.date(2026, 10, 31)
            )
        assert [e.rows[0].content for e in found] == ["kite war round two"]

    async def test_a_period_without_words_brings_its_newest(self, database: Database) -> None:
        await keep(database, 7, "pizza night", dt.datetime(2026, 10, 3, tzinfo=dt.UTC))
        await keep(database, 7, "movie night", dt.datetime(2026, 10, 30, tzinfo=dt.UTC))
        await keep(database, 7, "too late", dt.datetime(2026, 11, 2, tzinfo=dt.UTC))
        async with database.session() as db:
            found = await recall_db.search(
                db, 7, [], since=dt.date(2026, 10, 1), until=dt.date(2026, 10, 31)
            )
        assert [e.rows[0].content for e in found] == ["movie night", "pizza night"]


class TestTheHandlerOffersIt:
    """_with_history: on with recall, off past the budget, and bound to the window."""

    def bot_data(self, database: Database, *, recall_tokens: int = 2000) -> dict[str, Any]:
        from gptbot.handlers import chat as chat_handler
        from gptbot.llm.catalogue import Catalogue

        return {
            chat_handler.DB_KEY: database,
            chat_handler.RECALL_KEY: recall_tokens,
            chat_handler.CATALOGUE_KEY: Catalogue("k", max_input_price=4, max_output_price=10),
        }

    def turn(self, *, reached: bool = False) -> Any:
        from unittest.mock import MagicMock

        from gptbot.llm.spend import Wall

        turn = MagicMock()
        turn.wall = Wall(spent=99.0 if reached else 0.0, limit=60.0)
        return turn

    def plain(self) -> ModelChain:
        return ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()), chain=CHAIN, max_tokens=2048
        )

    async def test_it_finds_what_lies_before_the_window_and_nothing_after(
        self, database: Database
    ) -> None:
        from gptbot.handlers import chat as chat_handler

        old = await keep(database, 7, "kite war begins", dt.datetime(2026, 10, 12, tzinfo=dt.UTC))
        window = await keep(database, 7, "kite war today", dt.datetime(2026, 11, 24, tzinfo=dt.UTC))
        chain = chat_handler._with_history(  # noqa: SLF001
            self.plain(), self.bot_data(database), self.turn(), 7, before=window.id
        )
        assert chain._history is not None  # noqa: SLF001

        found = await chain._history(HistoryRequest("kite war"))  # noqa: SLF001

        assert found is not None
        assert "kite war begins" in found and "kite war today" not in found
        assert old.id < window.id

    async def test_its_numbers_continue_after_the_turns_own(self, database: Database) -> None:
        """Phase 26: a mark names one exchange, whichever block it came from."""
        from gptbot.chat.receipts import Receipt, Receipts
        from gptbot.handlers import chat as chat_handler

        await keep(database, 7, "kite war begins", dt.datetime(2026, 10, 12, tzinfo=dt.UTC))
        receipts = Receipts()
        receipts.add([Receipt(n, dt.date(2026, 11, 1), None) for n in (1, 2, 3)])
        chain = chat_handler._with_history(  # noqa: SLF001
            self.plain(), self.bot_data(database), self.turn(), 7, before=None, receipts=receipts
        )
        assert chain._history is not None  # noqa: SLF001

        found = await chain._history(HistoryRequest("kite war"))  # noqa: SLF001

        assert found is not None and "[E4] " in found
        assert receipts.next_number == 5

    async def test_off_with_recall_off_or_the_budget_spent(self, database: Database) -> None:
        from gptbot.handlers import chat as chat_handler

        off = chat_handler._with_history(  # noqa: SLF001
            self.plain(), self.bot_data(database, recall_tokens=0), self.turn(), 7, before=None
        )
        spent = chat_handler._with_history(  # noqa: SLF001
            self.plain(), self.bot_data(database), self.turn(reached=True), 7, before=None
        )
        assert off._history is None and spent._history is None  # noqa: SLF001


TAM = "Tam (@t4mm, id 9, lang en)"
TAM_LATER = "Tamsin (@t4mm, id 9, admin)"
TAMMO = "Tammo (@seagull, id 11)"


async def say(database: Database, speaker: str, text: str, reply: str = "noted") -> StoredMessage:
    async with database.session() as db:
        row = await stored.append(
            db, chat_id=7, role="user", content=f"{speaker}: {text}", speaker=speaker
        )
        await stored.append(db, chat_id=7, role="assistant", content=reply)
        await db.flush()
    return row


class TestWhoIsMeant:
    LABELS: ClassVar[list[str]] = [TAM, TAMMO, TAM_LATER, "Sam (id 7)"]

    @pytest.mark.parametrize(
        ("person", "expected"),
        [
            # Every label that person has had, not only the one that matched.
            ("tam", [TAM, TAM_LATER]),
            ("@T4MM", [TAM, TAM_LATER]),
            ("9", [TAM, TAM_LATER]),
            ("id 9", [TAM, TAM_LATER]),
            ("Tam (@t4mm, id 9)", [TAM, TAM_LATER]),
            ("tammo", [TAMMO]),
            ("Tams", [TAM, TAM_LATER]),
            ("sam", ["Sam (id 7)"]),
            ("llama", []),
            ("@", []),
        ],
    )
    def test_a_name_handle_or_id(self, person: str, expected: list[str]) -> None:
        assert recollection.labels_for(person, self.LABELS) == expected

    def test_a_label_with_no_id_is_nobody(self) -> None:
        assert recollection.labels_for("tam", ["Tam", "Someone else"]) == []


class TestOnePersonsMessages:
    """Asked about a person, the index alone finds only the messages that name them."""

    async def ask(
        self, database: Database, request: HistoryRequest, *, before: int | None = None
    ) -> str | None:
        from gptbot.handlers import chat as chat_handler

        offered = TestTheHandlerOffersIt()
        chain = chat_handler._with_history(  # noqa: SLF001
            offered.plain(), offered.bot_data(database), offered.turn(), 7, before=before
        )
        assert chain._history is not None  # noqa: SLF001
        return await chain._history(request)  # noqa: SLF001

    async def test_what_they_said_and_not_who_mentioned_them(self, database: Database) -> None:
        await say(database, TAM, "my bike chain snapped")
        await say(database, "Sam (id 7)", "tam is late again", reply="Tam always is")
        await say(database, TAM_LATER, "the pizza was cold")

        found = await self.ask(database, HistoryRequest("tam", person="tam"))

        assert found is not None
        assert "all 2 found" in found
        assert "bike chain" in found and "pizza was cold" in found
        assert "late again" not in found and "always is" not in found
        # Dated and named, with no role: an old message is not an instruction.
        assert "Tamsin (@t4mm, id 9): the pizza" in found

    async def test_a_search_for_just_a_name_brings_what_they_said_too(
        self, database: Database
    ) -> None:
        """What the model sent on the day, with no `person`."""
        await say(database, TAM, "my bike chain snapped")
        await say(database, "Sam (id 7)", "tam is late again")
        await say(database, "Sam (id 7)", "tam ate my pizza")

        found = await self.ask(database, HistoryRequest("Tam"))
        assert found is not None and "bike chain" in found and "late again" in found

        found = await self.ask(database, HistoryRequest("tam pizza"))
        assert found is not None and "ate my pizza" in found and "bike chain" not in found

    def test_a_name_two_people_share_is_nobody(self) -> None:
        labels = [TAM, "Tam (id 12)", TAMMO]
        assert recollection.named_by(["tam"], labels) == []
        assert recollection.named_by(["tammo"], labels) == [TAMMO]
        assert recollection.named_by([], labels) == []

    async def test_about_a_topic_it_is_only_theirs(self, database: Database) -> None:
        await say(database, TAM, "the kite war begins")
        await say(database, TAMMO, "the kite war is silly")

        found = await self.ask(database, HistoryRequest("kite war", person="@t4mm"))

        assert found is not None and "[E1] " in found
        assert "begins" in found and "silly" not in found

    async def test_a_topic_they_never_raised_is_said_to_be_missing(
        self, database: Database
    ) -> None:
        await say(database, TAM, "my bike chain snapped")

        found = await self.ask(database, HistoryRequest("llamas", person="tam"))

        assert found is not None
        assert "None of them matched" in found and "bike chain" in found

    async def test_the_window_the_period_and_a_stranger(self, database: Database) -> None:
        old = await say(database, TAM, "before the window")
        shown = await say(database, TAM, "already in front of the model")

        found = await self.ask(database, HistoryRequest("", person="tam"), before=shown.id)
        assert found is not None and "before the window" in found and "in front" not in found
        assert old.id < shown.id

        past = HistoryRequest("", until=dt.date(2020, 1, 1), person="tam")
        assert await self.ask(database, past) is None
        assert await self.ask(database, HistoryRequest("", person="llama")) is None

    async def test_nobody_opted_out_is_found(self, database: Database) -> None:
        from gptbot.db.models import ChatOptOut

        await say(database, TAM, "the kite war begins")
        async with database.session() as db:
            db.add(ChatOptOut(chat_id=7, user_id=9))

        assert await self.ask(database, HistoryRequest("", person="tam")) is None
        assert await self.ask(database, HistoryRequest("kite war", person="tam")) is None

    async def test_another_chat_is_never_read(self, database: Database) -> None:
        async with database.session() as db:
            await stored.append(db, chat_id=8, role="user", content=f"{TAM}: secret", speaker=TAM)
        assert await self.ask(database, HistoryRequest("", person="tam")) is None

    async def test_too_much_is_spread_over_the_whole_time(self, database: Database) -> None:
        rows = [await say(database, TAM, f"message {n} " + "words " * 30) for n in range(200)]

        found = recollection.said_block(rows)

        assert found is not None
        assert estimate_tokens(found) <= recollection.PERSON_TOKEN_CAP
        numbers = [int(n) for n in re.findall(r": message (\d+) ", found)]
        assert numbers == sorted(set(numbers)) and len(numbers) > 50
        assert numbers[0] < 10 and numbers[-1] == 199
        assert f"{len(numbers)} spread over the 200 found" in found

    def test_the_person_is_read_off_the_call(self) -> None:
        def call(**arguments: Any) -> ToolCall:
            return ToolCall(id=None, name=HISTORY_TOOL_NAME, arguments=json.dumps(arguments))

        assert history_request([call(query="", person=" Tam ")]) == HistoryRequest("", person="Tam")
        assert history_request([call(query="", person=9)]) == HistoryRequest("", person="9")
        assert history_request([call(query="", person="  ")]) is None
        assert HistoryRequest("kites", person="Tam").described() == '"kites" from Tam'
