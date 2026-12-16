"""A model asked for by name: "opus, settle this" (Phase 29, llm/names.py).

The parser is pure and the names come from model IDs, so most of this runs
without a database. The handler half checks the name leads the turn where the
pin and the budget wall are applied, never past them.
"""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from telegram import Chat, Message, MessageEntity, Update, User

from gptbot.db import preferences
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.client import Completion
from gptbot.llm.names import GENERIC, named_model, names_for, opening_name, short_names
from gptbot.llm.spend import FundsWall
from tests.unit.test_budget_wall import MODELS_URL, free_catalogue, spend

OPUS = "anthropic:claude-opus-5-5"
CARBON = "google/gemini-4-carbon"
GEMMA = "google/gemma-4-31b-it:free"
ROUTER = "openrouter/free"
# The shape of a real chain: a paid head, Claude, two free entries.
REACHABLE = [CARBON, OPUS, GEMMA, ROUTER]


class TestNames:
    def test_a_claude_entry_answers_to_its_family_and_its_whole_name(self) -> None:
        assert names_for(OPUS) == {"claude", "opus", "claude-opus-5-5"}

    def test_the_vendor_and_the_variant_are_not_names(self) -> None:
        assert names_for(GEMMA) == {"gemma", "gemma-4-31b-it"}
        assert "google" not in names_for(CARBON)

    def test_a_router_has_no_name(self) -> None:
        """openrouter/free is a route, and "free" is the commonest opener of the lot."""
        assert names_for(ROUTER) == frozenset()

    def test_generic_words_never_name_a_model(self) -> None:
        for word in ("free", "preview", "pro", "mini", "gpt", "note"):
            assert word in GENERIC
        assert names_for("openai/gpt-6-mini") == {"gpt-6-mini"}

    def test_a_name_two_models_share_means_neither(self) -> None:
        names = short_names([CARBON, "google/gemini-3.8-flash"])
        assert "gemini" not in names
        assert names["carbon"] == CARBON
        assert names["flash"] == "google/gemini-3.8-flash"

    def test_the_same_model_twice_is_still_one_model(self) -> None:
        assert short_names([OPUS, OPUS])["opus"] == OPUS


class TestTheOpening:
    @pytest.mark.parametrize(
        ("text", "word"),
        [
            ("opus, settle this", "opus"),
            ("Opus: settle this", "opus"),
            ("  OPUS ,settle this", "opus"),
            ("gemini-4-carbon, hi there", "gemini-4-carbon"),
            ("@gptbot opus, settle this", "opus"),
            ("@GPTBot, opus: settle this", "opus"),
        ],
    )
    def test_the_word_before_a_comma_or_colon(self, text: str, word: str) -> None:
        assert opening_name(text, "gptbot") == word

    @pytest.mark.parametrize(
        "text",
        [
            "settle this, opus",  # only at the start
            "ask opus, it knows",
            "opus settle this",  # no comma or colon
            "opus,",  # nothing to answer
            "opus:   ",
            "10:30 works for me",
            "@someone opus, look",  # someone else's mention is not skipped
            "@gptbotx opus, look",  # nor is a handle that merely starts with the bot's
            "",
        ],
    )
    def test_anything_else_is_no_name(self, text: str) -> None:
        assert opening_name(text, "gptbot") is None

    def test_without_the_bots_handle_a_mention_is_not_skipped(self) -> None:
        assert opening_name("@gptbot opus, settle this", None) is None


# Ordinary messages people send a bot in a group, in a direct chat, or as a
# reply to it: none of them asks for a model. Written to catch the openers a
# name parser would trip on (a colon after a label, a comma after a greeting
# or a person's name, links, times, "free" and its kind). The count below is
# the offline check the plan asks for, in place of a probe.
ORDINARY = [
    "hey, what's the weather like in Lisbon tomorrow?",
    "lol: that's the best thing I've read all week",
    "Note: the meeting moved to Thursday",
    "PS: bring snacks",
    "Re: the trip, are we still on?",
    "Update: flights are booked",
    "Free: two tickets to the gig if anyone wants them",
    "free, as in beer or as in speech?",
    "Pro tip: book early",
    "Flash: the shop is closing early",
    "Quick question: how long do I boil an egg",
    "ok, so what does that mean for us",
    "yes, and the other thing?",
    "Sam, can you settle this",
    "Marlo: is this true?",
    "Gemma, are you coming tonight?",
    "Carbon: the element, not the band, what's its atomic number",
    "https://example.com/article what's this about",
    "http://example.com: read this",
    "TL;DR: give me the short version",
    "e.g., something like that",
    "Translate: bonjour",
    "Summary, please",
    "claude-like answers please, keep it short",
    "gpt, what time is it in Tokyo",
    "bot: say something funny",
    "Question for you: is a hot dog a sandwich",
    "Thanks, that helped",
    "Wait, really?",
    "Also: who won last night",
    "Step 1: preheat the oven, then what?",
    "Fun fact: octopuses have three hearts",
    "Me: I'll be on time. Also me:",
    "Hmm, not sure about that",
    "Honestly, just pick one",
    "@gptbot what's 12 times 13",
    "@gptbot, settle this: tabs or spaces",
    "Edit: never mind, found it",
    "Warning: spoilers ahead",
]

# Messages that do ask, which the parser must catch.
ASKING = [
    "opus, settle this once and for all",
    "Opus: which of these two is right",
    "@gptbot opus, settle this",
    "claude, what do you make of it",
    "carbon: quick one, what's 2+2",
    "gemma, say hi",
    "gemini-4-carbon: hello",
]


class TestFalseTriggers:
    """The offline count: ordinary messages over the real chain's names."""

    def triggered(self, texts: list[str]) -> list[tuple[str, str]]:
        hits = []
        for text in texts:
            model = named_model(text, REACHABLE, "gptbot")
            if model is not None:
                hits.append((text, model))
        return hits

    def test_ordinary_messages_name_almost_nothing(self) -> None:
        """Two of thirty-nine, both a word that is a model's name and a person's or a thing's.

        "Gemma, are you coming" said to the bot (a reply to it) goes to gemma,
        free; "Carbon: the element" goes to the head, which it would have
        anyway. Neither reaches a paid model it would not otherwise.
        """
        assert self.triggered(ORDINARY) == [
            ("Gemma, are you coming tonight?", GEMMA),
            ("Carbon: the element, not the band, what's its atomic number", CARBON),
        ]

    def test_every_real_request_is_caught(self) -> None:
        assert [model for _, model in self.triggered(ASKING)] == [
            OPUS,
            OPUS,
            OPUS,
            OPUS,
            CARBON,
            GEMMA,
            CARBON,
        ]


# The handler half.

CHAIN = ["paid/primary", OPUS, "free/gemma-4-it", "free/two"]


class NameAware:
    """Records what leads each turn. Every narrowed view shares the record."""

    def __init__(self, models: list[str] | None = None, record: dict[str, Any] | None = None):
        self._chain = list(models if models is not None else CHAIN)
        self.record: dict[str, Any] = record if record is not None else {"led": [], "served": []}
        self.funds = FundsWall()

    @property
    def chain(self) -> list[str]:
        return list(self._chain)

    def excluding(self, model: str) -> NameAware:
        return NameAware([m for m in self._chain if m != model] or self._chain, self.record)

    def led_by(self, model: str) -> NameAware:
        self.record["led"].append(model)
        if model not in self._chain:
            return self
        return NameAware([model, *(m for m in self._chain if m != model)], self.record)

    def headed_by(self, model: str, fallbacks: list[str]) -> NameAware:
        return NameAware([model, *(m for m in fallbacks if m != model)], self.record)

    def restricted_to(self, models: list[str]) -> NameAware:
        kept = [m for m in self._chain if m in set(models)]
        if not kept:
            raise ValueError("none")
        return NameAware(kept, self.record)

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
        self.record["served"].append(self._chain[0])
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


def context_for(chain: Any, database: Database, **extra: Any) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: False,
        **extra,
    }
    return context


def said(text: str, *, group: bool = False) -> Update:
    entities = None
    if text.startswith("@gptbot"):
        entities = (MessageEntity(type=MessageEntity.MENTION, offset=0, length=7),)
    msg = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.SUPERGROUP if group else Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=text,
        entities=entities,
    )
    return Update(update_id=1, message=msg)


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


class TestTheNamedModelAnswers:
    async def test_it_leads_this_turn(self, database: Database, reply: AsyncMock) -> None:
        chain = NameAware()

        await chat_handler.respond(said("opus, settle this"), context_for(chain, database))

        assert chain.record["served"] == [OPUS]

    async def test_in_a_group_after_the_mention(self, database: Database, reply: AsyncMock) -> None:
        chain = NameAware()

        await chat_handler.respond(
            said("@gptbot gemma: hi", group=True), context_for(chain, database)
        )

        assert chain.record["served"] == ["free/gemma-4-it"]

    async def test_the_text_is_sent_and_stored_as_written(
        self, database: Database, reply: AsyncMock
    ) -> None:
        from tests.unit.test_retry import stored

        await chat_handler.respond(said("opus, settle this"), context_for(NameAware(), database))

        question, _ = await stored(database)
        assert question.content.endswith("opus, settle this")

    async def test_an_unknown_name_is_ignored(self, database: Database, reply: AsyncMock) -> None:
        chain = NameAware()

        await chat_handler.respond(said("sonnet, settle this"), context_for(chain, database))

        assert chain.record == {"led": [], "served": ["paid/primary"]}

    async def test_a_name_said_later_moves_nothing(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = NameAware()

        await chat_handler.respond(
            said("what would opus say, honestly"), context_for(chain, database)
        )

        assert chain.record["led"] == []

    async def test_it_wins_over_the_pin_for_this_turn_only(
        self, database: Database, reply: AsyncMock
    ) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, "free/two")
        chain = NameAware()
        context = context_for(chain, database)

        await chat_handler.respond(said("opus, settle this"), context)
        await chat_handler.respond(said("and now?"), context)

        assert chain.record["served"] == [OPUS, "free/two"]
        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "free/two"

    async def test_naming_the_pin_is_the_pin(self, database: Database, reply: AsyncMock) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, "free/two")
        chain = NameAware()

        await chat_handler.respond(said("two: hello"), context_for(chain, database))

        assert chain.record["led"] == ["free/two"]
        assert chain.record["served"] == ["free/two"]

    async def test_a_retry_never_reads_a_name(self, database: Database, reply: AsyncMock) -> None:
        """/retry asks someone else; the stored question naming a model does not undo that."""
        from tests.unit.test_retry import retry_command, seed

        await seed(database, question="T (id 7): gemma, say hi", model="paid/primary")
        chain = NameAware()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        assert chain.record["led"] == []
        assert chain.record["served"] == [OPUS]


class TestPastTheBudget:
    @respx.mock
    async def test_a_paid_model_by_name_does_not_pass_the_wall(
        self, database: Database, reply: AsyncMock
    ) -> None:
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "free/gemma-4-it", "pricing": {"prompt": "0", "completion": "0"}},
                        {"id": "free/two", "pricing": {"prompt": "0", "completion": "0"}},
                    ]
                },
            )
        )
        await spend(database, 100.0)
        chain = NameAware()
        async with httpx.AsyncClient() as client:
            context = context_for(
                chain,
                database,
                **{
                    chat_handler.CATALOGUE_KEY: free_catalogue(client),
                    chat_handler.BUDGET_USD_KEY: 60.0,
                },
            )
            await chat_handler.respond(said("primary, settle this"), context)

        assert "paid/primary" not in chain.record["served"]
        assert chain.record["led"] == []

    @respx.mock
    async def test_claude_by_name_still_answers_past_the_cash_wall(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Paid from the credit, not the cash the budget caps (free_entries keeps it)."""
        respx.get(MODELS_URL).mock(
            return_value=httpx.Response(
                200,
                json={"data": [{"id": "free/two", "pricing": {"prompt": "0", "completion": "0"}}]},
            )
        )
        await spend(database, 100.0)
        chain = NameAware()
        async with httpx.AsyncClient() as client:
            context = context_for(
                chain,
                database,
                **{
                    chat_handler.CATALOGUE_KEY: free_catalogue(client),
                    chat_handler.BUDGET_USD_KEY: 60.0,
                },
            )
            await chat_handler.respond(said("opus, settle this"), context)

        assert chain.record["led"] == [OPUS]
        assert chain.record["served"] == [OPUS]


# A pin from the catalogue, in no chain: its names count too, and can collide.

SONNET = "vendor/claude-sonnet-9"


def priced(model_id: str, prompt: str, completion: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "name": model_id,
        "context_length": 100000,
        "pricing": {"prompt": prompt, "completion": completion},
        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
    }


def catalogue_listing() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "data": [
                priced("free/gemma-4-it", "0", "0"),
                priced("free/two", "0", "0"),
                # Paid, within the ceilings free_catalogue sets.
                priced(SONNET, "0.000001", "0.000002"),
            ]
        },
    )


class RecordingLog:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _keep(self, event: str, **fields: Any) -> None:
        self.calls.append((event, fields))

    info = warning = debug = error = exception = _keep

    def named(self) -> list[dict[str, Any]]:
        return [fields for event, fields in self.calls if event == "model_by_name"]


class TestACataloguePin:
    """A pin in no chain is reachable by name, and its names can collide with the chain's."""

    async def run(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
        text: str,
        *,
        spent: float = 0.0,
    ) -> tuple[NameAware, RecordingLog]:
        recorder = RecordingLog()
        monkeypatch.setattr(chat_handler, "log", recorder)
        respx.get(MODELS_URL).mock(return_value=catalogue_listing())
        async with database.session() as db:
            await preferences.pin_model(db, 7, SONNET)
        if spent:
            await spend(database, spent)
        chain = NameAware()
        async with httpx.AsyncClient() as client:
            context = context_for(
                chain,
                database,
                **{
                    chat_handler.CATALOGUE_KEY: free_catalogue(client),
                    chat_handler.BUDGET_USD_KEY: 60.0,
                },
            )
            await chat_handler.respond(said(text), context)
        return chain, recorder

    @respx.mock
    async def test_naming_it_is_the_pin(
        self, database: Database, reply: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chain, recorder = await self.run(database, monkeypatch, "sonnet, settle this")

        assert chain.record["served"] == [SONNET]
        assert recorder.named() == [
            {"chat_id": 7, "model": SONNET, "applied": True, "reason": None, "overrode_pin": False}
        ]

    @respx.mock
    async def test_a_name_it_shares_with_the_chain_means_neither(
        self, database: Database, reply: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ "claude" is the pin's and Opus's: nothing is guessed, and the pin leads as usual."""
        chain, recorder = await self.run(database, monkeypatch, "claude, settle this")

        assert chain.record["led"] == []
        assert chain.record["served"] == [SONNET]
        assert recorder.named() == []

    @respx.mock
    async def test_a_chain_entry_by_name_overrides_it_and_keeps_it(
        self, database: Database, reply: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chain, recorder = await self.run(database, monkeypatch, "opus, settle this")

        assert chain.record["led"] == [OPUS]
        assert chain.record["served"] == [OPUS]
        assert recorder.named()[0]["overrode_pin"] is True
        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == SONNET

    @respx.mock
    async def test_past_the_budget_it_is_turned_away_and_logged(
        self, database: Database, reply: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chain, recorder = await self.run(database, monkeypatch, "sonnet, settle this", spent=100.0)

        assert SONNET not in chain.record["served"]
        assert chain.record["led"] == []
        assert recorder.named() == [
            {
                "chat_id": 7,
                "model": SONNET,
                "applied": False,
                "reason": "budget",
                "overrode_pin": False,
            }
        ]
