"""Phase 25: a PDF read whole by the models that can, and as text by the rest.

respx for OpenRouter, so what is under test is the request each attempt
actually sends: the file part, the pinned engine and the routing.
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
from telegram import Chat, Document, Message, Update, User

from gptbot.core.attachments import Extracted
from gptbot.db.models import StoredMessage, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.catalogue import Catalogue, accepts_files
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import to_claude
from gptbot.llm.client import BASE_URL, OpenRouterClient
from gptbot.llm.documents import (
    NATIVE_PDF_PLUGIN,
    UNSEEN_NOTE,
    document_part,
    has_document,
    text_of,
    without_documents,
)

ENDPOINT = f"{BASE_URL}/chat/completions"
PDF_URL = "data:application/pdf;base64,JVBERi0xLjQK"
TURN: list[dict[str, Any]] = [
    {"role": "system", "content": "You are a bot."},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "what does it say?"},
            document_part("plan.pdf", PDF_URL),
        ],
    },
]


def answered(model: str, text: str = "It says hello.") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 20, "cost": 0.001},
        },
    )


def bodies(route: respx.Route) -> list[dict[str, Any]]:
    return [json.loads(call.request.content) for call in route.calls]


class TestTheParts:
    def test_a_file_part_is_found_and_swapped_for_the_note(self) -> None:
        assert has_document(TURN)
        swapped = without_documents(TURN)
        assert not has_document(swapped)
        assert swapped[-1]["content"][-1] == {"type": "text", "text": UNSEEN_NOTE}
        # The input is untouched: the next attempt may be able to read it.
        assert has_document(TURN)

    def test_text_of_never_counts_base64(self) -> None:
        assert text_of(TURN[-1]["content"]) == "what does it say?"
        assert text_of("plain") == "plain"

    def test_file_input_is_read_from_the_listing(self) -> None:
        assert accepts_files({"architecture": {"input_modalities": ["text", "file"]}})
        assert not accepts_files({"architecture": {"input_modalities": ["text", "image"]}})
        assert not accepts_files({})


class TestEachAttempt:
    @respx.mock
    async def test_a_file_model_gets_the_pdf_with_the_engine_pinned_and_no_flex(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answered("files/model"))
        async with httpx.AsyncClient() as client:
            chain = ModelChain(
                OpenRouterClient("k", client=client), chain=["files/model"], max_tokens=2048
            ).reading_files(frozenset({"files/model"}))
            await chain.complete(TURN)

        [body] = bodies(route)
        assert body["messages"][-1]["content"][-1]["type"] == "file"
        assert NATIVE_PDF_PLUGIN in body["plugins"]
        assert "provider" not in body

    @respx.mock
    async def test_any_other_model_gets_the_note_and_no_plugin(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answered("plain/model"))
        async with httpx.AsyncClient() as client:
            chain = ModelChain(
                OpenRouterClient("k", client=client), chain=["plain/model"], max_tokens=2048
            ).reading_files(frozenset({"files/model"}))
            await chain.complete(TURN)

        [body] = bodies(route)
        assert not has_document(body["messages"])
        assert {"type": "text", "text": UNSEEN_NOTE} in body["messages"][-1]["content"]
        assert "plugins" not in body

    @respx.mock
    async def test_the_fallback_after_a_file_model_fails_reads_the_text(self) -> None:
        def by_model(request: httpx.Request) -> httpx.Response:
            models = json.loads(request.content)["models"]
            if models == ["files/model"]:
                return httpx.Response(500, json={"error": {"message": "down", "code": 500}})
            return answered(models[0])

        route = respx.post(ENDPOINT).mock(side_effect=by_model)
        async with httpx.AsyncClient() as client:
            chain = ModelChain(
                OpenRouterClient("k", client=client),
                chain=["files/model", "plain/model"],
                max_tokens=2048,
            ).reading_files(frozenset({"files/model"}))
            done = await chain.complete(TURN)

        assert done.model == "plain/model"
        first, *rest = bodies(route)
        assert has_document(first["messages"])
        assert rest
        assert not any(has_document(body["messages"]) for body in rest)

    @respx.mock
    async def test_without_reading_files_no_openrouter_model_is_sent_one(self) -> None:
        """A stray file part reaches Claude only: the safe default."""
        route = respx.post(ENDPOINT).mock(return_value=answered("files/model"))
        async with httpx.AsyncClient() as client:
            chain = ModelChain(
                OpenRouterClient("k", client=client), chain=["files/model"], max_tokens=2048
            )
            assert not chain.reads_files()
            await chain.complete(TURN)

        assert not has_document(bodies(route)[0]["messages"])

    def test_claude_always_reads_files(self) -> None:
        chain = ModelChain(
            OpenRouterClient("k"), chain=["anthropic:claude-opus-5-5"], max_tokens=2048
        )
        assert chain.reads_files()


def test_claude_gets_a_document_block() -> None:
    _, turns = to_claude(TURN)
    blocks = turns[-1]["content"]
    assert {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"},
    } in blocks


# The handler, with the download replaced by what extraction returns.

FILE_MODEL = "files/model"
PLAIN_MODEL = "plain/model"


def catalogue(files: frozenset[str]) -> Catalogue:
    listing = Catalogue("k", max_input_price=4, max_output_price=10)
    listing._file_ids = files  # noqa: SLF001
    return listing


def context_for(database: Database, client: httpx.AsyncClient, chain: list[str]) -> Any:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: ModelChain(
            OpenRouterClient("k", client=client), chain=chain, max_tokens=2048
        ),
        chat_handler.DB_KEY: database,
        chat_handler.CATALOGUE_KEY: catalogue(frozenset({FILE_MODEL})),
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.BUDGET_USD_KEY: 60.0,
        chat_handler.STREAM_KEY: False,
    }
    return context


def pdf_update(bot: Any) -> Update:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        caption="what does it say?",
        document=Document(
            file_id="d",
            file_unique_id="du",
            file_name="plan.pdf",
            mime_type="application/pdf",
            file_size=64,
        ),
    )
    message.set_bot(bot)
    return Update(update_id=1, message=message)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    shown: list[str] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        shown.append(text)
        return Message(
            message_id=1000 + len(shown), date=dt.datetime.now(tz=dt.UTC), chat=self.chat
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return shown


def extracted_as(monkeypatch: pytest.MonkeyPatch, extracted: Extracted) -> None:
    async def read(message: Message, attachment: Any) -> Extracted:
        return extracted

    monkeypatch.setattr(chat_handler, "_read_attachment", read)


class TestTheHandler:
    @respx.mock
    async def test_a_pdf_rides_the_turn_whole_and_is_stored_as_text(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        extracted_as(
            monkeypatch,
            Extracted(text="The word is MARMALADE.", document_data_url=PDF_URL, pages=2),
        )
        route = respx.post(ENDPOINT).mock(return_value=answered(FILE_MODEL))
        async with httpx.AsyncClient() as client:
            context = context_for(database, client, [FILE_MODEL])
            await chat_handler.respond(pdf_update(context.bot), context)

        [body] = bodies(route)
        content = body["messages"][-1]["content"]
        assert content[-1] == document_part("plan.pdf", PDF_URL)
        assert "[attached PDF: plan.pdf, 2 pages]" in content[0]["text"]
        assert "MARMALADE" in content[0]["text"]
        async with database.session() as db:
            rows = (await db.execute(select(StoredMessage))).scalars().all()
        user_row = next(row for row in rows if row.role == "user")
        assert "MARMALADE" in user_row.content
        assert "base64" not in user_row.content
        # Recorded for the weekly summary (0028), on the reply's usage row.
        async with database.session() as db:
            record = (await db.execute(select(UsageRecord))).scalar_one()
        assert record.pdf is True

    @respx.mock
    async def test_a_scan_reaches_a_file_model(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        extracted_as(monkeypatch, Extracted(document_data_url=PDF_URL, pages=3))
        route = respx.post(ENDPOINT).mock(return_value=answered(FILE_MODEL))
        async with httpx.AsyncClient() as client:
            context = context_for(database, client, [FILE_MODEL])
            await chat_handler.respond(pdf_update(context.bot), context)

        [body] = bodies(route)
        content = body["messages"][-1]["content"]
        assert "3 pages, no text layer" in content[0]["text"]
        assert content[-1]["type"] == "file"

    @respx.mock
    async def test_a_scan_with_no_model_to_read_it_is_refused_unasked(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        extracted_as(monkeypatch, Extracted(document_data_url=PDF_URL, pages=3))
        route = respx.post(ENDPOINT).mock(return_value=answered(PLAIN_MODEL))
        async with httpx.AsyncClient() as client:
            context = context_for(database, client, [PLAIN_MODEL])
            await chat_handler.respond(pdf_update(context.bot), context)

        assert not route.calls
        assert sent == [f"Sorry, {chat_handler.NO_DOCUMENT_READER}."]

    @respx.mock
    async def test_past_the_cap_the_turn_says_text_only(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        extracted_as(
            monkeypatch, Extracted(text="Chapter one.", pages=51, not_whole="over 50 pages")
        )
        route = respx.post(ENDPOINT).mock(return_value=answered(FILE_MODEL))
        async with httpx.AsyncClient() as client:
            context = context_for(database, client, [FILE_MODEL])
            await chat_handler.respond(pdf_update(context.bot), context)

        [body] = bodies(route)
        assert not has_document(body["messages"])
        assert "51 pages, over 50 pages so not shown whole" in text_of(
            body["messages"][-1]["content"]
        )
