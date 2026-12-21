"""Claude drawing with code when the image model cannot be paid for (Phase 45).

The Claude client and the chain run over httpx2.MockTransport, OpenRouter over
respx, so what is asserted is the request each API would get. No live calls.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import httpx2
import pytest
import respx
from sqlalchemy import select

from gptbot.chat.defuse import defuse
from gptbot.config import Settings
from gptbot.db import history, usage
from gptbot.db.models import DRAWING, StoredMessage, UsageRecord, WorkspaceFile
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import drawing as drawing_handler
from gptbot.llm import drawing
from gptbot.llm.errors import LLMError
from gptbot.llm.image import ASPECT_RATIOS, ImageGeneration, ImageRequest, withheld_block
from tests.unit.test_bot_wiring import make_settings
from tests.unit.test_claude_client import HEAD, error, message, text
from tests.unit.test_code_files import client_on, deleted, plain, ran
from tests.unit.test_image_chain import IMAGES
from tests.unit.test_workspace import Chatting, Uploading, boxed

WISH = "A fox in a raincoat"


def wants_a_picture(prompt: str = WISH) -> dict[str, Any]:
    call = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "generate_image",
        "input": {"prompt": prompt, "aspect_ratio": "3:4"},
    }
    return message([call], stop_reason="tool_use")


def a_picture() -> dict[str, Any]:
    return boxed([ran("s1"), plain("s1", "file_fox"), text("A fox.")], box="container_fox")


class Studio:
    """Answers a drawing request apart from the chat's, which take their turns in order."""

    def __init__(self, drawn: Any, *chat: Any) -> None:
        self.drawn = drawn
        self.chat = list(chat)
        self.drawings: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.hold = asyncio.Event()
        self.hold.set()

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        from tests.unit.test_claude_client import events_for, sse

        body = json.loads(request.content)
        drawing_it = "playwright" in json.dumps(body["messages"])
        (self.drawings if drawing_it else self.requests).append(body)
        if drawing_it:
            await self.hold.wait()
        reply = self.drawn if drawing_it else self.chat.pop(0)
        if isinstance(reply, httpx2.Response):
            return reply
        if body.get("stream"):
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse(events_for(reply))
            )
        return httpx2.Response(200, json=reply)


class Drawing(Chatting):
    """A chat led by Claude, with drawing on and, unless named, no image model."""

    def __init__(
        self,
        database: Database,
        monkeypatch: pytest.MonkeyPatch,
        drawn: Any,
        *replies: Any,
        image_model: str = "",
    ) -> None:
        super().__init__(database, monkeypatch)
        self.studio = Studio(drawn, *replies)
        claude = client_on(_apart(self.studio, self.api), code_execution=True)
        data = self.context.application.bot_data
        data[chat_handler.CLAUDE_KEY] = claude
        data[chat_handler.CHAIN_KEY]._claude = claude
        data[chat_handler.IMAGES_KEY] = ImageGeneration(model=image_model)
        data[chat_handler.IMAGE_CAP_KEY] = 10
        data[drawing_handler.MODEL_KEY] = HEAD
        data[drawing_handler.CAP_KEY] = 5
        self.data_ = data

    async def finish(self) -> None:
        await asyncio.gather(*self.data_.get(drawing_handler.RUNNING_KEY, {}).values())

    def told(self) -> str:
        return json.dumps(self.studio.requests[-1]["messages"])


def _apart(studio: Studio, files: Uploading) -> Any:
    async def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/v1/files"):
            return files(request)
        return await studio(request)

    return handle


async def question(database: Database) -> str:
    async with database.session() as db:
        row = (await db.execute(select(StoredMessage))).scalars().first()
    assert row is not None
    return row.content


async def drawings(database: Database) -> list[UsageRecord]:
    async with database.session() as db:
        rows = await db.execute(select(UsageRecord).where(UsageRecord.kind == DRAWING))
        return list(rows.scalars())


def test_the_room_can_be_spent_within_the_timeout() -> None:
    """A drawing the clock stops is billed and reports no usage, so it is in no total."""
    assert drawing.MAX_TOKENS / 91 < drawing.TIMEOUT_SECONDS


class TestTheRequest:
    async def test_it_carries_the_description_and_nothing_else(self) -> None:
        studio = Studio(a_picture())
        written: list[str] = []

        drawn = await client_on(_apart(studio, Uploading())).draw(
            HEAD, ImageRequest(WISH, "3:4"), written=written
        )

        (sent,) = studio.drawings
        assert sent["max_tokens"] == drawing.MAX_TOKENS
        assert sent["output_config"] == {"effort": drawing.EFFORT}
        assert [tool["name"] for tool in sent["tools"]] == ["code_execution"]
        assert len(sent["messages"]) == 1 and "system" not in sent
        assert WISH in json.dumps(sent) and "864x1152" in json.dumps(sent)
        assert (drawn.file_id, drawn.container_id) == ("file_fox", "container_fox")
        assert written == ["file_fox"]

    async def test_one_that_drew_nothing_is_returned_with_its_bill(self) -> None:
        studio = Studio(message([text("I ran out")], stop_reason="max_tokens"))

        drawn = await client_on(_apart(studio, Uploading())).draw(
            HEAD, ImageRequest(WISH), written=[]
        )

        assert drawn.file_id is None and drawn.stopped == "max_tokens"
        assert drawn.cost is not None and drawn.cost > 0

    async def test_one_that_never_ends_is_given_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(drawing, "TIMEOUT_SECONDS", 0.01)
        studio = Studio(a_picture())
        studio.hold.clear()

        with pytest.raises(LLMError, match="drawing took over"):
            await client_on(_apart(studio, Uploading())).draw(HEAD, ImageRequest(WISH), written=[])

    def test_every_shape_on_offer_has_a_size(self) -> None:
        assert set(drawing.SIZES) == set(ASPECT_RATIOS)


class TestInAChat:
    async def test_the_reply_comes_first_and_the_picture_by_itself(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Drawing(database, monkeypatch, a_picture(), wants_a_picture(), message([text("Ok")]))
        chat.studio.hold.clear()

        await chat.send("draw a fox")

        assert "The picture is being drawn now" in chat.told()
        assert len(chat.said) == 1
        assert (await question(database)).endswith(drawing.DRAWING_NOTE)
        chat.studio.hold.set()
        await chat.finish()
        assert (await question(database)).endswith(f"draw a fox\n\n{drawing.SENT_NOTE}")
        assert len(chat.said) == 1
        assert deleted(chat.api) == ["file_fox"]
        (row,) = await drawings(database)
        assert row.model == HEAD and row.cached_tokens is not None
        async with database.session() as db:
            (file,) = (await db.execute(select(WorkspaceFile))).scalars()
        assert (file.container_id, file.telegram_message_id) == ("container_fox", 1002)

    async def test_one_that_fails_is_said_and_never_left_as_coming(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Drawing(
            database,
            monkeypatch,
            message([text("No")], stop_reason="max_tokens"),
            wants_a_picture(),
            message([text("Ok")]),
        )

        await chat.send("draw a fox")
        await chat.finish()

        assert chat.said[-1] == drawing_handler.COULD_NOT_DRAW
        assert (await question(database)).endswith(drawing.FAILED_NOTE)
        assert len(await drawings(database)) == 1

    async def test_spent_credit_stands_the_wall(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        broke = error(400, "invalid_request_error", "Your credit balance is too low")
        chat = Drawing(database, monkeypatch, broke, wants_a_picture(), message([text("Ok")]))

        await chat.send("draw a fox")
        await chat.finish()

        assert chat.data_[chat_handler.CHAIN_KEY].credit.stands()
        assert chat.said[-1] == drawing_handler.COULD_NOT_DRAW

    async def test_one_at_a_time_for_a_chat(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Drawing(
            database,
            monkeypatch,
            a_picture(),
            *(wants_a_picture(), message([text("Ok")])) * 2,
        )
        chat.studio.hold.clear()

        await chat.send("draw a fox")
        await chat.send("draw a cat")

        assert "No new picture was started" in chat.told()
        assert len(chat.studio.drawings) == 1
        chat.studio.hold.set()
        await chat.finish()
        assert chat.data_[drawing_handler.RUNNING_KEY] == {}

    async def test_past_the_days_cap_none_is_started(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Drawing(database, monkeypatch, a_picture(), wants_a_picture(), message([text("Ok")]))
        chat.data_[drawing_handler.CAP_KEY] = 1
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=7,
                model=HEAD,
                prompt_tokens=1,
                completion_tokens=1,
                streamed=False,
                kind=DRAWING,
            )

        await chat.send("draw a fox")

        assert "as many as it can today" in chat.told()
        assert chat.studio.drawings == []

    async def test_a_deploy_ends_it_and_history_says_it_was_not_made(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = Drawing(database, monkeypatch, a_picture(), wants_a_picture(), message([text("Ok")]))
        chat.studio.hold.clear()
        await chat.send("draw a fox")

        await drawing_handler.stop(chat.data_)

        assert (await question(database)).endswith(drawing.FAILED_NOTE)
        assert chat.data_[drawing_handler.RUNNING_KEY] == {}


class TestWhenItDraws:
    @respx.mock
    async def test_the_image_model_goes_first(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.unit.test_image import drawn as image_drawn

        images = respx.post(IMAGES).mock(return_value=image_drawn())
        chat = Drawing(
            database,
            monkeypatch,
            a_picture(),
            wants_a_picture(),
            message([text("Ok")]),
            image_model="draw/model",
        )

        await chat.send("draw a fox")

        assert images.called and chat.studio.drawings == []

    @respx.mock
    async def test_it_draws_once_the_image_model_cannot_be_paid_for(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        broke = httpx.Response(402, json={"error": {"code": 402, "message": "no credits"}})
        images = respx.post(IMAGES).mock(return_value=broke)
        chat = Drawing(
            database,
            monkeypatch,
            a_picture(),
            *(wants_a_picture(), message([text("Ok")])) * 2,
            image_model="draw/model",
        )

        await chat.send("draw a fox")
        await chat.finish()
        await chat.send("draw a cat")
        await chat.finish()

        assert images.call_count == 1  # The second time it is known to be unpaid.
        assert len(chat.studio.drawings) == 2

    @respx.mock
    async def test_any_other_failure_is_answered_in_words_as_before(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        down = httpx.Response(500, json={"error": {"code": 500, "message": "down"}})
        respx.post(IMAGES).mock(return_value=down)
        chat = Drawing(
            database,
            monkeypatch,
            a_picture(),
            wants_a_picture(),
            message([text("Ok")]),
            image_model="draw/model",
        )

        await chat.send("draw a fox")

        assert "The picture could not be made this time" in chat.told()
        assert chat.studio.drawings == []

    async def test_never_a_photo_to_change(self) -> None:
        chain = _chain_that_draws()

        assert chain._drawn_by_code(ImageRequest(WISH), "funds", edit=True) == withheld_block(
            "funds"
        )

    async def test_never_past_the_chats_daily_pictures_or_with_the_credit_spent(self) -> None:
        chain = _chain_that_draws()
        assert "as many" in chain._drawn_by_code(ImageRequest(WISH), "limit", edit=False)
        assert "being drawn" in chain._drawn_by_code(ImageRequest(WISH), "budget", edit=False)

        chain.credit.raise_until(None)

        assert "paused" in chain._drawn_by_code(ImageRequest(WISH), "funds", edit=False)


def _chain_that_draws() -> Any:
    from tests.unit.test_image_chain import make_chain

    return make_chain().with_drawing(lambda request: "started")


class TestTheNotes:
    def test_a_retry_asks_the_question_without_its_note(self) -> None:
        for note in drawing.NOTES:
            assert drawing.without_note(f"draw a fox\n\n{note}") == "draw a fox"

    def test_a_failed_retry_does_not_unsend_the_first(self) -> None:
        stored = f"draw a fox\n\n{drawing.SENT_NOTE}"
        assert drawing.settled(stored, drawing.FAILED_NOTE) == stored

    def test_nobody_can_write_one(self) -> None:
        for note in (*drawing.NOTES, *(drawing.block(s) for s in ("started", "busy", "limit"))):
            assert not defuse(note).startswith("[")

    async def test_a_question_cleared_meanwhile_is_left_alone(self, database: Database) -> None:
        async with database.session() as db:
            assert not await history.settle_drawing(db, 7, 1, drawing.SENT_NOTE)


class TestTheSetting:
    def test_it_is_off_by_default(self) -> None:
        assert Settings.model_fields["llm_drawing_model"].default == ""

    def test_only_a_claude_model_can_draw(self) -> None:
        with pytest.raises(ValueError, match="LLM_DRAWING_MODEL"):
            make_settings(llm_drawing_model="draw/model", anthropic_api_key="k")

    def test_it_needs_the_key(self) -> None:
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            make_settings(llm_drawing_model=HEAD, anthropic_api_key=None)
