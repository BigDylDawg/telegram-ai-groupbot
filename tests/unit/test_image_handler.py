"""Pictures through the handler: sent before the answer, counted, noted, withheld."""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from telegram import Chat, Document, Message, PhotoSize, Update, User
from telegram.error import BadRequest

from gptbot.core.attachments import Extracted
from gptbot.db import history
from gptbot.db.models import StoredMessage, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.image import SENT_MARKER, GeneratedImage, ImageGeneration, ImageReady, Withheld
from gptbot.llm.search import WebSearch
from gptbot.llm.stream import ContentDelta, StreamFinished
from tests.unit.test_image import PICTURE
from tests.unit.test_search_handler import spend, tool_catalogue

BOT_ID = 42
DRAWING = ImageGeneration(model="draw/model")
PROMPT = "A cat in a pirate hat"


class DrawingChain:
    """Draws, then answers, and records what each view was offered.

    Views share the record with the object that made them, like the real
    ModelChain's views share its client.
    """

    def __init__(self, record: dict[str, list[Any]] | None = None, *, draws: bool = True) -> None:
        self.record: dict[str, list[Any]] = (
            record
            if record is not None
            else {
                "search": [],
                "images": [],
                "payloads": [],
            }
        )
        self.draws = draws
        self._chain = ["tools/primary", "free/one"]

    @property
    def chain(self) -> list[str]:
        return list(self._chain)

    def _view(self) -> DrawingChain:
        view = DrawingChain(self.record, draws=self.draws)
        view._chain = list(self._chain)
        return view

    def restricted_to(self, models: list[str]) -> DrawingChain:
        view = self._view()
        view._chain = [m for m in self._chain if m in set(models)] or list(self._chain)
        return view

    def excluding(self, model: str) -> DrawingChain:
        return self._view()

    def with_search(self, search: WebSearch, tool_capable: frozenset[str]) -> DrawingChain:
        self.record["search"].append(tool_capable)
        return self._view()

    def with_images(
        self,
        images: ImageGeneration,
        tool_capable: frozenset[str],
        *,
        withheld: Withheld | None = None,
    ) -> DrawingChain:
        self.record["images"].append(withheld)
        return self._view()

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
        self.record["payloads"].append(messages)
        if self.draws:
            yield ImageReady(
                GeneratedImage(
                    data=PICTURE,
                    media_type="image/jpeg",
                    model="draw/model",
                    prompt=PROMPT,
                    prompt_tokens=17,
                    completion_tokens=1391,
                    cost=0.0357,
                )
            )
        yield ContentDelta("Ahoy!")
        yield StreamFinished(
            model="tools/primary",
            provider="Google",
            finish_reason="stop",
            usage={"prompt_tokens": 1400, "completion_tokens": 20, "cost": 0.002},
        )


@pytest.fixture
def timeline(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Everything the bot sent, in order: "photo", or the text of a message."""
    events: list[str] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        events.append(text)
        return Message(
            message_id=1000 + len(events), date=dt.datetime.now(tz=dt.UTC), chat=self.chat
        )

    async def reply_photo(self: Message, photo: Any, **kwargs: Any) -> Message:
        assert photo == PICTURE
        events.append("photo")
        return Message(
            message_id=1000 + len(events), date=dt.datetime.now(tz=dt.UTC), chat=self.chat
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    monkeypatch.setattr(Message, "reply_photo", reply_photo)
    return events


def make_context(
    chain: Any,
    database: Database,
    *,
    images: ImageGeneration | None = DRAWING,
    cap: int = 10,
    budget_usd: float = 60.0,
) -> MagicMock:
    context = MagicMock()
    context.bot.id = BOT_ID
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
        chat_handler.SEARCH_KEY: WebSearch(),
        chat_handler.IMAGES_KEY: images,
        chat_handler.IMAGE_CAP_KEY: cap,
        chat_handler.VISION_KEY: ["tools/primary"],
    }
    return context


def bot_picture(author_id: int = BOT_ID) -> Message:
    return Message(
        message_id=900,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=author_id, first_name="B", is_bot=author_id == BOT_ID),
        photo=(PhotoSize(file_id="f", file_unique_id="u", width=8, height=8, file_size=64),),
    )


def sent_file(name: str, mime_type: str, *, author_id: int = 9) -> Message:
    """A message carrying a file, as a document rather than a photo."""
    return Message(
        message_id=901,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=author_id, first_name="M", is_bot=False),
        document=Document(
            file_id="d", file_unique_id="du", file_name=name, mime_type=mime_type, file_size=64
        ),
    )


def make_update(
    bot: Any, text: str = "draw me a cat", *, replying_to: Message | None = None
) -> Update:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=text,
        reply_to_message=replying_to,
    )
    message.set_bot(bot)
    if replying_to is not None:
        replying_to.set_bot(bot)
    return Update(update_id=1, message=message)


async def rows(database: Database) -> list[UsageRecord]:
    async with database.session() as db:
        return list((await db.execute(select(UsageRecord).order_by(UsageRecord.id))).scalars())


async def stored(database: Database) -> list[StoredMessage]:
    async with database.session() as db:
        return await history.recent(db, 7)


async def drew(database: Database, count: int, *, when: dt.datetime | None = None) -> None:
    async with database.session() as db:
        for _ in range(count):
            db.add(
                UsageRecord(
                    chat_id=7,
                    model="draw/model",
                    prompt_tokens=17,
                    completion_tokens=1391,
                    cost=0.0357,
                    streamed=False,
                    kind="image",
                    created_at=when or dt.datetime.now(tz=dt.UTC),
                )
            )


class TestAPictureInTheChat:
    async def test_it_goes_out_before_the_answer(
        self, database: Database, timeline: list[str]
    ) -> None:
        context = make_context(DrawingChain(), database)

        await chat_handler.respond(make_update(context.bot), context)

        assert timeline[0] == "photo"
        assert timeline[1].startswith("Ahoy!")

    async def test_its_cost_is_its_own_row_beside_the_reply(
        self, database: Database, timeline: list[str]
    ) -> None:
        context = make_context(DrawingChain(), database)

        await chat_handler.respond(make_update(context.bot), context)

        recorded = {(row.kind, row.model): row.cost for row in await rows(database)}
        assert recorded == {
            ("image", "draw/model"): pytest.approx(0.0357),
            ("reply", "tools/primary"): pytest.approx(0.002),
        }

    async def test_history_keeps_a_note_never_the_picture(
        self, database: Database, timeline: list[str]
    ) -> None:
        context = make_context(DrawingChain(), database)

        await chat_handler.respond(make_update(context.bot), context)

        question, answered = await stored(database)
        assert question.content.endswith("draw me a cat")
        assert answered.content == f"{SENT_MARKER} {PROMPT}]\n\nAhoy!"

    async def test_a_turn_with_no_picture_is_stored_as_ever(
        self, database: Database, timeline: list[str]
    ) -> None:
        context = make_context(DrawingChain(draws=False), database)

        await chat_handler.respond(make_update(context.bot), context)

        assert timeline == [timeline[0]] and timeline[0].startswith("Ahoy!")
        assert (await stored(database))[-1].content == "Ahoy!"
        assert [row.kind for row in await rows(database)] == ["reply"]

    async def test_a_picture_telegram_refuses_fails_the_turn_but_is_still_counted(
        self, database: Database, timeline: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Billed whatever happens next, so it counts; no answer about it is kept."""

        async def refuse(self: Message, photo: Any, **kwargs: Any) -> Message:
            raise BadRequest("Photo_invalid_dimensions")

        monkeypatch.setattr(Message, "reply_photo", refuse)
        context = make_context(DrawingChain(), database)

        await chat_handler.respond(make_update(context.bot), context)

        assert timeline == [chat_handler.FAILED]
        assert await stored(database) == []
        assert [row.kind for row in await rows(database)] == ["image"]


class TestWhenAPictureMayBeMade:
    async def test_offered_with_nothing_withheld(
        self, database: Database, timeline: list[str]
    ) -> None:
        chain = DrawingChain()
        context = make_context(chain, database)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.record["images"] == [None]
        assert chain.record["search"], "search is still offered beside pictures"

    async def test_past_the_days_cap_it_is_withheld(
        self, database: Database, timeline: list[str]
    ) -> None:
        await drew(database, 3)
        chain = DrawingChain(draws=False)
        context = make_context(chain, database, cap=3)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.record["images"] == ["limit"]

    async def test_yesterdays_pictures_do_not_count(
        self, database: Database, timeline: list[str]
    ) -> None:
        await drew(database, 3, when=dt.datetime.now(tz=dt.UTC) - dt.timedelta(days=1, hours=1))
        chain = DrawingChain(draws=False)
        context = make_context(chain, database, cap=3)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.record["images"] == [None]

    async def test_past_the_budget_it_is_withheld_and_search_is_not_offered(
        self, database: Database, timeline: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def free_only(chain: list[str], catalogue: Any) -> tuple[list[str], str]:
            return ["free/one"], "test"

        monkeypatch.setattr(chat_handler, "free_entries", free_only)
        await spend(database, 60.0)
        chain = DrawingChain(draws=False)
        context = make_context(chain, database, budget_usd=60.0)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.record["images"] == ["budget"]
        assert chain.record["search"] == []

    async def test_with_no_image_model_nothing_is_offered(
        self, database: Database, timeline: list[str]
    ) -> None:
        chain = DrawingChain(draws=False)
        context = make_context(chain, database, images=None)

        await chat_handler.respond(make_update(context.bot), context)

        assert chain.record["images"] == []

    async def test_a_retry_is_offered_pictures_like_the_turn_it_redoes(
        self, database: Database, timeline: list[str]
    ) -> None:
        async with database.session() as db:
            await history.append(db, chat_id=7, role="user", content="T: draw me a cat")
            await history.append(
                db, chat_id=7, role="assistant", content="Ahoy!", model="tools/primary"
            )
        chain = DrawingChain(draws=False)
        context = make_context(chain, database)

        await chat_handler.retry(make_update(context.bot, "/retry"), context)

        assert chain.record["images"] == [None]

    async def test_a_retry_that_draws_nothing_keeps_the_picture_note(
        self, database: Database, timeline: list[str]
    ) -> None:
        """The first answer's picture is still on screen, so history must still say so."""
        note = f"{SENT_MARKER} a cat in a hat]"
        async with database.session() as db:
            await history.append(db, chat_id=7, role="user", content="T: draw me a cat")
            await history.append(
                db, chat_id=7, role="assistant", content=f"{note}\n\nAhoy!", model="other/model"
            )
        context = make_context(DrawingChain(draws=False), database)

        await chat_handler.retry(make_update(context.bot, "/retry"), context)

        assert (await stored(database))[-1].content == f"{note}\n\nAhoy!"

    async def test_a_retry_that_draws_again_notes_only_the_new_picture(
        self, database: Database, timeline: list[str]
    ) -> None:
        async with database.session() as db:
            await history.append(db, chat_id=7, role="user", content="T: draw me a cat")
            await history.append(
                db,
                chat_id=7,
                role="assistant",
                content=f"{SENT_MARKER} an old cat]\n\nAhoy!",
                model="other/model",
            )
        context = make_context(DrawingChain(), database)

        await chat_handler.retry(make_update(context.bot, "/retry"), context)

        assert (await stored(database))[-1].content == f"{SENT_MARKER} {PROMPT}]\n\nAhoy!"

    def test_a_redo_of_an_answer_with_no_picture_stores_just_the_new_one(self) -> None:
        generated = chat_handler._Generated(  # noqa: SLF001
            answer="New.", served_by="m", tokens=None, citations=()
        )
        assert chat_handler.redone_content("Old.", generated) == "New."


class TestChangingThePictureByReplyingToIt:
    @pytest.fixture(autouse=True)
    def _downloads(self, monkeypatch: pytest.MonkeyPatch) -> list[Message]:
        read: list[Message] = []

        async def fake_read(message: Message, attachment: Any) -> Extracted:
            read.append(message)
            return Extracted(image_data_url="data:image/jpeg;base64,AAA")

        monkeypatch.setattr(chat_handler, "_read_attachment", fake_read)
        return read

    @staticmethod
    def _found(replying_to: Message | None) -> Message | None:
        message = make_update(MagicMock(), "purple", replying_to=replying_to).message
        assert message is not None
        found = chat_handler.replied_file(message)
        return None if found is None else found[0]

    def test_any_file_it_can_read_counts_whoever_posted_it(self) -> None:
        """Someone else's photo since 2026-11-23, and any other file since 2026-12-16."""
        own, theirs = bot_picture(), bot_picture(author_id=9)
        as_file, pdf = sent_file("cat.png", "image/png"), sent_file("plan.pdf", "application/pdf")

        assert self._found(own) is own
        assert self._found(theirs) is theirs
        assert self._found(as_file) is as_file
        assert self._found(pdf) is pdf
        assert self._found(sent_file("song.mp3", "audio/mpeg")) is None
        assert self._found(None) is None

    async def test_the_bots_picture_rides_on_the_turn(
        self, database: Database, timeline: list[str], _downloads: list[Message]
    ) -> None:
        chain = DrawingChain()
        context = make_context(chain, database)
        picture = bot_picture()

        await chat_handler.respond(
            make_update(context.bot, "make it purple", replying_to=picture), context
        )

        assert _downloads == [picture]
        content = chain.record["payloads"][-1][-1]["content"]
        assert isinstance(content, list)
        assert {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}} in content

    @pytest.mark.parametrize(
        "replied",
        [bot_picture(9), sent_file("cat.png", "image/png", author_id=9)],
        ids=["photo", "image file"],
    )
    async def test_someone_elses_image_rides_on_the_turn(
        self,
        database: Database,
        timeline: list[str],
        _downloads: list[Message],
        replied: Message,
    ) -> None:
        """Until 2026-11-23 it was never downloaded, and the model could not see it."""
        chain = DrawingChain(draws=False)
        context = make_context(chain, database)

        await chat_handler.respond(
            make_update(context.bot, "@gptbot what is this", replying_to=replied), context
        )

        assert _downloads == [replied]
        content = chain.record["payloads"][-1][-1]["content"]
        assert isinstance(content, list)
        assert {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}} in content

    async def test_a_replied_pdf_is_read_whoever_posted_it(
        self, database: Database, timeline: list[str], _downloads: list[Message]
    ) -> None:
        context = make_context(DrawingChain(draws=False), database)
        plan = sent_file("plan.pdf", "application/pdf", author_id=9)

        await chat_handler.respond(
            make_update(context.bot, "@gptbot what is this", replying_to=plan), context
        )

        assert _downloads == [plan]


class TestTheWiring:
    def test_off_unless_a_model_is_named(self) -> None:
        from gptbot import bot
        from gptbot.handlers import chat as chat_handler
        from tests.unit.test_bot_wiring import make_settings

        app = bot.build(make_settings())

        assert app.bot_data[chat_handler.IMAGES_KEY] is None

    def test_the_model_and_the_cap_come_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Set as real variables: a keyword argument skips the source that parses them."""
        from gptbot import bot
        from gptbot.handlers import chat as chat_handler
        from tests.unit.test_bot_wiring import make_settings

        monkeypatch.setenv("LLM_IMAGE_MODEL", " draw/model ")
        monkeypatch.setenv("LLM_IMAGE_DAILY_CAP", "4")
        app = bot.build(make_settings())

        assert app.bot_data[chat_handler.IMAGES_KEY] == DRAWING
        assert app.bot_data[chat_handler.IMAGE_CAP_KEY] == 4

    def test_pictures_alone_still_keep_the_tool_listing_fresh(self) -> None:
        """Which models can call functions decides who is offered pictures too."""
        from gptbot import bot
        from tests.unit.test_bot_wiring import make_settings

        app = bot.build(make_settings(llm_web_search=False, llm_image_model="draw/model"))

        assert app.job_queue is not None
        assert any("tool_models" in (job.name or "") for job in app.job_queue.jobs())

    def test_a_negative_cap_refuses_to_start(self) -> None:
        from tests.unit.test_bot_wiring import make_settings

        with pytest.raises(ValueError):
            make_settings(llm_image_daily_cap=-1)


class TestTheSystemPrompt:
    def test_it_says_how_pictures_work_and_never_to_fake_one(self) -> None:
        from gptbot.chat.persona import SYSTEM_PROMPT

        flat = " ".join(SYSTEM_PROMPT.split())
        assert "generate_image" in flat
        assert "never describe a picture or a file as sent unless you made it" in flat
        # The note history keeps for a reply that was only a file is covered too.
        assert "one saying a file was sent marks a file you made" in flat


class TestHelp:
    def test_it_offers_pictures_with_the_days_cap_while_they_are_on(self) -> None:
        from gptbot.handlers import commands

        text = commands.help_text({chat_handler.IMAGES_KEY: DRAWING, chat_handler.IMAGE_CAP_KEY: 7})

        assert "Ask for a picture" in text
        assert "7 a day" in text

    def test_it_never_offers_them_while_they_are_off(self) -> None:
        from gptbot.handlers import commands

        text = commands.help_text({chat_handler.IMAGES_KEY: None})

        assert "picture" not in text.lower()
        assert "{" not in text
