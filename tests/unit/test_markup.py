"""Marking up a photo (Phase 49, PROJECT_PLAN.md 5.36, MARK_PHOTOS)."""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image
from sqlalchemy import select
from telegram import Chat, Message, PhotoSize, Update, User

from gptbot import bot as bot_module
from gptbot.core import markup as drawing
from gptbot.db import history
from gptbot.db.models import UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands
from gptbot.llm import markup
from gptbot.llm.claude import carries_server_tools
from gptbot.llm.client import Completion
from gptbot.llm.image import ImageReady
from gptbot.llm.markup import MARK_TOOL, MARK_TOOL_NAME, Mark
from gptbot.llm.search import SEARCH_TOOL, ToolCall, WebSearch
from gptbot.llm.stream import ContentDelta, StreamFinished
from tests.unit import test_bot_wiring as wiring
from tests.unit.test_claude_chain import FakeClaude, answer, finished, make_chain
from tests.unit.test_claude_pins import OPUS

CAPTION = "That's the one."
RED = (235, 30, 45)


def photo(width: int = 400, height: int = 300, **save: Any) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), (90, 120, 90)).save(out, **{"format": "PNG", **save})
    return out.getvalue()


def url_of(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def turn(*urls: str, labels: tuple[int, ...] = ()) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"type": "text", "text": "Pat (id 3): circle the mug"}]
    for place, url in enumerate(urls):
        if labels:
            parts.append({"type": "text", "text": f"Photo {labels[place]}:"})
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return [{"role": "system", "content": "s"}, {"role": "user", "content": parts}]


def call(**arguments: Any) -> ToolCall:
    given = {"marks": [{"shape": "circle", "box": [100, 100, 160, 150]}], "caption": CAPTION}
    return ToolCall(id="c", name=MARK_TOOL_NAME, arguments=json.dumps({**given, **arguments}))


def asking(one: ToolCall | None = None) -> Completion:
    return Completion(
        text="",
        model=OPUS,
        provider="anthropic",
        finish_reason="tool_calls",
        prompt_tokens=10,
        completion_tokens=5,
        reasoning_tokens=0,
        cached_tokens=0,
        tool_calls=(one or call(),),
        cost=0.01,
    )


def opened(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def is_red(pixel: Any) -> bool:
    return bool(pixel[0] > 190 and pixel[1] < 90 and pixel[2] < 100)


def same(width: int, height: int) -> tuple[int, int]:
    return width, height


class TestReadingTheCall:
    def test_what_cannot_be_read_is_left_out(self) -> None:
        marks = [
            {"shape": "circle", "box": [5, 6, 1, 2], "text": " a\nmug ", "color": "blue"},
            {"shape": "star", "box": [0, 0, 1, 1], "color": "pink"},
            {"shape": "box", "box": [1, 2, 3]},
            {"shape": "box", "box": [1, 2, 3, "4"]},
            {"shape": "box", "box": [1, 2, 3, float("inf")]},
            "box",
        ]
        read = markup.mark_request([call(marks=marks, photo=2)])
        assert read is not None and read.photo == 2 and read.caption == CAPTION
        assert read.marks == (
            Mark("circle", (1, 2, 5, 6), "a mug", "blue"),
            Mark("box", (0, 0, 1, 1), "", "red"),
        )

    @pytest.mark.parametrize("arguments", ["", "not json", "[]", '{"marks": 3}'])
    def test_a_malformed_call_marks_nothing(self, arguments: str) -> None:
        read = markup.mark_request([ToolCall(id="c", name=MARK_TOOL_NAME, arguments=arguments)])
        assert read is not None and read.marks == () and read.caption == ""

    def test_no_call_is_none(self) -> None:
        assert markup.mark_request([ToolCall(id="c", name="web_search", arguments="{}")]) is None

    def test_an_albums_photos_go_by_their_labels(self) -> None:
        """A replied photo is sent first and keeps its number."""
        one, two = url_of(photo(10, 10)), url_of(photo(20, 20))
        assert markup.photos_in(turn(two, one, labels=(2, 1))) == {2: two, 1: one}
        assert markup.photos_in(turn(one)) == {1: one}
        assert markup.photos_in([{"role": "user", "content": "words"}]) == {}

    @pytest.mark.parametrize(
        ("size", "model", "seen"),
        [
            # Anthropic's own examples.
            ((1920, 1080), "anthropic:claude-opus-5-5", (1920, 1080)),
            ((3840, 2160), "anthropic:claude-opus-5-5", (2576, 1449)),
            ((1920, 1080), "anthropic:claude-haiku-4-5-20251001", (1456, 819)),
            ((1075, 1520), "anthropic:claude-opus-4-6", (924, 1307)),
            ((1080, 1920), "anthropic:claude-opus-4-5-20251101", (819, 1456)),
        ],
    )
    def test_the_size_a_model_saw(
        self, size: tuple[int, int], model: str, seen: tuple[int, int]
    ) -> None:
        assert markup.seen_size(*size, model) == seen


class TestDrawing:
    def test_round_the_thing_and_not_over_it(self) -> None:
        out = opened(drawing.mark_up(photo(), [Mark("box", (100, 100, 160, 150))], same))
        assert out.size == (400, 300)
        assert is_red(out.getpixel((130, 94))) or is_red(out.getpixel((130, 93)))
        assert not is_red(out.getpixel((130, 125)))

    def test_boxes_are_measured_in_the_size_the_model_saw(self) -> None:
        half = drawing.mark_up(
            photo(), [Mark("box", (50, 50, 80, 75))], lambda w, h: (w // 2, h // 2)
        )
        whole = drawing.mark_up(photo(), [Mark("box", (100, 100, 160, 150))], same)
        assert half == whole

    def test_the_way_up_the_model_saw_it(self) -> None:
        exif = Image.Exif()
        exif[0x0112] = 6  # Turned a quarter, which only the tag says.
        turned = photo(400, 300, format="JPEG", exif=exif)
        assert opened(drawing.mark_up(turned, [], same)).size == (300, 400)

    def test_an_arrow_starts_clear_of_the_other_marks(self) -> None:
        """One started inside the dish next to it, and read as pointing out of that."""
        target, dish = (180, 60, 220, 90), (160, 110, 400, 300)
        out = opened(drawing.mark_up(photo(), [Mark("arrow", target), Mark("label", dish)], same))
        red = [
            (x, y)
            for x in range(out.width)
            for y in range(out.height)
            if is_red(out.getpixel((x, y)))
        ]
        assert red and not any(x > 165 and y > 115 for x, y in red)

    @pytest.mark.parametrize("shape", markup.SHAPES)
    @pytest.mark.parametrize(
        "box", [(-50, -50, 900, 900), (399, 299, 399, 299), (0, 0, 0, 0), (500, 400, 600, 500)]
    )
    def test_nothing_the_model_says_is_undrawable(self, shape: str, box: Any) -> None:
        mark = Mark(shape, box, "a label far too long to fit across it", "white")
        assert drawing.mark_up(photo(40, 30), [mark, mark], same)

    def test_words_do_not_sit_on_one_another(self) -> None:
        taken = [
            drawing._label(  # noqa: SLF001
                drawing.ImageDraw.Draw(Image.new("RGB", (400, 300))),
                "mug",
                (150, 120, 200, 160),
                None,
                [],
                (400, 300),
                drawing.ImageFont.load_default(14),
                3,
                RED,
            )
        ]
        second = drawing._label(  # noqa: SLF001
            drawing.ImageDraw.Draw(Image.new("RGB", (400, 300))),
            "cup",
            (150, 120, 200, 160),
            None,
            taken,
            (400, 300),
            drawing.ImageFont.load_default(14),
            3,
            RED,
        )
        assert not drawing._overlap(taken[0], second)  # noqa: SLF001

    def test_letters_the_font_lacks_are_left_out(self) -> None:
        assert drawing._drawable("caf\u00e9 \U0001f600") == "caf\u00e9"  # noqa: SLF001

    @pytest.mark.parametrize("data", [b"", b"not a picture", photo()[:60]])
    def test_what_is_not_a_picture_is_refused(self, data: bytes) -> None:
        with pytest.raises(drawing.MarkError):
            drawing.mark_up(data, [], same)

    def test_another_format_is_not_opened(self) -> None:
        with pytest.raises(drawing.MarkError):
            drawing.mark_up(photo(format="BMP"), [], same)

    def test_one_too_large_is_refused_before_it_is_decoded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(drawing, "MAX_PIXELS", 100)
        with pytest.raises(drawing.MarkError):
            drawing.mark_up(photo(), [], same)


class TestTheTurn:
    def test_it_never_brings_claudes_server_tools(self) -> None:
        assert not carries_server_tools([MARK_TOOL_NAME])

    async def test_offered_last_and_to_claude_alone(self) -> None:
        claude = FakeClaude(answer())
        chain = make_chain(claude).with_search(WebSearch(), frozenset({"p/one"})).with_marks()
        await chain.complete(turn())
        assert claude.calls[0]["tools"] == [SEARCH_TOOL, MARK_TOOL]
        assert chain._tools_for(["p/one"], active=True) == [SEARCH_TOOL]  # noqa: SLF001

    async def test_the_photo_goes_back_with_the_words_it_came_with(self) -> None:
        """One request: the call carries the reply."""
        claude = FakeClaude(asking())
        done = await make_chain(claude).with_marks().complete(turn(url_of(photo())))

        assert len(claude.calls) == 1
        assert done.text == CAPTION and done.tool_calls == () and done.finish_reason == "stop"
        assert done.image is not None and done.image.marked and done.image.cost is None
        assert opened(done.image.data).size == (400, 300)

    async def test_streamed_the_photo_comes_first(self) -> None:
        last = StreamFinished(
            model=OPUS,
            provider="anthropic",
            finish_reason="tool_calls",
            usage={"prompt_tokens": 10, "completion_tokens": 5},
            tool_calls=(call(),),
        )
        claude = FakeClaude([ContentDelta("Sure."), last])
        chain = make_chain(claude).with_marks()

        events = [event async for event in chain.stream(turn(url_of(photo())))]

        assert [type(event) for event in events] == [
            ContentDelta,
            ImageReady,
            ContentDelta,
            ContentDelta,
            StreamFinished,
        ]
        assert events[3] == ContentDelta(CAPTION)
        assert events[4].tool_calls == () and events[4].usage == last.usage

    @pytest.mark.parametrize(
        ("one", "urls"),
        [
            (call(), []),
            (call(), [url_of(b"nothing")]),
            (call(marks=[]), [url_of(photo())]),
            (call(photo=7), [url_of(photo()), url_of(photo())]),
        ],
    )
    async def test_a_photo_that_cannot_be_marked_is_answered_in_words(
        self, one: ToolCall, urls: list[str]
    ) -> None:
        claude = FakeClaude(asking(one), answer("I couldn't mark it."))
        done = await make_chain(claude).with_marks().complete(turn(*urls))

        assert done.image is None and done.text == "I couldn't mark it."
        assert markup.failed_block() in str(claude.calls[1]["messages"])
        # The same tools, all taken back, so the answer reads the cache.
        assert claude.calls[1]["tools"] == [MARK_TOOL] and claude.calls[1]["withdraw"] is True

    async def test_with_no_words_of_its_own_it_is_asked_for_some(self) -> None:
        claude = FakeClaude(asking(call(caption="")), answer("There."))
        done = await make_chain(claude).with_marks().complete(turn(url_of(photo())))
        assert done.image is not None and done.text == "There."
        assert markup.sent_block() in str(claude.calls[1]["messages"])

    async def test_streamed_a_finished_answer_is_unchanged(self) -> None:
        claude = FakeClaude([ContentDelta("Hi."), finished()])
        events = [e async for e in make_chain(claude).with_marks().stream(turn())]
        assert events[0] == ContentDelta("Hi.")


class TestInTheChat:
    @pytest.mark.parametrize("replying", [False, True])
    async def test_a_photo_sent_or_replied_to_comes_back_marked(
        self, database: Database, monkeypatch: pytest.MonkeyPatch, replying: bool
    ) -> None:
        """Through the handler, the download and the switch, with no image model set."""
        from tests.unit.test_image_handler import make_context

        sent: list[bytes] = []

        async def reply_photo(message: Any, data: bytes, **kwargs: Any) -> None:
            sent.append(data)

        async def reply_text(self: Any, text: str, **kwargs: Any) -> Any:
            return self

        monkeypatch.setattr(chat_handler, "reply_photo", reply_photo)
        monkeypatch.setattr("telegram.Message.reply_text", reply_text)
        last = StreamFinished(
            model=OPUS,
            provider="anthropic",
            finish_reason="tool_calls",
            usage={"prompt_tokens": 10, "completion_tokens": 5},
            tool_calls=(call(),),
        )
        claude = FakeClaude([last])
        context = make_context(make_chain(claude, chain=[OPUS]), database, images=None)
        context.application.bot_data[chat_handler.VISION_KEY] = [OPUS]
        context.application.bot_data[chat_handler.MARKS_KEY] = True
        downloaded = MagicMock(file_size=100)
        downloaded.download_as_bytearray = AsyncMock(return_value=bytearray(photo()))
        context.bot.get_file = AsyncMock(return_value=downloaded)

        sizes = (PhotoSize(file_id="f", file_unique_id="u", width=400, height=300, file_size=64),)
        chat = Chat(id=7, type=Chat.PRIVATE)
        now = dt.datetime.now(tz=dt.UTC)
        asker = User(id=7, first_name="T", is_bot=False)
        other = User(id=9, first_name="O", is_bot=False)
        holder = Message(message_id=900, date=now, chat=chat, from_user=other, photo=sizes)
        message = Message(
            message_id=901,
            date=now,
            chat=chat,
            from_user=asker,
            **(
                {"text": "circle the mug", "reply_to_message": holder}
                if replying
                else {"caption": "circle the mug", "photo": sizes}
            ),
        )
        for one in (holder, message):
            one.set_bot(context.bot)

        await chat_handler.respond(Update(update_id=1, message=message), context)

        assert MARK_TOOL in claude.calls[0]["tools"]
        assert [opened(data).size for data in sent] == [(400, 300)]
        async with database.session() as db:
            rows = await history.recent(db, 7)
            kinds = list((await db.execute(select(UsageRecord.kind))).scalars())
        # Not one of the day's pictures.
        assert kinds == ["reply"]
        assert rows[-1].content == (
            f"[picture sent: the photo with marks drawn on it (circle)]\n\n{CAPTION}"
        )

    def test_help_and_the_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert "circled" not in commands.help_text({})
        assert "circled" in commands.help_text({chat_handler.MARKS_KEY: True})
        assert bot_module.build(wiring.make_settings()).bot_data[chat_handler.MARKS_KEY] is False
        monkeypatch.setenv("MARK_PHOTOS", "true")
        assert bot_module.build(wiring.make_settings()).bot_data[chat_handler.MARKS_KEY] is True
