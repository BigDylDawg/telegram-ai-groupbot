"""Replies carrying maths as Telegram rich messages (Phase 39, PROJECT_PLAN.md 5.24)."""

from __future__ import annotations

import json
import warnings
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Message
from telegram.error import BadRequest

from gptbot import bot as bot_module
from gptbot.chat import maths
from gptbot.core import rich
from gptbot.core.formatting import model_tag
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.stream import ContentDelta, StreamFinished
from tests.unit import test_bot_wiring as wiring
from tests.unit.test_search_handler import SearchingChain, make_context, make_update

MATHS = "The area is $A = \\pi r^2$, for a price of $5 to $10."
JAGEX = (
    "* $V$ = value of a day (~$0.40–$0.46 at standard $12.49–$13.99/mo)\n"
    "* At 35% ($336,000$ redeemed): **$127,680** in deferred revenue.\n\n"
    "$$\\text{Cost}_B = N_e \\times r \\times V$$"
)


class TestFindingTheMaths:
    @pytest.mark.parametrize(
        ("text", "formulas", "markdown"),
        [
            ("costs $5 and then $10 later", 0, "costs \\$5 and then \\$10 later"),
            ("~$0.40–$0.46 at $12.49–$13.99/mo", 0, "~\\$0.40–\\$0.46 at \\$12.49–\\$13.99/mo"),
            ("**$127,680** vs **$456,000**", 0, "**\\$127,680** vs **\\$456,000**"),
            ("$ x $ spaced", 0, "\\$ x \\$ spaced"),
            ("$V$ and $N_e$", 2, "$V$ and $N_e$"),
            ("$$E = mc^2$$", 1, "$$E = mc^2$$"),
            ("\\[a^2+b^2=c^2\\] and \\(x\\)", 2, "$$a^2+b^2=c^2$$ and $x$"),
            ("already \\$5, and $x^2$", 1, "already \\$5, and $x^2$"),
            ("($336,000$ redeemed)", 1, "($336,000$ redeemed)"),
        ],
    )
    def test_maths_kept_and_every_price_escaped(
        self, text: str, formulas: int, markdown: str
    ) -> None:
        converted = maths.convert(text)
        assert (converted.formulas, converted.markdown) == (formulas, markdown)

    def test_code_is_never_touched(self) -> None:
        text = "inline `$x$ and $5` and\n```\n$$y$$ costs $3\n```\nafter"
        assert maths.convert(text) == maths.Converted(markdown=text, formulas=0)

    def test_the_answer_that_broke_the_probe(self) -> None:
        """2026-11-30: Telegram read `$0.40–$0.46` as a formula. Code decides now."""
        converted = maths.convert(JAGEX)
        assert "\\$0.40–\\$0.46" in converted.markdown
        assert "\\$12.49–\\$13.99" in converted.markdown
        assert "**\\$127,680**" in converted.markdown
        assert converted.formulas == 3

    def test_prices_alone_are_no_maths(self) -> None:
        assert not maths.has_maths("It was $5, then $10, then $12.49–$13.99.")
        assert maths.has_maths(MATHS)


class TestTheMessage:
    def test_none_without_maths(self) -> None:
        assert chat_handler._rich_markdown("costs $5", "", "") is None  # noqa: SLF001

    def test_footers_are_appended_unescaped(self) -> None:
        footer = "\n\nSources: [site](https://example.com/a$b)"
        upgraded = chat_handler._rich_markdown(MATHS, footer, model_tag("m/one"))  # noqa: SLF001
        assert upgraded is not None
        assert upgraded.markdown.endswith(footer + model_tag("m/one"))
        assert "\\$5" in upgraded.markdown

    def test_too_long_for_one_rich_message(self) -> None:
        long = MATHS + "x" * rich.MAX_RICH_CHARS
        assert chat_handler._rich_markdown(long, "", "") is None  # noqa: SLF001


def a_message(api: AsyncMock) -> Message:
    message = MagicMock(spec=Message)
    message.chat_id = 7
    message.message_id = 41
    message.is_topic_message = False
    message.message_thread_id = None
    message.get_bot.return_value = MagicMock(do_api_request=api)
    return message


class TestTheCalls:
    async def test_a_reply_is_sent_rich(self) -> None:
        api = AsyncMock(return_value={"message_id": 99})

        sent = await rich.reply_rich(a_message(api), "$x$")

        assert sent == 99
        method = api.await_args.args[0]
        kwargs = api.await_args.kwargs["api_kwargs"]
        assert method == "sendRichMessage"
        assert json.loads(kwargs["rich_message"]) == {"markdown": "$x$"}
        assert json.loads(kwargs["reply_parameters"])["message_id"] == 41

    async def test_an_edit_says_nothing_about_calling_it_directly(self) -> None:
        api = AsyncMock()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            await rich.edit_to_rich(MagicMock(do_api_request=api), 7, 12, "$x$")

        assert api.await_args.args[0] == "editMessageText"
        kwargs = api.await_args.kwargs["api_kwargs"]
        assert (kwargs["chat_id"], kwargs["message_id"]) == (7, 12)


class TestTheBufferedSend:
    async def test_maths_goes_out_rich(self, monkeypatch: pytest.MonkeyPatch) -> None:
        html = AsyncMock()
        monkeypatch.setattr(chat_handler, "reply_html", html)
        api = AsyncMock(return_value={"message_id": 99})

        await chat_handler._send_answer(  # noqa: SLF001
            a_message(api), MATHS, "", model_tag("m/one"), fold=False, rich=True
        )

        assert api.await_args.args[0] == "sendRichMessage"
        html.assert_not_awaited()

    async def test_a_refusal_sends_it_the_ordinary_way(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        html = AsyncMock()
        monkeypatch.setattr(chat_handler, "reply_html", html)
        api = AsyncMock(side_effect=BadRequest("Method not found"))

        await chat_handler._send_answer(  # noqa: SLF001
            a_message(api), MATHS, "", "", fold=False, rich=True
        )

        html.assert_awaited_once()
        assert "A = \\pi r^2" in html.await_args.args[2]

    @pytest.mark.parametrize(("answer", "switch"), [("costs $5", True), (MATHS, False)])
    async def test_otherwise_nothing_changes(
        self, monkeypatch: pytest.MonkeyPatch, answer: str, switch: bool
    ) -> None:
        html = AsyncMock()
        monkeypatch.setattr(chat_handler, "reply_html", html)
        api = AsyncMock()

        await chat_handler._send_answer(  # noqa: SLF001
            a_message(api), answer, "", "", fold=False, rich=switch
        )

        api.assert_not_awaited()
        html.assert_awaited_once()


class StreamingChain(SearchingChain):
    """Streams a fixed answer in two fragments."""

    def __init__(self, answer: str) -> None:
        super().__init__()
        self.answer = answer

    def with_changelog(self, reader: Any, tool_capable: frozenset[str]) -> StreamingChain:
        return self

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        half = len(self.answer) // 2
        yield ContentDelta(self.answer[:half])
        yield ContentDelta(self.answer[half:])
        yield StreamFinished(
            model="tools/primary",
            provider="Google",
            finish_reason="stop",
            usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
        )


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    captured: list[str] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        captured.append(text)
        return Message(message_id=500 + len(captured), date=self.date, chat=self.chat, text=text)

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return captured


class TestTheStream:
    async def test_a_finished_answer_with_maths_becomes_rich(
        self, database: Database, shown: list[str]
    ) -> None:
        context = make_context(StreamingChain(MATHS), database)
        context.application.bot_data[chat_handler.RICH_KEY] = True
        context.bot.do_api_request = AsyncMock()

        await chat_handler.respond(make_update(context.bot, "area of a circle?"), context)

        method = context.bot.do_api_request.await_args.args[0]
        kwargs = context.bot.do_api_request.await_args.kwargs["api_kwargs"]
        assert method == "editMessageText"
        assert kwargs["message_id"] == 501
        markdown = json.loads(kwargs["rich_message"])["markdown"]
        assert markdown.startswith("The area is $A = \\pi r^2$, for a price of \\$5 to \\$10.")
        assert "via `tools/primary`" in markdown

    async def test_off_by_default(self, database: Database, shown: list[str]) -> None:
        context = make_context(StreamingChain(MATHS), database)
        context.bot.do_api_request = AsyncMock()

        await chat_handler.respond(make_update(context.bot, "area?"), context)

        context.bot.do_api_request.assert_not_awaited()

    async def test_a_refused_upgrade_leaves_the_streamed_answer(
        self, database: Database, shown: list[str]
    ) -> None:
        context = make_context(StreamingChain(MATHS), database)
        context.application.bot_data[chat_handler.RICH_KEY] = True
        context.bot.do_api_request = AsyncMock(side_effect=BadRequest("message can't be edited"))

        await chat_handler.respond(make_update(context.bot, "area?"), context)

        assert shown and "A = \\pi r^2" in shown[0]

    async def test_an_answer_over_several_messages_is_left_as_it_streamed(
        self, database: Database, shown: list[str]
    ) -> None:
        context = make_context(StreamingChain(MATHS + "\n\n" + "word " * 1500), database)
        context.application.bot_data[chat_handler.RICH_KEY] = True
        context.bot.do_api_request = AsyncMock()

        await chat_handler.respond(make_update(context.bot, "long?"), context)

        assert len(shown) > 1
        context.bot.do_api_request.assert_not_awaited()


def test_the_switch_reads_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RICH_MATH", "true")
    app = bot_module.build(wiring.make_settings())
    assert app.bot_data[chat_handler.RICH_KEY] is True


RICH_ANSWER = {
    "blocks": [
        {"type": "heading", "size": 3, "text": "Costs"},
        {
            "type": "paragraph",
            "text": [
                "The value is ",
                {"type": "mathematical_expression", "expression": "V"},
                ", about ",
                {"type": "bold", "text": "$127,680"},
                ".",
            ],
        },
        {"type": "mathematical_expression", "expression": "\\text{Cost}_B = N_e r V"},
        {
            "type": "list",
            "items": [{"text": "first"}, {"blocks": [{"type": "paragraph", "text": "second"}]}],
        },
        {"type": "table", "cells": [[{"text": "A"}, {"text": "$456,000"}]]},
    ]
}


def replying_to(replied: dict[str, Any], quote: dict[str, Any] | None = None) -> Message:
    """An incoming message, as Telegram sends it, replying to `replied`."""
    from telegram import Update

    message: dict[str, Any] = {
        "message_id": 2,
        "date": 1,
        "chat": {"id": 7, "type": "private"},
        "from": {"id": 7, "is_bot": False, "first_name": "Sam"},
        "text": "explain step 2",
        "reply_to_message": {
            "message_id": 1,
            "date": 1,
            "chat": {"id": 7, "type": "private"},
            "from": {"id": 42, "is_bot": True, "first_name": "Bot"},
            **replied,
        },
    }
    if quote is not None:
        message["quote"] = quote
    update = Update.de_json({"update_id": 1, "message": message}, None)
    assert update is not None and update.message is not None
    return update.message


class TestReadingARichReplyBack:
    def test_the_blocks_come_back_as_text_with_their_formulas(self) -> None:
        replied = replying_to({"rich_message": RICH_ANSWER}).reply_to_message
        assert replied is not None and replied.text is None

        text = rich.rich_text(replied)

        assert text == (
            "Costs\n\nThe value is $V$, about $127,680.\n\n"
            "$$\\text{Cost}_B = N_e r V$$\n\n- first\n- second\n\nA | $456,000"
        )

    def test_a_reply_to_the_bots_rich_answer_keeps_what_it_replies_to(self) -> None:
        """Until 2026-11-30 the quote was dropped: a rich message has no text."""
        quoted = chat_handler.extract_quote(replying_to({"rich_message": RICH_ANSWER}), 42)

        assert quoted is not None and quoted.from_bot
        assert "$$\\text{Cost}_B = N_e r V$$" in quoted.text

    def test_a_highlighted_part_still_wins(self) -> None:
        message = replying_to(
            {"rich_message": RICH_ANSWER}, quote={"text": "The value is", "position": 7}
        )

        quoted = chat_handler.extract_quote(message, 42)

        assert quoted is not None and quoted.partial and quoted.text == "The value is"

    def test_an_ordinary_message_is_not_rich(self) -> None:
        assert rich.rich_text(replying_to({"text": "hi"}).reply_to_message) is None  # type: ignore[arg-type]

    def test_an_empty_or_strange_rich_message_is_nothing(self) -> None:
        for odd in ({"blocks": []}, {"blocks": [{"type": "divider"}]}, {"blocks": "x"}):
            replied = replying_to({"rich_message": odd}).reply_to_message
            assert replied is not None
            assert rich.rich_text(replied) is None
