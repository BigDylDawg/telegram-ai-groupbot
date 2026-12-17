"""Sources beside the claims they support (Phase 50, PROJECT_PLAN.md 5.37)."""

from __future__ import annotations

import datetime as dt
from functools import partial
from typing import Any
from unittest.mock import AsyncMock

import pytest
from telegram import Message

from gptbot import bot as bot_module
from gptbot.chat import maths
from gptbot.core.beside import MAX_HELD, SourceLinks, without_links
from gptbot.core.formatting import footer_links, sources_footer
from gptbot.core.markdown import to_html
from gptbot.core.streaming import StreamRenderer
from gptbot.db import history
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.search import Citation
from gptbot.llm.stream import ContentDelta, StreamFinished
from tests.unit import test_bot_wiring as wiring
from tests.unit.test_claude_chain import FakeClaude, make_chain
from tests.unit.test_claude_pins import OPUS
from tests.unit.test_stream_handler import make_context, make_update

NEWS = Citation("https://www.news.example/a?b=1&c=2", "News")
WIKI = Citation("https://wiki.example/X_(y)", "Wiki")
NEWS_LINK = " ([news.example](https://www.news.example/a?b=1&c=2))"
WIKI_LINK = " ([wiki.example](https://wiki.example/X_%28y%29))"


def run(*fragments: tuple[str, tuple[Citation, ...]]) -> str:
    links = SourceLinks()
    pieces = [piece for text, cites in fragments for piece in links.feed(text, cites)]
    return "".join(text for text, _ in [*pieces, *links.flush()])


class TestWhereTheLinkGoes:
    def test_after_the_claim_and_before_the_full_stop(self) -> None:
        assert run(("It ", ()), ("won", (NEWS,)), (" again.", (NEWS,)), (" Nice.", ())) == (
            f"It won again{NEWS_LINK}. Nice."
        )

    def test_passages_in_a_row_from_one_page_share_a_link(self) -> None:
        assert run(("One", (NEWS,)), (", and ", ()), ("two", (NEWS,)), (".", ())) == (
            f"One, and two{NEWS_LINK}."
        )

    def test_a_change_of_page_is_two_links(self) -> None:
        assert run(("One", (NEWS,)), (", ", ()), ("two.", (WIKI,))) == (
            f"One{NEWS_LINK}, two{WIKI_LINK}."
        )

    def test_each_line_has_its_own(self) -> None:
        assert run(("- One", (NEWS,)), ("\n- ", ()), ("two", (NEWS,))) == (
            f"- One{NEWS_LINK}\n- two{NEWS_LINK}"
        )
        assert run(("One.\n\n", (NEWS,)), ("Two.", (NEWS,))) == (
            f"One{NEWS_LINK}.\n\nTwo{NEWS_LINK}."
        )

    def test_it_does_not_wait_long_for_the_next_one(self) -> None:
        links = SourceLinks()
        links.feed("One", (NEWS,))
        assert links.feed(" two", ()) == []
        assert links.feed("x" * MAX_HELD, ())[0] == (NEWS_LINK, True)

    def test_two_pages_for_one_claim(self) -> None:
        both = run(("One", (NEWS, WIKI)), (".", ()))
        assert both == f"One{NEWS_LINK[:-1]}, {WIKI_LINK[2:]}."

    def test_never_inside_code(self) -> None:
        links = SourceLinks()
        shown = [*links.feed("```\nx = 1", (NEWS,)), *links.flush()]
        assert "".join(text for text, _ in shown) == "```\nx = 1"
        assert sources_footer([NEWS], links.shown) == sources_footer([NEWS])

    def test_a_reply_with_no_sources_is_untouched(self) -> None:
        links = SourceLinks()
        assert links.feed("Hi. ", ()) == [("Hi. ", False)] and links.flush() == []


class TestTheLinks:
    def test_they_convert_to_html_even_in_bold(self) -> None:
        text = run(("**It won", (NEWS, WIKI)), ("** again_now", ()))
        assert to_html(text) == (
            '<b>It won (<a href="https://www.news.example/a?b=1&amp;c=2">news.example</a>, '
            '<a href="https://wiki.example/X_%28y%29">wiki.example</a>)</b> again_now'
        )

    def test_a_dollar_in_an_address_opens_no_formula(self) -> None:
        odd = Citation("https://shop.example/$5/a$", "Shop")
        text = run(("It costs $5", (odd,)), (".", ()))
        assert "%245/a%24" in text and maths.convert(text).formulas == 0

    def test_the_footer_lists_only_what_is_left(self) -> None:
        shown = set(footer_links([NEWS]).values())
        assert sources_footer([NEWS], shown) == ""
        assert "wiki.example" in sources_footer([NEWS, WIKI], shown)
        assert "news.example" not in sources_footer([NEWS, WIKI], shown)

    def test_out_again_for_history(self) -> None:
        assert without_links("One (x) two (y)", [(3, 7), (11, 15)]) == "One two"
        assert without_links("One", [(3, 7)]) == "One"


def final(*citations: Citation, finish_reason: str = "stop") -> StreamFinished:
    return StreamFinished(
        model=OPUS,
        provider="anthropic",
        finish_reason=finish_reason,
        usage={"prompt_tokens": 10, "completion_tokens": 5},
        citations=citations,
    )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    texts: list[str] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        texts.append(text)
        return Message(message_id=99, date=dt.datetime.now(tz=dt.UTC), chat=self.chat)

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return texts


async def ask(database: Database, script: list[Any], *, beside: bool = True) -> tuple[str, str]:
    """The last thing on screen, and what was stored."""
    context = make_context(make_chain(FakeClaude(script), chain=[OPUS]), database)
    context.application.bot_data[chat_handler.BESIDE_KEY] = beside
    await chat_handler.respond(make_update(context.bot, "who won?"), context)
    async with database.session() as db:
        rows = await history.recent(db, 7)
    edits = context.bot.edit_message_text.await_args_list
    return (edits[-1].args[0] if edits else "", rows[-1].content)


class TestInTheChat:
    SCRIPT = (
        ContentDelta("Well, "),
        ContentDelta("it won", sources=(NEWS,)),
        ContentDelta(". Nice."),
    )

    async def test_shown_beside_and_never_stored(self, database: Database, sent: list[str]) -> None:
        screen, stored = await ask(database, [*self.SCRIPT, final(NEWS)])
        shown = screen or sent[-1]
        assert (
            'it won (<a href="https://www.news.example/a?b=1&amp;c=2">news.example</a>).' in shown
        )
        assert "Sources:" not in shown
        assert stored == "Well, it won. Nice."

    async def test_off_it_is_the_footer(self, database: Database, sent: list[str]) -> None:
        screen, stored = await ask(database, [*self.SCRIPT, final(NEWS)], beside=False)
        shown = screen or sent[-1]
        assert "it won. Nice." in shown and "Sources: <a" in shown
        assert stored == "Well, it won. Nice."

    async def test_a_claim_at_the_very_end(self, database: Database, sent: list[str]) -> None:
        screen, stored = await ask(
            database, [ContentDelta("It won.", sources=(NEWS,)), final(NEWS, WIKI)]
        )
        shown = screen or sent[-1]
        assert "</a>)." in shown and "Sources: <a" in shown and "wiki.example" in shown
        assert stored == "It won."

    async def test_another_model_taking_over_leaves_no_half_link(
        self, database: Database, sent: list[str]
    ) -> None:
        screen, stored = await ask(
            database,
            [
                ContentDelta("It won.", sources=(NEWS,)),
                ContentDelta(" And then the cr"),
                ContentDelta("Sorry, that is all.", takes_over=True),
                final(NEWS),
            ],
        )
        shown = screen or sent[-1]
        assert "</a>).\n\nSorry" in shown
        assert stored == "It won.\n\nSorry, that is all."

    async def test_no_card_until_the_reply_is_whole(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A link is in the text from early on, and Telegram previews the first it sees."""
        options: list[Any] = []

        unpaced = partial(StreamRenderer, min_interval=0)
        monkeypatch.setattr(chat_handler, "StreamRenderer", unpaced)

        async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
            options.append((text, kwargs["link_preview_options"]))
            return Message(message_id=99, date=dt.datetime.now(tz=dt.UTC), chat=self.chat)

        monkeypatch.setattr(Message, "reply_text", reply_text)
        script = [
            ContentDelta("It won", sources=(NEWS,)),
            ContentDelta(".\n\n" + "And so on. " * 30),
            ContentDelta("Done."),
            final(NEWS),
        ]
        context = make_context(make_chain(FakeClaude(script), chain=[OPUS]), database)
        context.application.bot_data[chat_handler.BESIDE_KEY] = True
        context.bot.edit_message_text = AsyncMock(
            side_effect=lambda text, **kwargs: options.append(
                (text, kwargs["link_preview_options"])
            )
        )

        await chat_handler.respond(make_update(context.bot, "who won?"), context)

        assert any("<a href" in text for text, _ in options[:-1]), options
        assert all(card.is_disabled for _, card in options[:-1])
        assert options[-1][1].url == NEWS.url and options[-1][1].prefer_small_media

    def test_the_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert bot_module.build(wiring.make_settings()).bot_data[chat_handler.BESIDE_KEY] is False
        monkeypatch.setenv("SOURCES_BESIDE", "true")
        assert bot_module.build(wiring.make_settings()).bot_data[chat_handler.BESIDE_KEY] is True
