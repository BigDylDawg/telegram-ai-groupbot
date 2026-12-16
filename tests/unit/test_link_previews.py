"""Phase 40e: a searched answer previews its main source small; every other answer, nothing.

Without options Telegram previews the first link in a message at full size,
which on a searched answer was the first source. These check the wiring
through the handler, streamed and buffered, and the main source itself.
`link_preview` is tested on its own in test_reply.py.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, LinkPreviewOptions, Message, Update, User
from telegram.error import BadRequest

from gptbot.core.formatting import main_source, sources_footer
from gptbot.core.markdown import fold_html, to_html
from gptbot.core.reply import link_preview
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.client import Completion
from gptbot.llm.search import Citation
from gptbot.llm.stream import ContentDelta, StreamFinished

MAIN = "https://apnews.com/article/headline-x?a=1&b=2"
OTHER = "https://reuters.com/world/y"
CITED = (
    Citation(url=MAIN, title="apnews.com", content="Body"),
    Citation(url=OTHER, title="reuters.com", content="Body"),
)
SMALL = LinkPreviewOptions(url=MAIN, prefer_small_media=True)
NONE = LinkPreviewOptions(is_disabled=True)
ANSWER = "The headline is X, and see https://example.com/elsewhere for more."
# Two messages' worth, in paragraphs, so a split never needs a hard cut.
LONG = "\n\n".join(["The Friday train is cheaper and the walk is short. " * 8] * 12)


class Chain:
    """Answers `text`, citing `citations`, buffered or streamed in a few fragments."""

    def __init__(self, text: str = ANSWER, citations: tuple[Citation, ...] = CITED) -> None:
        self.text = text
        self.citations = citations
        self.chain = ["p/primary"]
        self.primary = "p/primary"

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    def restricted_to(self, models: Any) -> Any:
        return self

    async def complete(self, messages: Any) -> Completion:
        return Completion(
            text=self.text,
            model="p/primary",
            provider="Test",
            prompt_tokens=100,
            completion_tokens=10,
            reasoning_tokens=0,
            cached_tokens=0,
            citations=self.citations,
        )

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        step = max(1, len(self.text) // 4)
        for start in range(0, len(self.text), step):
            yield ContentDelta(self.text[start : start + step])
        yield StreamFinished(
            model="p/primary",
            provider="Test",
            finish_reason="stop",
            usage={},
            citations=self.citations,
        )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Every reply_text as (text, link_preview_options), returning a Message to edit."""
    captured: list[tuple[str, Any]] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        captured.append((text, kwargs.get("link_preview_options")))
        return Message(
            message_id=1000 + len(captured),
            date=dt.datetime.now(tz=dt.UTC),
            chat=self.chat,
            text=text,
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return captured


def make_context(database: Database, chain: Chain, *, stream: bool) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.bot.edit_message_text = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: stream,
    }
    return context


def make_update(context: MagicMock) -> Update:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text="what happened today?",
    )
    message.set_bot(context.bot)
    return Update(update_id=1, message=message)


def edits(context: MagicMock) -> list[tuple[str, Any]]:
    return [
        (call.args[0], call.kwargs.get("link_preview_options"))
        for call in context.bot.edit_message_text.await_args_list
    ]


class TestStreamed:
    async def test_a_searched_answer_previews_its_main_source_small_once_it_is_shown(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        """The sources arrive on the final frame, so the card comes with the footer."""
        context = make_context(database, Chain(), stream=True)

        await chat_handler.respond(make_update(context), context)

        assert [options for _, options in sent] == [NONE]
        shown = edits(context)
        assert shown, "the footer goes out on an edit"
        final, options = shown[-1]
        assert "Sources:" in final
        assert options == SMALL
        # Every edit names its options: none is left to Telegram's default.
        assert all(options is not None for _, options in shown)
        assert all(options == NONE for text, options in shown if "Sources:" not in text)

    async def test_an_unsearched_answer_has_no_preview_anywhere(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        """Its own link included: Telegram would otherwise preview it full size."""
        context = make_context(database, Chain(citations=()), stream=True)

        await chat_handler.respond(make_update(context), context)

        assert [options for _, options in sent] == [NONE]
        assert edits(context)
        assert all(options == NONE for _, options in edits(context))

    async def test_a_split_answer_previews_only_on_the_message_with_the_sources(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        context = make_context(database, Chain(LONG), stream=True)

        await chat_handler.respond(make_update(context), context)

        assert len(sent) == 2
        everything = sent + edits(context)
        assert all(options == NONE for text, options in everything if "Sources:" not in text)
        last = [options for text, options in everything if "Sources:" in text]
        assert last
        assert all(options == SMALL for options in last)


class TestBuffered:
    async def test_a_searched_answer_previews_its_main_source_small(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        context = make_context(database, Chain(), stream=False)

        await chat_handler.respond(make_update(context), context)

        assert [options for _, options in sent] == [SMALL]

    async def test_an_unsearched_answer_has_no_preview(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        context = make_context(database, Chain(citations=()), stream=False)

        await chat_handler.respond(make_update(context), context)

        assert [options for _, options in sent] == [NONE]

    async def test_a_split_answer_previews_only_on_its_last_part(
        self, database: Database, sent: list[tuple[str, Any]]
    ) -> None:
        context = make_context(database, Chain(LONG), stream=False)

        await chat_handler.respond(make_update(context), context)

        assert [options for _, options in sent] == [NONE, SMALL]

    async def test_the_plain_text_fallback_previews_the_same(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: list[tuple[str, Any]] = []

        async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
            captured.append((text, kwargs.get("link_preview_options")))
            if kwargs.get("parse_mode") is not None:
                raise BadRequest("Can't parse entities: unsupported start tag")
            return Message(message_id=1001, date=dt.datetime.now(tz=dt.UTC), chat=self.chat)

        monkeypatch.setattr(Message, "reply_text", reply_text)
        context = make_context(database, Chain(), stream=False)

        await chat_handler.respond(make_update(context), context)

        assert len(captured) == 2
        assert f"]({MAIN})" in captured[1][0], "the plain fallback is the markdown source"
        assert [options for _, options in captured] == [SMALL, SMALL]


class TestOtherAnswers:
    async def test_a_chime_or_any_answer_without_sources_has_none(
        self, sent: list[tuple[str, Any]]
    ) -> None:
        """A chime passes no preview: it never searches."""
        message = Message(
            message_id=1, date=dt.datetime.now(tz=dt.UTC), chat=Chat(id=-100, type="supergroup")
        )
        message.set_bot(MagicMock())

        await chat_handler._send_answer(  # noqa: SLF001
            message, ANSWER, "", "", fold=False
        )

        assert [options for _, options in sent] == [NONE]


class TestTheMainSource:
    def test_is_the_first_link_the_footer_shows(self) -> None:
        footer = sources_footer(CITED)

        assert main_source(CITED) == MAIN
        assert footer.index(MAIN) < footer.index(OTHER)

    def test_skips_what_the_footer_skips(self) -> None:
        cited = (Citation(url="https://a.com/x y", title="a.com"), *CITED)

        assert main_source(cited) == MAIN

    def test_is_written_as_the_footer_writes_it(self) -> None:
        cited = (Citation(url="https://en.wikipedia.org/wiki/X_(film)", title="wikipedia.org"),)

        assert main_source(cited) == "https://en.wikipedia.org/wiki/X_%28film%29"
        assert main_source(cited) in sources_footer(cited)

    @pytest.mark.parametrize(
        "url", ["/relative/page", "ftp://files.example.com/a", "https://", "http://[::1"]
    )
    def test_is_none_without_an_http_host(self, url: str) -> None:
        """Nothing to preview; falling to the second link would not be the main source."""
        cited = (Citation(url=url, title="first.com"), *CITED)

        assert main_source(cited) is None

    def test_is_none_without_sources(self) -> None:
        assert main_source(()) is None


AWKWARD = [
    MAIN,
    "https://example.com/a_b_c/d*e*f",
    "https://example.com/~user/it's?q=a+b&r=%22x%22",
    "https://en.wikipedia.org/wiki/X_(film)",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQ_x-Y==",
]


class TestTheCardFindsItsLink:
    """`link_preview` looks for the link in what is sent: a miss is a silent loss of the card."""

    @pytest.mark.parametrize("url", AWKWARD)
    def test_in_the_rendered_footer(self, url: str) -> None:
        cited = (Citation(url=url, title="first.com"),)
        main = main_source(cited)
        rendered = to_html("An answer with _emphasis_ and *more*." + sources_footer(cited))

        assert link_preview(main, rendered) == LinkPreviewOptions(url=main, prefer_small_media=True)

    @pytest.mark.parametrize("url", AWKWARD)
    def test_in_a_folded_answer_and_its_plain_fallback(self, url: str) -> None:
        cited = (Citation(url=url, title="first.com"),)
        main = main_source(cited)
        footer = sources_footer(cited)
        answer = "Opening.\n\n" + "A long middle that folds away behind a tap. " * 40
        folded = fold_html(answer, footer, "\n\nvia `m`")

        assert folded is not None
        assert link_preview(main, folded).url == main
        assert link_preview(main, answer + footer).url == main
