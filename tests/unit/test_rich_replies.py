"""Tables, long replies and /compare as one rich message (Phase 40f, RICH_REPLIES)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from sqlalchemy import select
from telegram import Message
from telegram.error import BadRequest

from gptbot import bot as bot_module
from gptbot.chat import maths
from gptbot.core import rich
from gptbot.core.formatting import model_tag
from gptbot.core.streaming import StreamRenderer
from gptbot.db.models import COMPARE, StoredMessage, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import compare
from gptbot.llm.errors import LLMUnavailable
from gptbot.llm.stream import ContentDelta
from tests.unit import test_bot_wiring as wiring
from tests.unit import test_compare as compare_tests
from tests.unit.test_rich import MATHS, StreamingChain, a_message
from tests.unit.test_search_handler import make_context, make_update

TABLE = "Prices:\n\n| Plan | Cost |\n|---|---:|\n| Basic | $5 |\n| Pro | $12.49–$13.99 |\n"
# Two ordinary messages' worth, well inside one rich message.
LONG = "word " * 1500
# More than one rich message holds.
TOO_LONG = "word " * 7000


class TestFindingATable:
    @pytest.mark.parametrize(
        "text",
        [
            "| a | b |\n|---|---|\n| 1 | 2 |",
            "a | b\n--- | ---\n1 | 2",
            "| centred |\n|:--:|",
            TABLE,
        ],
    )
    def test_a_header_over_a_separator_is_a_table(self, text: str) -> None:
        assert maths.has_table(text)

    @pytest.mark.parametrize(
        "text",
        [
            "pipe it with a | b and carry on",
            "x | y\n---\nafter a rule",
            "| a | b |\nno separator under it",
            "```\n| a | b |\n|---|---|\n```",
            "`| a | b |`\n`|---|---|`",
            "|---|---|\n|---|---|",
            "",
        ],
    )
    def test_anything_else_is_not(self, text: str) -> None:
        assert not maths.has_table(text)


class TestTheDecision:
    def test_a_table_goes_rich_only_with_the_switch(self) -> None:
        on = chat_handler._rich_markdown(TABLE, "", "", maths_on=False, replies=True)  # noqa: SLF001
        assert on is not None and on.reason == "table"
        assert "\\$12.49–\\$13.99" in on.markdown
        assert chat_handler._rich_markdown(TABLE, "", "", maths_on=True) is None  # noqa: SLF001

    def test_long_names_the_reason_first(self) -> None:
        upgraded = chat_handler._rich_markdown(  # noqa: SLF001
            MATHS + "\n\n" + TABLE, "", "", maths_on=True, replies=True, long=True
        )
        assert upgraded is not None and upgraded.reason == "long"
        assert upgraded.formulas == 1

    def test_maths_alone_needs_rich_math(self) -> None:
        assert chat_handler._rich_markdown(MATHS, "", "", maths_on=False, replies=True) is None  # noqa: SLF001
        upgraded = chat_handler._rich_markdown(MATHS, "", "", maths_on=True)  # noqa: SLF001
        assert upgraded is not None and upgraded.reason == "maths"

    def test_both_off_is_nothing(self) -> None:
        assert chat_handler._rich_markdown(MATHS, "", "", maths_on=False) is None  # noqa: SLF001

    def test_too_long_for_one_rich_message(self) -> None:
        assert (
            chat_handler._rich_markdown(TOO_LONG, "", "", replies=True, long=True)  # noqa: SLF001
            is None
        )


@pytest.fixture
def logged(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The module logger replaced: structlog caches its loggers on first use."""
    mock = MagicMock()
    monkeypatch.setattr(chat_handler, "log", mock)
    return mock


def events(logged: MagicMock, name: str) -> list[dict[str, Any]]:
    return [
        call.kwargs
        for method in (logged.info, logged.warning)
        for call in method.call_args_list
        if call.args == (name,)
    ]


class TestTheBufferedSend:
    async def test_a_table_goes_out_rich(
        self, monkeypatch: pytest.MonkeyPatch, logged: MagicMock
    ) -> None:
        html = AsyncMock()
        monkeypatch.setattr(chat_handler, "reply_html", html)
        api = AsyncMock(return_value={"message_id": 99})

        await chat_handler._send_answer(  # noqa: SLF001
            a_message(api), TABLE, "", model_tag("m/one"), fold=True, replies=True
        )

        assert api.await_args.args[0] == "sendRichMessage"
        html.assert_not_awaited()
        assert events(logged, "rich_sent")[0]["reason"] == "table"

    async def test_a_table_without_the_switch_is_sent_as_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        html = AsyncMock()
        monkeypatch.setattr(chat_handler, "reply_html", html)
        api = AsyncMock()

        await chat_handler._send_answer(  # noqa: SLF001
            a_message(api), TABLE, "", "", fold=False, rich=True
        )

        api.assert_not_awaited()
        html.assert_awaited_once()

    async def test_a_long_answer_is_one_message_not_several(
        self, monkeypatch: pytest.MonkeyPatch, logged: MagicMock
    ) -> None:
        html = AsyncMock()
        monkeypatch.setattr(chat_handler, "reply_html", html)
        api = AsyncMock(return_value={"message_id": 99})

        await chat_handler._send_answer(  # noqa: SLF001
            a_message(api), LONG, "", model_tag("m/one"), fold=False, replies=True
        )

        api.assert_awaited_once()
        markdown = json.loads(api.await_args.kwargs["api_kwargs"]["rich_message"])["markdown"]
        assert markdown == LONG + model_tag("m/one")
        html.assert_not_awaited()
        assert events(logged, "rich_sent")[0]["reason"] == "long"

    async def test_too_long_for_one_is_split_as_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        html = AsyncMock()
        monkeypatch.setattr(chat_handler, "reply_html", html)
        api = AsyncMock()

        await chat_handler._send_answer(  # noqa: SLF001
            a_message(api), TOO_LONG, "", "", fold=False, replies=True
        )

        api.assert_not_awaited()
        assert html.await_count > 1

    async def test_a_refusal_splits_it_as_before(
        self, monkeypatch: pytest.MonkeyPatch, logged: MagicMock
    ) -> None:
        html = AsyncMock()
        monkeypatch.setattr(chat_handler, "reply_html", html)
        api = AsyncMock(side_effect=BadRequest("Method not found"))

        await chat_handler._send_answer(  # noqa: SLF001
            a_message(api), LONG, "", "", fold=False, replies=True
        )

        assert html.await_count > 1
        assert events(logged, "rich_rejected")[0]["stage"] == "send"

    async def test_a_short_plain_answer_is_untouched(self, monkeypatch: pytest.MonkeyPatch) -> None:
        html = AsyncMock()
        monkeypatch.setattr(chat_handler, "reply_html", html)
        api = AsyncMock()

        await chat_handler._send_answer(  # noqa: SLF001
            a_message(api), "costs $5", "", "", fold=False, rich=True, replies=True
        )

        api.assert_not_awaited()
        html.assert_awaited_once()


async def test_the_renderer_keeps_every_message_it_sent() -> None:
    ids = iter(range(10, 20))

    async def send(text: str, as_html: bool) -> int:
        return next(ids)

    renderer = StreamRenderer(send, AsyncMock())
    await renderer.feed(LONG)
    await renderer.finish()

    assert renderer.message_ids == (10, 11)
    assert renderer.message_id == 11


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every message the stream sent, numbered from 501."""
    captured: list[str] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        captured.append(text)
        return Message(message_id=500 + len(captured), date=self.date, chat=self.chat, text=text)

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return captured


class CutOffChain(StreamingChain):
    """Streams the answer, then the provider goes away."""

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        yield ContentDelta(self.answer)
        raise LLMUnavailable("gone")


def streamed(
    database: Database,
    chain: StreamingChain,
    *,
    replies: bool = True,
    edit: BaseException | None = None,
    delete: list[BaseException | None] | None = None,
) -> tuple[MagicMock, list[tuple[str, int]]]:
    """A context whose rich edits and deletions land in one list, in order."""
    context = make_context(chain, database)
    context.application.bot_data[chat_handler.RICH_REPLIES_KEY] = replies
    calls: list[tuple[str, int]] = []
    failures = iter(delete or [])

    async def api(method: str, api_kwargs: dict[str, Any]) -> None:
        calls.append((method, api_kwargs["message_id"]))
        if edit is not None:
            raise edit

    async def delete_message(chat_id: int, message_id: int) -> bool:
        calls.append(("deleteMessage", message_id))
        failure = next(failures, None)
        if failure is not None:
            raise failure
        return True

    context.bot.do_api_request = AsyncMock(side_effect=api)
    context.bot.delete_message = AsyncMock(side_effect=delete_message)
    return context, calls


class TestTheStream:
    async def test_a_long_answer_becomes_one_message(
        self, database: Database, shown: list[str], logged: MagicMock
    ) -> None:
        context, calls = streamed(database, StreamingChain(LONG))

        await chat_handler.respond(make_update(context.bot, "long?"), context)

        assert len(shown) == 2
        # The first edited to hold it all, and only then the rest deleted.
        assert calls == [("editMessageText", 501), ("deleteMessage", 502)]
        kwargs = context.bot.do_api_request.await_args.kwargs["api_kwargs"]
        markdown = json.loads(kwargs["rich_message"])["markdown"]
        assert markdown.startswith(LONG.strip()[:100])
        assert markdown.endswith(model_tag("tools/primary"))
        [sent] = events(logged, "rich_sent")
        assert (sent["reason"], sent["messages"], sent["deleted"]) == ("long", 2, 1)

    async def test_a_table_in_one_message_is_upgraded(
        self, database: Database, shown: list[str]
    ) -> None:
        context, calls = streamed(database, StreamingChain(TABLE))

        await chat_handler.respond(make_update(context.bot, "plans?"), context)

        assert calls == [("editMessageText", 501)]

    async def test_off_by_default(self, database: Database, shown: list[str]) -> None:
        for answer in (LONG, TABLE):
            context, calls = streamed(database, StreamingChain(answer), replies=False)
            await chat_handler.respond(make_update(context.bot, "q?"), context)
            assert calls == []

    async def test_rich_math_alone_still_leaves_a_long_answer_as_it_streamed(
        self, database: Database, shown: list[str]
    ) -> None:
        context, calls = streamed(database, StreamingChain(MATHS + "\n\n" + LONG), replies=False)
        context.application.bot_data[chat_handler.RICH_KEY] = True

        await chat_handler.respond(make_update(context.bot, "q?"), context)

        assert len(shown) > 1
        assert calls == []

    async def test_a_cut_off_answer_is_left_alone(
        self, database: Database, shown: list[str]
    ) -> None:
        context, calls = streamed(database, CutOffChain(LONG))

        await chat_handler.respond(make_update(context.bot, "q?"), context)

        assert len(shown) == 2
        assert calls == []

    async def test_too_long_for_one_is_left_alone(
        self, database: Database, shown: list[str]
    ) -> None:
        context, calls = streamed(database, StreamingChain(TOO_LONG))

        await chat_handler.respond(make_update(context.bot, "q?"), context)

        assert len(shown) > 2
        assert calls == []

    async def test_a_refused_edit_deletes_nothing(
        self, database: Database, shown: list[str], logged: MagicMock
    ) -> None:
        context, calls = streamed(
            database, StreamingChain(LONG), edit=BadRequest("message can't be edited")
        )

        await chat_handler.respond(make_update(context.bot, "q?"), context)

        assert calls == [("editMessageText", 501)]
        assert events(logged, "rich_rejected")[0]["stage"] == "edit"
        assert events(logged, "rich_sent") == []

    async def test_a_failed_deletion_is_logged_and_the_rest_still_go(
        self, database: Database, shown: list[str], logged: MagicMock
    ) -> None:
        context, calls = streamed(
            database,
            StreamingChain("word " * 2500),
            delete=[BadRequest("message can't be deleted"), None],
        )

        await chat_handler.respond(make_update(context.bot, "q?"), context)

        assert len(shown) > 2
        later = [("deleteMessage", 501 + n) for n in range(1, len(shown))]
        assert calls == [("editMessageText", 501), *later]
        [failed] = events(logged, "rich_delete_failed")
        assert failed["message_id"] == 502
        assert events(logged, "rich_sent")[0]["deleted"] == len(shown) - 2


def test_the_switch_reads_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert bot_module.build(wiring.make_settings()).bot_data[chat_handler.RICH_REPLIES_KEY] is False
    monkeypatch.setenv("RICH_REPLIES", "true")
    app = bot_module.build(wiring.make_settings())
    assert app.bot_data[chat_handler.RICH_REPLIES_KEY] is True
    assert app.bot_data[chat_handler.RICH_KEY] is False


def priced(request: httpx.Request) -> httpx.Response:
    model = json.loads(request.content)["models"][0]
    if model == "broken/model":
        return compare_tests.by_model(request)
    return compare_tests.answered(model, f"{model} says $5, or $x^2$")


async def compared(database: Database, *, replies: bool = True, broken: bool = False) -> None:
    async with httpx.AsyncClient() as client:
        context = compare_tests.context_for(database, client)
        context.application.bot_data[chat_handler.RICH_REPLIES_KEY] = replies
        token = await compare_tests.ask(context, "best pizza topping?")
        pending = context.application.bot_data[compare.PENDING_KEY][token]
        if broken:
            pending.choices.append("broken/model")
        index = len(pending.choices) - 1 if broken else 2
        await compare.on_compare_choice(compare_tests.tap(f"cmp:{token}:{index}"), context)


@pytest.fixture
def rich_sent(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    sender = AsyncMock(return_value=99)
    monkeypatch.setattr(compare, "reply_rich", sender)
    return sender


@pytest.fixture
def said(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Everything /compare sent the ordinary way, plain or HTML (its source)."""
    texts: list[str] = []

    async def fake_reply(message: Any, text: str, **kwargs: Any) -> Any:
        texts.append(text)
        return MagicMock()

    async def fake_reply_html(
        message: Any, rendered: str, source: str, *, link_preview_options: Any
    ) -> Any:
        # Telegram opens a previewed link itself, and a model wrote this text.
        assert link_preview_options.is_disabled
        texts.append(source)
        return MagicMock()

    monkeypatch.setattr(compare, "reply", fake_reply)
    monkeypatch.setattr(compare, "reply_html", fake_reply_html)
    monkeypatch.setattr(chat_handler, "reply", fake_reply)
    return texts


def answers(said: list[str]) -> list[str]:
    """The answers among them, by the model each opens with."""
    return [text.split(" ")[0] for text in said if " says " in text]


class TestCompareInOneMessage:
    @respx.mock
    async def test_both_answers_in_one_message_under_their_models(
        self, database: Database, rich_sent: AsyncMock, said: list[str]
    ) -> None:
        respx.post(compare_tests.ENDPOINT).mock(side_effect=priced)
        await compared(database)

        rich_sent.assert_awaited_once()
        markdown = rich_sent.await_args.args[1]
        lead, second = markdown.split("\n\n### ")
        assert lead.startswith("### `paid/primary`\n\npaid/primary says \\$5, or $x^2$")
        assert second.startswith("`big/leader`\n\nbig/leader says \\$5")
        assert answers(said) == []
        async with database.session() as db:
            rows = (await db.execute(select(UsageRecord))).scalars().all()
            stored = (await db.execute(select(StoredMessage))).scalars().all()
        assert {row.kind for row in rows} == {COMPARE} and len(rows) == 2
        assert stored == []

    @respx.mock
    async def test_a_refusal_sends_two_messages_as_before(
        self, database: Database, rich_sent: AsyncMock, said: list[str]
    ) -> None:
        rich_sent.side_effect = BadRequest("Method not found")
        respx.post(compare_tests.ENDPOINT).mock(side_effect=priced)
        await compared(database)

        assert answers(said) == ["paid/primary", "big/leader"]
        assert said[-1].endswith(model_tag("big/leader"))

    @respx.mock
    async def test_a_failed_model_goes_out_as_before_unnamed(
        self, database: Database, rich_sent: AsyncMock, said: list[str]
    ) -> None:
        respx.post(compare_tests.ENDPOINT).mock(side_effect=priced)
        await compared(database, broken=True)

        rich_sent.assert_not_awaited()
        assert answers(said) == ["paid/primary"]
        assert said[-1] == compare.FAILED_SECOND

    @respx.mock
    async def test_off_by_default(
        self, database: Database, rich_sent: AsyncMock, said: list[str]
    ) -> None:
        respx.post(compare_tests.ENDPOINT).mock(side_effect=priced)
        await compared(database, replies=False)

        rich_sent.assert_not_awaited()
        assert answers(said) == ["paid/primary", "big/leader"]


def test_rich_messages_hold_more_than_ordinary_ones() -> None:
    assert len(LONG) < rich.MAX_RICH_CHARS < len(TOO_LONG)


@respx.mock
async def test_a_search_written_as_text_is_said_not_combined(
    database: Database, rich_sent: AsyncMock, said: list[str]
) -> None:
    def writes_search(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["models"][0]
        if model == "big/leader":
            return compare_tests.answered(model, "call:web_search{query:pizza news}")
        return priced(request)

    respx.post(compare_tests.ENDPOINT).mock(side_effect=writes_search)
    await compared(database)

    rich_sent.assert_not_awaited()
    assert compare.SEARCHED in said
    assert not any("call:web_search" in text for text in said)
