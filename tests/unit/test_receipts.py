"""Phase 26: recall marks taken out of a reply and turned into links to the messages."""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Message, User

from gptbot.chat.receipts import MarkFilter, Receipt, Receipts, link_base
from gptbot.handlers import chat as chat_handler
from gptbot.llm.client import Completion
from gptbot.llm.stream import ContentDelta, StreamFinished

SUPERGROUP = -1001234567890
BASE = "https://t.me/c/1234567890"


def receipts(base: str | None = BASE) -> Receipts:
    found = Receipts(base)
    found.add(
        [
            Receipt(1, dt.date(2026, 10, 3), 501),
            Receipt(2, dt.date(2026, 10, 17), 702),
            Receipt(3, dt.date(2026, 11, 2), None),
        ]
    )
    return found


class TestResolving:
    @pytest.mark.parametrize(
        ("said", "shown"),
        [
            ("It's Lakeview Lodge [E2].", "It's Lakeview Lodge."),
            ("It's Lakeview Lodge. [E2]", "It's Lakeview Lodge."),
            ("Lower case too [e2].", "Lower case too."),
            ("Both, really [E1, E2].", "Both, really."),
            ("Both [E1][E2].", "Both."),
            ("Unknown [E7] stays.", "Unknown [E7] stays."),
            # A web result is cited [1] on a searched answer, which never sees recall.
            ("Per the news [1].", "Per the news [1]."),
            ("Run `x[E2]` to see.", "Run `x[E2]` to see."),
            ("```\nitems[E2]\n```\nSee [E2].", "```\nitems[E2]\n```\nSee."),
            ("Half known [E2, E9].", "Half known [E2, E9]."),
        ],
    )
    def test_known_marks_go_and_everything_else_stays(self, said: str, shown: str) -> None:
        assert receipts().resolve(said) == shown

    def test_what_was_used_is_kept_in_order_once(self) -> None:
        found = receipts()
        found.resolve("A [E2]. B [E1]. C again [E2].")
        assert [r.number for r in found.used] == [2, 1]

    def test_nothing_known_changes_nothing(self) -> None:
        assert Receipts(BASE).resolve("See [E2].") == "See [E2]."

    def test_numbers_continue_across_blocks(self) -> None:
        assert receipts().next_number == 4
        assert Receipts().next_number == 1


class TestTheStream:
    @pytest.mark.parametrize(
        "fragments",
        [
            ["It's Lakeview Lodge [", "E2]."],
            ["It's Lakeview Lodge [E", "2]."],
            ["It's Lakeview Lodge ", "[E2", "]."],
            ["It's Lakeview Lodge", " [E2]", "."],
            ["It's Lakeview Lodge [E2].", ""],
        ],
    )
    def test_a_split_mark_never_reaches_the_screen(self, fragments: list[str]) -> None:
        marks = MarkFilter(receipts())
        shown = [marks.feed(fragment) for fragment in fragments] + [marks.flush()]
        assert "".join(shown) == "It's Lakeview Lodge."
        assert not any("[" in part for part in shown)

    def test_a_bracket_that_is_not_a_mark_is_held_briefly_then_shown(self) -> None:
        marks = MarkFilter(receipts())
        assert marks.feed("a list [") == "a list"
        assert marks.feed("see above]") == " [see above]"

    def test_code_seen_earlier_in_the_stream_still_counts(self) -> None:
        marks = MarkFilter(receipts())
        shown = marks.feed("```\nx = items") + marks.feed("[E2]\n```") + marks.flush()
        assert shown == "```\nx = items[E2]\n```"


class TestTheFooter:
    def test_used_exchanges_link_to_their_messages(self) -> None:
        found = receipts()
        found.resolve("Lodge [E2]. Team [E1].")
        assert found.footer() == f"\n\nEarlier: [17 Oct]({BASE}/702), [3 Oct]({BASE}/501)"

    def test_an_exchange_with_no_message_id_is_unmarked_and_unlinked(self) -> None:
        found = receipts()
        assert found.resolve("Starter [E3].") == "Starter."
        assert found.footer() == ""

    def test_no_links_where_the_chat_has_none(self) -> None:
        found = receipts(base=None)
        assert found.resolve("Lodge [E2].") == "Lodge."
        assert found.footer() == ""

    @pytest.mark.parametrize(
        ("chat_id", "kind", "base"),
        [
            (SUPERGROUP, "supergroup", BASE),
            (-4000000001, "group", None),
            (7, "private", None),
        ],
    )
    def test_only_a_supergroup_has_message_links(
        self, chat_id: int, kind: str, base: str | None
    ) -> None:
        assert link_base(chat_id, kind) == base


# Through the handler's own rendering, buffered and streamed.


class FakeChain:
    def __init__(self, fragments: list[str]) -> None:
        self.fragments = fragments

    async def complete(self, payload: Any) -> Completion:
        return Completion(
            text="".join(self.fragments),
            model="m/one",
            provider="P",
            prompt_tokens=10,
            completion_tokens=5,
            reasoning_tokens=0,
            cached_tokens=0,
            finish_reason="stop",
        )

    async def stream(self, payload: Any) -> AsyncIterator[ContentDelta | StreamFinished]:
        for fragment in self.fragments:
            yield ContentDelta(fragment)
        yield StreamFinished(model="m/one", provider="P", finish_reason="stop", usage=None)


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


def asked() -> Message:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=SUPERGROUP, type=Chat.SUPERGROUP),
        from_user=User(id=7, first_name="P", is_bot=False),
        text="@gptbot where did we book?",
    )
    bot = MagicMock()
    bot.edit_message_text = AsyncMock()
    message.set_bot(bot)
    return message


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "buffered"])
async def test_the_reply_shows_no_mark_stores_none_and_links_what_it_used(
    stream: bool, sent: list[str]
) -> None:
    message = asked()
    typing = MagicMock(stop=AsyncMock())
    generated = await chat_handler._generate(  # noqa: SLF001
        message,
        {},
        FakeChain(["It's Lakeview Lodge [", "E2], check-in the 19th."]),  # type: ignore[arg-type]
        [],
        typing,
        stream_enabled=stream,
        receipts=receipts(),
    )

    assert generated is not None
    assert generated.stored == "It's Lakeview Lodge, check-in the 19th."
    edits = message.get_bot().edit_message_text.await_args_list
    on_screen = [*sent, *(call.args[0] for call in edits)]
    assert not any("[E2]" in text for text in on_screen)
    assert f'<a href="{BASE}/702">17 Oct</a>' in on_screen[-1]
