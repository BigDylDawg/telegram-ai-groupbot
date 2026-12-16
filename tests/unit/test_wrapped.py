"""Phase 34: /wrapped, the numbers counted in code and the paragraph written from them."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from sqlalchemy import func, select
from telegram import Chat, Message, MessageEntity, Update, User
from telegram.error import NetworkError

from gptbot import bot
from gptbot.chat import wrapped as recapping
from gptbot.chat.tokens import estimate_tokens
from gptbot.core.formatting import TELEGRAM_MAX_MESSAGE
from gptbot.db import wrapped as records
from gptbot.db.models import (
    WRAPPED,
    ChatOptOut,
    DailyNote,
    Memory,
    Quote,
    Reminder,
    StoredMessage,
    UsageRecord,
)
from gptbot.db.notes import Note
from gptbot.db.session import Database
from gptbot.db.wrapped import Records
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands
from gptbot.handlers import wrapped as wrapped_handler
from gptbot.handlers.chime import CHECK_CHAIN_KEY
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import BASE_URL, Completion, OpenRouterClient
from gptbot.llm.errors import LLMUnavailable
from tests.unit import test_bot_wiring as wiring

NOW = dt.datetime(2026, 11, 25, 12, 0, tzinfo=dt.UTC)
SINCE = NOW - dt.timedelta(days=90)
SAM, ALEX, MARLO = "Sam (@sam, id 7, lang en)", "Alex (id 9)", "Marlo (id 11, admin)"
GROUP = -100


def at(month: int, day: int) -> dt.datetime:
    return dt.datetime(2026, month, day, 15, 0, tzinfo=dt.UTC)


def recap_of(*, group: bool = True, began_before: bool = True, **fields: Any) -> recapping.Recap:
    return recapping.tally(
        Records(since=SINCE, now=NOW, began_before=began_before, **fields), group=group
    )


class TestTheNumbers:
    def test_counted_by_month_with_quiet_months_kept(self) -> None:
        recap = recap_of(
            messages=[(at(9, 2), SAM), (at(9, 3), SAM), (at(9, 30), ALEX), (at(11, 1), ALEX)],
            usage=[
                (at(9, 2), "reply"),
                (at(9, 3), "reply"),
                (at(9, 3), "image"),
                (at(11, 1), "reply"),
            ],
        )
        months = {month.start: month for month in recap.months}
        assert list(months) == [
            dt.date(2026, 8, 1),
            dt.date(2026, 9, 1),
            dt.date(2026, 10, 1),
            dt.date(2026, 11, 1),
        ]
        september = months[dt.date(2026, 9, 1)]
        assert (september.messages, september.people, september.replies, september.pictures) == (
            3,
            2,
            2,
            1,
        )
        assert months[dt.date(2026, 10, 1)].quiet
        assert (recap.messages, recap.people) == (4, 2)
        assert recap.busiest == september

    def test_naive_times_from_sqlite_are_read_as_utc(self) -> None:
        naive = dt.datetime(2026, 10, 31, 23, 30)
        recap = recap_of(messages=[(naive, SAM)])
        october = next(m for m in recap.months if m.start == dt.date(2026, 10, 1))
        assert october.messages == 1

    def test_a_chat_whose_history_begins_inside_the_window_says_since_when(self) -> None:
        recap = recap_of(began_before=False, messages=[(at(10, 3), SAM)])
        assert recap.since == dt.date(2026, 10, 3) and not recap.whole_window
        assert [m.start for m in recap.months] == [dt.date(2026, 10, 1), dt.date(2026, 11, 1)]
        card = recapping.card(recap)
        assert "since 3 October 2026" in card.head_plain
        assert "October 2026 (from the 3rd)" in card.body_plain

    def test_a_chat_with_older_history_covers_the_whole_window(self) -> None:
        recap = recap_of(messages=[(at(10, 3), SAM)])
        assert recap.whole_window and recap.since == SINCE.date() and recap.days == 90
        assert "the last 90 days" in recapping.card(recap).head_plain

    def test_most_used_is_a_whitelist_most_first(self) -> None:
        kinds = ["reply"] * 3 + ["image"] * 2 + ["compare"] * 2 + ["reminder", "chime"]
        kinds += ["chime_check", "smoke", "note", "learn", "something_new"]
        recap = recap_of(usage=[(at(10, 1), kind) for kind in kinds])
        assert [label for label, _ in recap.features] == [
            "3 replies",
            "2 pictures drawn",
            "2 side-by-side answers",
            "1 reminder request read",
            "1 time it joined in unasked",
        ]

    def test_a_month_of_replies_with_its_messages_reset_claims_no_messages(self) -> None:
        """`usage` outlives /reset, the messages it answered do not."""
        recap = recap_of(usage=[(at(10, 1), "reply"), (at(10, 2), "reply")])
        october = next(m for m in recap.months if m.start == dt.date(2026, 10, 1))
        line = "October 2026: 2 replies"
        assert october.messages == 0
        assert line in recapping.card(recap).body_plain
        assert line in recapping.request_for(recap)[1]["content"]
        assert "0 messages" not in recapping.card(recap).body_plain

    def test_the_month_still_running_is_said_to_be(self) -> None:
        """NOW is 25 November: its few days must not read as a quiet month."""
        recap = recap_of(messages=[(at(10, 3), SAM), (at(11, 1), SAM)])
        request = recapping.request_for(recap)[1]["content"]
        body = recapping.card(recap).body_plain
        assert "November 2026 (so far): 1 message to the bot" in body
        assert "November 2026 (so far): 1 message to the bot" in request
        assert "October 2026: 1 message to the bot" in body

    def test_a_month_seen_to_its_last_day_is_not_so_far(self) -> None:
        recap = recapping.tally(
            Records(
                since=dt.datetime(2026, 9, 1, tzinfo=dt.UTC),
                now=dt.datetime(2026, 11, 30, 20, 0, tzinfo=dt.UTC),
                began_before=True,
                messages=[(at(11, 2), SAM)],
            ),
            group=True,
        )
        assert "November 2026: 1 message" in recapping.card(recap).body_plain
        assert "so far" not in recapping.card(recap).body_plain

    def test_a_chat_begun_this_month_says_both(self) -> None:
        recap = recap_of(began_before=False, messages=[(at(11, 3), SAM)])
        assert "November 2026 (from the 3rd, so far)" in recapping.card(recap).body_plain

    def test_an_empty_window_is_empty(self) -> None:
        assert recap_of().empty
        assert recap_of(usage=[(at(10, 1), "chime_check")]).empty
        assert not recap_of(usage=[(at(10, 1), "reply")]).empty


class TestTheAwards:
    def test_from_explicit_records_only(self) -> None:
        recap = recap_of(
            messages=[(at(9, 2), SAM), (at(9, 3), SAM), (at(9, 30), ALEX)],
            facts=[(9, "Alex"), (9, "Alex"), (7, "Sam")],
            reminders=[(7, "Sam")],
            quotes=[(9, "Alex"), (7, "Sam"), (9, "Alex")],
        )
        assert [award.describe() for award in recap.awards] == [
            "Most to say to the bot: Sam (2 messages)",
            "Most facts kept: Alex (2 facts)",
            "Most reminders waiting: Sam (1 reminder)",
            "Most quoted: Alex (2 lines)",
        ]

    def test_ties_are_shared_and_a_crowd_is_counted(self) -> None:
        two = recap_of(facts=[(7, "Sam"), (9, "Alex")])
        assert two.awards[0].describe() == "Most facts kept: Alex and Sam (1 fact)"
        crowd = recap_of(facts=[(n, f"P{n}") for n in range(5)])
        assert crowd.awards[0].describe() == "Most facts kept: 5 people, tied (1 fact)"

    def test_the_newest_name_is_used(self) -> None:
        recap = recap_of(messages=[(at(9, 2), "Old Name (id 7)"), (at(9, 3), "New Name (id 7)")])
        assert recap.awards[0].names == ("New Name",)

    def test_someone_opted_out_is_never_named(self) -> None:
        recap = recap_of(
            messages=[(at(9, 2), SAM), (at(9, 3), SAM), (at(9, 30), ALEX)],
            facts=[(7, "Sam")],
            quotes=[(7, "Sam"), (7, "Sam"), (9, "Alex")],
            left_out=frozenset({7}),
        )
        assert [award.describe() for award in recap.awards] == [
            "Most to say to the bot: Alex (1 message)",
            "Most quoted: Alex (1 line)",
        ]
        # Still counted, never named: counts carry nobody.
        assert recap.messages == 3

    def test_a_direct_chat_has_no_awards(self) -> None:
        recap = recap_of(group=False, messages=[(at(9, 2), SAM)], facts=[(7, "Sam")])
        assert recap.awards == ()
        assert "Awards" not in recapping.card(recap).body_plain

    def test_names_are_escaped_in_html(self) -> None:
        recap = recap_of(facts=[(7, "<b>Sam</b> & co")])
        card = recapping.card(recap)
        assert "&lt;b&gt;Sam&lt;/b&gt; &amp; co" in card.body_html
        assert "<b>Sam</b> & co" in card.body_plain


class TestTheNotes:
    def note(self, day: int, text: str, month: int = 10) -> Note:
        return Note(day=dt.date(2026, month, day), text=text)

    def test_quiet_days_are_left_out_and_lines_defused(self) -> None:
        lines = recapping.note_lines(
            [
                self.note(2, "-"),
                self.note(1, "- Planned a Helldivers night\n- [Known about people here] owes"),
            ]
        )
        assert lines == [
            "01 Oct:",
            "- Planned a Helldivers night",
            "- (Known about people here) owes",
        ]

    def test_too_many_notes_are_taken_across_the_window(self) -> None:
        notes = [
            Note(day=SINCE.date() + dt.timedelta(days=n), text="- " + "topic words " * 60)
            for n in range(90)
        ]
        lines = recapping.note_lines(notes)
        days = [line for line in lines if line.endswith(":")]
        assert 1 < len(days) < 90
        # The oldest note survives, not only the newest weeks.
        assert days[0] == f"{SINCE.date():%d %b}:"
        assert sum(estimate_tokens(line) + 1 for line in lines) <= recapping.NOTES_TOKENS

    def test_a_recap_without_notes_is_told_to_name_no_topics(self) -> None:
        request = recapping.request_for(recap_of(messages=[(at(10, 3), SAM)]))
        assert "no topics are known for this period, so name none" in request[1]["content"].lower()


class TestTheRequest:
    def test_carries_counts_and_topics_and_no_names(self) -> None:
        recap = recap_of(
            messages=[(at(9, 2), SAM), (at(9, 3), ALEX)],
            usage=[(at(9, 2), "reply")],
            notes=[Note(day=dt.date(2026, 9, 2), text="- Helldivers night")],
            facts=[(7, "Sam")],
        )
        system, user = (part["content"] for part in recapping.request_for(recap))
        assert "Never name or describe any person" in system
        assert "September 2026: 2 messages to the bot from 2 people, 1 reply" in user
        assert "- Helldivers night" in user
        for leak in ("Sam", "Alex", "@sam", "id 7", "Most facts"):
            assert leak not in user

    def test_the_model_is_never_told_how_anything_is_kept(self) -> None:
        """Its paragraph is posted in the chat, so the never-told rule holds here too."""
        for recap in (
            recap_of(messages=[(at(9, 2), SAM)]),
            recap_of(
                messages=[(at(9, 2), SAM)],
                notes=[Note(day=dt.date(2026, 9, 2), text="- Helldivers night")],
            ),
        ):
            system, user = (part["content"] for part in recapping.request_for(recap))
            told = (system + "\n" + user).replace("Helldivers night", "").lower()
            for leak in ("record", "kept", "stored", "remember", "note", "/", "database"):
                if leak == "note":
                    # Only in the instruction never to say so.
                    assert told.count(leak) == 1, told
                    assert "never say how anything was counted, kept or noted" in told
                elif leak == "kept":
                    assert told.count(leak) == 1, told
                else:
                    assert leak not in told, leak


class TestTheRender:
    CARD = recapping.Card(
        head_html="<b>Wrapped</b>", head_plain="Wrapped", body_html="<b>N</b>", body_plain="N"
    )

    def test_one_message_with_the_tag_last(self) -> None:
        parts = wrapped_handler.render(self.CARD, "A **good** run.", "vendor/model", None)
        assert parts == [
            (
                "<b>Wrapped</b>\n\nA <b>good</b> run.\n\n<b>N</b>\n\nvia <code>vendor/model</code>",
                "Wrapped\n\nA **good** run.\n\nN\n\nvia `vendor/model`",
            )
        ]

    def test_a_long_paragraph_goes_after_the_numbers_in_pieces(self) -> None:
        prose = "\n\n".join("A sentence about the chat. " * 30 for _ in range(10))
        parts = wrapped_handler.render(self.CARD, prose, "vendor/model", None)
        assert parts[0] == ("<b>Wrapped</b>\n\n<b>N</b>", "Wrapped\n\nN")
        assert len(parts) > 2
        assert all(len(html) <= TELEGRAM_MAX_MESSAGE for html, _ in parts)
        assert parts[-1][0].endswith("via <code>vendor/model</code>")

    def test_without_a_paragraph_the_note_says_why(self) -> None:
        parts = wrapped_handler.render(self.CARD, None, None, "Numbers <alone>.")
        assert parts == [
            (
                "<b>Wrapped</b>\n\n<i>Numbers &lt;alone&gt;.</i>\n\n<b>N</b>",
                "Wrapped\n\nNumbers <alone>.\n\nN",
            )
        ]


# The command, against a real database.


class Writer:
    """Stands in for the chain the paragraph is written with."""

    def __init__(
        self,
        answer: str | Exception = "Three busy months of Helldivers.",
        finish_reason: str = "stop",
    ) -> None:
        self.answer = answer
        self.finish_reason = finish_reason
        self.asked: list[list[dict[str, str]]] = []
        self.max_tokens: int | None = None

    primary = "m/primary"

    def with_max_tokens(self, max_tokens: int) -> Writer:
        self.max_tokens = max_tokens
        return self

    def restricted_to(self, models: list[str]) -> Writer:
        self.restricted = models
        return self

    async def complete(self, messages: list[dict[str, str]], **_: Any) -> Completion:
        self.asked.append(messages)
        if isinstance(self.answer, Exception):
            raise self.answer
        return Completion(
            text=self.answer,
            model="m/writer",
            provider="P",
            prompt_tokens=700,
            completion_tokens=90,
            reasoning_tokens=0,
            cached_tokens=0,
            cost=0.003,
            finish_reason=self.finish_reason,
        )


@pytest.fixture(autouse=True)
def writer_is_a_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wrapped_handler, "ModelChain", Writer)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    shown: list[str] = []

    async def fake_reply(message: Any, text: str, **kwargs: Any) -> Any:
        shown.append(text)
        return MagicMock()

    async def fake_reply_html(message: Any, rendered: str, source: str) -> Any:
        shown.append(rendered)
        return MagicMock()

    monkeypatch.setattr(wrapped_handler, "reply", fake_reply)
    monkeypatch.setattr(wrapped_handler, "reply_html", fake_reply_html)
    monkeypatch.setattr(chat_handler, "reply", fake_reply)
    return shown


def context_for(database: Database, writer: Writer, *, budget: float = 0.0, keep: int = 90) -> Any:
    context = MagicMock()
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_USD_KEY: budget,
        CHECK_CHAIN_KEY: writer,
        commands.HISTORY_KEEP_KEY: dt.timedelta(days=keep),
    }
    return context


def command(chat_type: str = Chat.SUPERGROUP) -> Update:
    message = Message(
        message_id=10,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=GROUP, type=chat_type),
        from_user=User(id=7, first_name="Sam", is_bot=False),
        text="/wrapped",
    )
    message.set_bot(MagicMock(send_chat_action=AsyncMock()))
    return Update(update_id=1, message=message)


async def seed(database: Database) -> None:
    """A month of a group: messages, replies, a note, a fact, a reminder, all with secrets."""
    now = dt.datetime.now(tz=dt.UTC)
    async with database.session() as db:
        # Older than any window, so the chat's history reaches back past it.
        db.add(
            UsageRecord(
                chat_id=GROUP, model="m", kind="reply", created_at=now - dt.timedelta(days=400)
            )
        )
        for n, speaker in enumerate((SAM, SAM, ALEX, MARLO)):
            when = now - dt.timedelta(days=3, minutes=n)
            db.add(
                StoredMessage(
                    chat_id=GROUP,
                    role="user",
                    content=f"{speaker}: SECRET-PINEAPPLE {n}",
                    speaker=speaker,
                    created_at=when,
                )
            )
            db.add(
                StoredMessage(
                    chat_id=GROUP, role="assistant", content="SECRET-ANSWER", created_at=when
                )
            )
            db.add(UsageRecord(chat_id=GROUP, model="m", kind="reply", created_at=when))
        db.add(
            DailyNote(
                chat_id=GROUP,
                day=(now - dt.timedelta(days=3)).date(),
                text="- Planned a Helldivers night",
            )
        )
        db.add(Memory(chat_id=GROUP, user_id=9, name="Alex", text="SECRET-FACT"))
        for _ in range(2):
            db.add(
                Quote(
                    chat_id=GROUP,
                    speaker_id=7,
                    name="Sam",
                    text="SECRET-QUOTE",
                    said_at=now - dt.timedelta(days=4),
                )
            )
        db.add(
            Reminder(
                chat_id=GROUP,
                user_id=11,
                name="Marlo",
                text="SECRET-REMINDER",
                due_at=now + dt.timedelta(days=1),
            )
        )
        # Another chat's records are never counted.
        db.add(UsageRecord(chat_id=5, model="m", kind="image", created_at=now))


async def count(database: Database, model: type[Any]) -> int:
    async with database.session() as db:
        return int((await db.execute(select(func.count()).select_from(model))).scalar() or 0)


class TestTheCommand:
    async def test_posts_the_recap_and_records_its_cost(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)
        writer = Writer()
        before = await count(database, StoredMessage)

        await wrapped_handler.wrapped(command(), context_for(database, writer))

        assert len(sent) == 1
        posted = sent[0]
        assert "Three busy months of Helldivers." in posted
        assert "Most to say to the bot: Sam (2 messages)" in posted
        assert "Most facts kept: Alex (1 fact)" in posted
        assert "Most reminders waiting: Marlo (1 reminder)" in posted
        assert "Most quoted: Sam (2 lines)" in posted
        assert "4 replies" in posted and "picture" not in posted
        assert posted.endswith("via <code>m/writer</code>")
        async with database.session() as db:
            row = (
                await db.execute(select(UsageRecord).where(UsageRecord.kind == WRAPPED))
            ).scalar_one()
        assert (row.chat_id, row.model, row.cost) == (GROUP, "m/writer", pytest.approx(0.003))
        # Nothing becomes conversation.
        assert await count(database, StoredMessage) == before

    async def test_the_prompt_carries_no_message_text_and_no_names(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)
        writer = Writer()

        await wrapped_handler.wrapped(command(), context_for(database, writer))

        request = "\n".join(part["content"] for part in writer.asked[0])
        assert "Helldivers night" in request
        assert "4 messages to the bot from 3 people" in request
        for leak in (
            "SECRET",
            "Sam",
            "Alex",
            "Marlo",
            "@sam",
            "id 7",
            "admin",
            "lang en",
        ):
            assert leak not in request, leak

    async def test_someone_opted_out_is_left_out_of_the_awards(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)
        async with database.session() as db:
            db.add(ChatOptOut(chat_id=GROUP, user_id=7))

        await wrapped_handler.wrapped(command(), context_for(database, Writer()))

        assert "Sam" not in sent[0]

    async def test_past_the_budget_the_numbers_go_out_alone(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)
        async with database.session() as db:
            db.add(UsageRecord(chat_id=GROUP, model="m", kind="reply", cost=5.0))
        writer = Writer()

        await wrapped_handler.wrapped(command(), context_for(database, writer, budget=1.0))

        assert writer.asked == []
        assert wrapped_handler.PAST_BUDGET in sent[0]
        assert "Most to say to the bot" in sent[0]
        assert await count(database, UsageRecord) == 7

    async def test_a_failed_write_up_still_posts_the_numbers(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)

        await wrapped_handler.wrapped(
            command(), context_for(database, Writer(LLMUnavailable("down")))
        )

        assert wrapped_handler.NO_PROSE in sent[0]
        assert "via" not in sent[0]
        async with database.session() as db:
            kinds = (await db.execute(select(UsageRecord.kind))).scalars().all()
        assert WRAPPED not in kinds

    async def test_a_failed_write_up_can_be_asked_for_again(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)
        writer = Writer(LLMUnavailable("down"))
        context = context_for(database, writer)

        await wrapped_handler.wrapped(command(), context)
        await wrapped_handler.wrapped(command(), context)

        assert len(writer.asked) == 2
        assert wrapped_handler.TOO_SOON not in sent

    async def test_without_a_check_model_the_primary_writes_it_alone(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)
        chain = Writer()
        context = context_for(database, chain)
        del context.application.bot_data[CHECK_CHAIN_KEY]
        context.application.bot_data[chat_handler.CHAIN_KEY] = chain

        await wrapped_handler.wrapped(command(), context)

        assert chain.restricted == ["m/primary"]
        assert len(chain.asked) == 1

    async def test_a_search_written_as_text_is_never_shown(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)

        await wrapped_handler.wrapped(
            command(), context_for(database, Writer('call:web_search{query: "helldivers"}'))
        )

        assert "web_search" not in sent[0]
        assert wrapped_handler.NO_PROSE in sent[0]
        # It was billed all the same.
        async with database.session() as db:
            kinds = (await db.execute(select(UsageRecord.kind))).scalars().all()
        assert WRAPPED in kinds

    async def test_once_an_hour_per_chat(self, database: Database, sent: list[str]) -> None:
        await seed(database)
        writer = Writer()
        context = context_for(database, writer)

        await wrapped_handler.wrapped(command(), context)
        await wrapped_handler.wrapped(command(), context)

        assert len(writer.asked) == 1
        assert sent[-1] == wrapped_handler.TOO_SOON

    async def test_an_empty_chat_spends_nothing_and_keeps_no_cooldown(
        self, database: Database, sent: list[str]
    ) -> None:
        writer = Writer()
        context = context_for(database, writer)

        await wrapped_handler.wrapped(command(), context)
        await wrapped_handler.wrapped(command(), context)

        assert sent == [wrapped_handler.NOTHING, wrapped_handler.NOTHING]
        assert writer.asked == []

    async def test_the_window_never_passes_what_history_keeps(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)
        writer = Writer()

        await wrapped_handler.wrapped(command(), context_for(database, writer, keep=30))

        assert "the last 30 days" in writer.asked[0][1]["content"]
        assert "Wrapped: the last 30 days" in sent[0]

    async def test_a_direct_chat_names_nobody(self, database: Database, sent: list[str]) -> None:
        await seed(database)

        await wrapped_handler.wrapped(command(Chat.PRIVATE), context_for(database, Writer()))

        assert "Awards" not in sent[0]


class TestASendThatFails:
    async def test_nothing_sent_frees_the_cooldown(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await seed(database)
        writer = Writer()
        context = context_for(database, writer)

        async def refused(message: Any, rendered: str, source: str) -> Any:
            raise NetworkError("down")

        monkeypatch.setattr(wrapped_handler, "reply_html", refused)
        await wrapped_handler.wrapped(command(), context)
        monkeypatch.setattr(wrapped_handler, "reply_html", AsyncMock())
        await wrapped_handler.wrapped(command(), context)

        # Asked again rather than told to scroll up for a recap never posted.
        assert wrapped_handler.TOO_SOON not in sent
        assert len(writer.asked) == 2

    async def test_a_recap_partly_sent_keeps_it(
        self, database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await seed(database)
        writer = Writer("A sentence about the chat. " * 400)
        context = context_for(database, writer)
        calls: list[str] = []

        async def second_refused(message: Any, rendered: str, source: str) -> Any:
            calls.append(rendered)
            if len(calls) > 1:
                raise NetworkError("down")
            return MagicMock()

        monkeypatch.setattr(wrapped_handler, "reply_html", second_refused)
        await wrapped_handler.wrapped(command(), context)
        await wrapped_handler.wrapped(command(), context)

        assert len(calls) == 2
        assert sent == [wrapped_handler.TOO_SOON]
        assert len(writer.asked) == 1


class TestTheQueries:
    async def test_reads_only_the_window_and_the_chat(self, database: Database) -> None:
        await seed(database)
        now = dt.datetime.now(tz=dt.UTC)
        old = now - dt.timedelta(days=120)
        async with database.session() as db:
            # Each table's rows from before the window and from another chat.
            for chat_id, when in ((GROUP, old), (5, now)):
                db.add(
                    StoredMessage(
                        chat_id=chat_id, role="user", content="x", speaker=SAM, created_at=when
                    )
                )
                db.add(Memory(chat_id=chat_id, user_id=7, name="Sam", text="x", created_at=when))
                db.add(
                    Reminder(
                        chat_id=chat_id,
                        user_id=7,
                        name="Sam",
                        text="x",
                        due_at=now + dt.timedelta(days=1),
                        created_at=when,
                    )
                )
                db.add(DailyNote(chat_id=chat_id, day=when.date(), text="- elsewhere"))
                db.add(
                    Quote(
                        chat_id=chat_id,
                        speaker_id=7,
                        name="Sam",
                        text="x",
                        said_at=when,
                        created_at=when,
                    )
                )
            db.add(ChatOptOut(chat_id=5, user_id=9))
        async with database.session() as db:
            found = await records.read(db, GROUP, since=now - dt.timedelta(days=90), now=now)
        assert len(found.messages) == 4
        assert [kind for _, kind in found.usage] == ["reply"] * 4
        assert found.began_before
        assert [note.text for note in found.notes] == ["- Planned a Helldivers night"]
        assert found.facts == [(9, "Alex")] and found.reminders == [(11, "Marlo")]
        assert found.quotes == [(7, "Sam"), (7, "Sam")]
        assert found.left_out == frozenset()

    async def test_a_new_chat_did_not_begin_before(self, database: Database) -> None:
        now = dt.datetime.now(tz=dt.UTC)
        async with database.session() as db:
            db.add(UsageRecord(chat_id=GROUP, model="m", kind="reply", created_at=now))
        async with database.session() as db:
            found = await records.read(db, GROUP, since=now - dt.timedelta(days=90), now=now)
        assert not found.began_before


class TestTheRouting:
    def test_wrapped_reaches_its_handler(self) -> None:
        """Asserted by which handler claims it: the text handler excludes commands."""
        routes = wiring.TestUpdatesAreRouted()
        app = bot.build(wiring.make_settings())
        update = routes.message(
            text="/wrapped",
            entities=(MessageEntity(type=MessageEntity.BOT_COMMAND, offset=0, length=8),),
        )
        assert update.message is not None
        update.message.set_bot(MagicMock(username="gptbot"))
        assert routes.claimed_by(app, update) == ["wrapped"]


class TestTheBudget:
    """The paragraph gets its own output budget, and a cut-off one is marked."""

    async def test_written_within_a_paragraphs_own_budget(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)
        writer = Writer()

        await wrapped_handler.wrapped(command(), context_for(database, writer))

        assert writer.max_tokens == recapping.MAX_TOKENS

    async def test_a_paragraph_stopped_for_length_is_marked_cut_short(
        self, database: Database, sent: list[str]
    ) -> None:
        """Never presented as whole: what arrived, then the mark, then the numbers."""
        await seed(database)
        writer = Writer("Three busy months of", finish_reason="length")

        await wrapped_handler.wrapped(command(), context_for(database, writer))

        mark = recapping.CUT_SHORT.strip()
        assert mark in sent[0]
        assert sent[0].index("Three busy months of") < sent[0].index(mark)
        assert sent[0].index(mark) < sent[0].index("via ")

    async def test_a_whole_paragraph_carries_no_mark(
        self, database: Database, sent: list[str]
    ) -> None:
        await seed(database)

        await wrapped_handler.wrapped(command(), context_for(database, Writer()))

        assert recapping.CUT_SHORT.strip() not in sent[0]


def _answered(model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"message": {"content": "Three busy months."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 9, "cost": 0.001},
        },
    )


@respx.mock
async def test_the_primary_alone_writes_within_the_paragraphs_budget(
    database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real chain and client: the primary's reply budget is not the recap's."""
    monkeypatch.setattr(wrapped_handler, "ModelChain", ModelChain)
    route = respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_answered("paid/primary"))
    await seed(database)
    async with httpx.AsyncClient() as client:
        chain = ModelChain(
            OpenRouterClient("k", client=client),
            chain=["paid/primary", "free/one:free"],
            max_tokens=4000,
        )
        context = context_for(database, Writer())
        del context.application.bot_data[CHECK_CHAIN_KEY]
        context.application.bot_data[chat_handler.CHAIN_KEY] = chain
        await wrapped_handler.wrapped(command(), context)

    body = json.loads(route.calls[0].request.content)
    assert body["models"] == ["paid/primary"]
    assert body["max_tokens"] == recapping.MAX_TOKENS


@respx.mock
async def test_on_the_check_chain_the_paragraph_gets_its_own_budget(
    database: Database, sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check chain's budget is sized for a few tokens of JSON, never a paragraph."""
    monkeypatch.setattr(wrapped_handler, "ModelChain", ModelChain)
    route = respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_answered("paid/check"))
    await seed(database)
    async with httpx.AsyncClient() as client:
        chain = ModelChain(
            OpenRouterClient("k", client=client), chain=["paid/primary"], max_tokens=2048
        )
        check = chain.checked_by("paid/check", effort="low", max_tokens=1000)
        context = context_for(database, Writer())
        context.application.bot_data[CHECK_CHAIN_KEY] = check
        await wrapped_handler.wrapped(command(), context)

    body = json.loads(route.calls[0].request.content)
    assert body["models"] == ["paid/check"]
    assert body["max_tokens"] == recapping.MAX_TOKENS
