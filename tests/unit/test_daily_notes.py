"""Phase 23: a few lines a day on what a chat discussed, and every way they go away."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from sqlalchemy import select, text

from gptbot import bot
from gptbot.chat import notes as noting
from gptbot.chat import recall as recollection
from gptbot.db import chatter, history, notes
from gptbot.db.models import NOTE, DailyNote, StoredMessage, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import notes as notes_job
from gptbot.handlers.chime import CHECK_CHAIN_KEY
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import BASE_URL, Completion, OpenRouterClient
from gptbot.llm.errors import LLMUnavailable
from tests.unit.test_search import make_settings

CHAT = -100
SAM, ALEX = "Sam (@sam, id 7)", "Alex (id 9)"
YESTERDAY = dt.datetime.now(tz=dt.UTC).date() - dt.timedelta(days=1)


async def say(database: Database, speaker: str | None, content: str, day: dt.date) -> None:
    async with database.session() as db:
        row = await history.append(
            db,
            chat_id=CHAT,
            role="user" if speaker else "assistant",
            content=f"{speaker}: {content}" if speaker else content,
            speaker=speaker,
        )
        await db.flush()
        row.created_at = dt.datetime.combine(day, dt.time(12), tzinfo=dt.UTC)


async def busy_day(database: Database, day: dt.date = YESTERDAY, *, who: str = SAM) -> None:
    for n in range(4):
        await say(database, who, f"anyone up for Helldivers {n} tonight?", day)
        await say(database, None, "Helldivers sounds fun", day)


class Writer:
    """Stands in for the chain the job writes with."""

    def __init__(
        self, answer: str | Exception = "- Planned a Helldivers night", finish_reason: str = "stop"
    ) -> None:
        self.answer = answer
        self.finish_reason = finish_reason
        self.asked: list[list[dict[str, str]]] = []
        self.max_tokens: int | None = None

    def with_max_tokens(self, max_tokens: int) -> Writer:
        self.max_tokens = max_tokens
        return self

    async def complete(self, messages: list[dict[str, str]], **_: Any) -> Completion:
        self.asked.append(messages)
        if isinstance(self.answer, Exception):
            raise self.answer
        return Completion(
            text=self.answer,
            model="m/writer",
            provider="P",
            prompt_tokens=900,
            completion_tokens=40,
            reasoning_tokens=0,
            cached_tokens=0,
            cost=0.002,
            finish_reason=self.finish_reason,
        )


def context_for(database: Database, writer: Writer, budget: float = 0.0) -> Any:
    from gptbot.handlers.chime import CHECK_CHAIN_KEY

    context = MagicMock()
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_USD_KEY: budget,
        CHECK_CHAIN_KEY: writer,
        notes_job.NOTES_MIN_KEY: 6,
    }
    return context


@pytest.fixture(autouse=True)
def writer_is_a_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notes_job, "ModelChain", Writer)


class TestTheTranscript:
    def rows(self) -> list[StoredMessage]:
        return [
            StoredMessage(id=1, chat_id=CHAT, role="user", content=f"{SAM}: hi all", speaker=SAM),
            StoredMessage(id=2, chat_id=CHAT, role="assistant", content="hello"),
            StoredMessage(id=3, chat_id=CHAT, role="user", content=f"{ALEX}: yo", speaker=ALEX),
            StoredMessage(id=4, chat_id=CHAT, role="user", content=f"{SAM}: again", speaker=SAM),
        ]

    def test_names_nobody(self) -> None:
        lines = noting.transcript(self.rows(), left_out=set())
        assert lines == ["Person 1: hi all", "Bot: hello", "Person 2: yo", "Person 1: again"]
        assert not any("Sam" in line or "Alex" in line for line in lines)

    def test_leaves_out_whoever_opted_out(self) -> None:
        lines = noting.transcript(self.rows(), left_out={9})
        assert "Person 2: yo" not in lines and len(lines) == 3

    def test_a_long_day_keeps_its_end(self) -> None:
        lines = [f"Person 1: message {n} " + "x" * 300 for n in range(400)]
        request = noting.request_for(YESTERDAY, lines)
        assert request.lines < 400
        assert "message 399" in request.messages[1]["content"]
        assert "message 0 " not in request.messages[1]["content"]

    def test_only_dash_lines_are_kept_and_none_keeps_nothing(self) -> None:
        assert noting.read_note("NONE") is None
        assert noting.read_note("Sure! Here you go:\n- Helldivers night\n- pizza\nthanks") == (
            "- Helldivers night\n- pizza"
        )
        assert noting.read_note("\n".join(f"- t{n}" for n in range(20))).count("\n") == 7


class TestTheJob:
    async def test_writes_yesterdays_note_and_counts_it(self, database: Database) -> None:
        await busy_day(database)
        writer = Writer()

        await notes_job.write_daily_notes(context_for(database, writer))

        async with database.session() as db:
            note = (await db.execute(select(DailyNote))).scalar_one()
            row = (await db.execute(select(UsageRecord))).scalar_one()
        assert (note.chat_id, note.day, note.text) == (
            CHAT,
            YESTERDAY,
            "- Planned a Helldivers night",
        )
        assert row.kind == NOTE and row.cost == pytest.approx(0.002)
        assert "Sam" not in writer.asked[0][1]["content"]

    async def test_once_per_day_even_when_nothing_was_worth_noting(
        self, database: Database
    ) -> None:
        await busy_day(database)
        writer = Writer("NONE")
        await notes_job.write_daily_notes(context_for(database, writer))
        await notes_job.write_daily_notes(context_for(database, writer))

        assert len(writer.asked) == 1
        async with database.session() as db:
            assert await notes.search(db, CHAT, [], since=YESTERDAY, until=YESTERDAY) == []

    async def test_a_quiet_day_gets_none(self, database: Database) -> None:
        await say(database, SAM, "hi", YESTERDAY)
        writer = Writer()
        await notes_job.write_daily_notes(context_for(database, writer))
        assert writer.asked == []

    async def test_past_the_budget_nothing_is_written(self, database: Database) -> None:
        await busy_day(database)
        async with database.session() as db:
            db.add(
                UsageRecord(
                    chat_id=CHAT,
                    model="m",
                    prompt_tokens=1,
                    completion_tokens=1,
                    cost=99.0,
                    kind="reply",
                    streamed=False,
                )
            )
        writer = Writer()
        await notes_job.write_daily_notes(context_for(database, writer, budget=60.0))
        assert writer.asked == []

    async def test_a_failed_write_is_tried_next_pass(self, database: Database) -> None:
        await busy_day(database)
        await notes_job.write_daily_notes(context_for(database, Writer(LLMUnavailable("down"))))
        writer = Writer()
        await notes_job.write_daily_notes(context_for(database, writer))
        assert len(writer.asked) == 1

    def test_on_only_when_switched_on(self) -> None:
        on = bot.build(make_settings(history_daily_notes=True))
        off = bot.build(make_settings())
        assert on.job_queue is not None and off.job_queue is not None
        assert any("write_daily_notes" in (j.name or "") for j in on.job_queue.jobs())
        assert not any("write_daily_notes" in (j.name or "") for j in off.job_queue.jobs())


async def noted(database: Database, day: dt.date, body: str = "- zygomorphic tournament") -> None:
    async with database.session() as db:
        await notes.add(db, CHAT, day, body)


async def index_bytes(database: Database) -> bytes:
    async with database.session() as db:
        rows = await db.execute(text("SELECT block FROM notes_fts_data"))
        return b"".join(block for (block,) in rows if block)


class TestFinding:
    async def test_by_word_and_by_period(self, database: Database) -> None:
        await noted(database, dt.date(2026, 10, 12), "- planned the kite war rematch")
        await noted(database, dt.date(2026, 11, 2), "- pizza toppings argued")
        async with database.session() as db:
            assert [n.day for n in await notes.search(db, CHAT, ["kite"])] == [
                dt.date(2026, 10, 12)
            ]
            october = await notes.search(
                db, CHAT, [], since=dt.date(2026, 10, 1), until=dt.date(2026, 10, 31)
            )
        assert [n.text for n in october] == ["- planned the kite war rematch"]

    def test_a_note_rides_the_recall_block_first(self) -> None:
        found = recollection.Found(
            words=("kite",),
            exchanges=(),
            notes=(notes.Note(dt.date(2026, 10, 12), "- planned the kite war rematch"),),
        )
        block = recollection.block(found, floor=None, cap=2000)
        assert block.text is not None and block.notes == 1
        assert "[12 Oct, what was discussed]\n- planned the kite war rematch" in block.text


class TestForgetting:
    async def test_forgetme_takes_the_notes_of_days_they_spoke_and_no_others(
        self, database: Database
    ) -> None:
        sam_day, other_day = dt.date(2026, 10, 12), dt.date(2026, 10, 13)
        await say(database, SAM, "hi", sam_day)
        await say(database, ALEX, "hi", other_day)
        await noted(database, sam_day)
        await noted(database, other_day, "- cooking")
        assert b"zygomorph" in await index_bytes(database)

        async with database.session() as db:
            removed = await notes.forget_speaker(db, CHAT, 7)

        assert removed == 1
        async with database.session() as db:
            left = [n.day for n in (await db.execute(select(DailyNote))).scalars()]
        assert left == [other_day]
        assert b"zygomorph" not in await index_bytes(database)

    async def test_reset_and_the_purge_take_them_with_the_conversation(
        self, database: Database
    ) -> None:
        await noted(database, dt.date(2026, 1, 2))
        async with database.session() as db:
            assert await notes.purge(db, before=dt.date(2026, 2, 1)) == 1
        await noted(database, dt.date(2026, 10, 12))
        async with database.session() as db:
            assert await notes.clear(db, CHAT) == 1
        assert b"zygomorph" not in await index_bytes(database)

    async def test_optout_takes_them_too(self, database: Database) -> None:
        await say(database, ALEX, "hi", dt.date(2026, 10, 12))
        await noted(database, dt.date(2026, 10, 12))
        async with database.session() as db:
            await chatter.opt_out(db, CHAT, 9)
            assert await notes.forget_speaker(db, CHAT, 9) == 1


def test_help_says_what_is_kept_only_when_notes_are_on() -> None:
    from gptbot.handlers import commands

    on = bot.build(make_settings(history_daily_notes=True))
    off = bot.build(make_settings())
    assert "few lines a day" in commands.help_text(on.bot_data)
    assert "few lines a day" not in commands.help_text(off.bot_data)


class TestTheHandlersDeleteThem:
    """Each command that promises a note goes, through the handler, not the store alone."""

    async def test_forgetme(self, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
        from unittest.mock import AsyncMock

        from telegram import Message

        from gptbot.handlers import memories
        from tests.unit.test_memories import command
        from tests.unit.test_memories import context_for as memories_context

        sent = AsyncMock()
        monkeypatch.setattr(Message, "reply_text", sent)
        day = dt.date(2026, 10, 12)
        async with database.session() as db:
            row = await history.append(
                db, chat_id=7, role="user", content=f"{SAM}: hi", speaker=SAM
            )
            await db.flush()
            row.created_at = dt.datetime.combine(day, dt.time(12), tzinfo=dt.UTC)
            await notes.add(db, 7, day, "- a tournament")

        await memories.forget_me(command("forgetme"), memories_context(database))

        async with database.session() as db:
            assert (await db.execute(select(DailyNote))).scalars().all() == []
        assert memories.NOTES_FORGOTTEN.format(notes=1) in sent.await_args.args[0]

    async def test_optout(self, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
        from unittest.mock import AsyncMock

        from telegram import Message

        from gptbot.handlers import monitor
        from tests.unit.test_monitor import GROUP, reply_command
        from tests.unit.test_monitor import SAM as SAM_USER
        from tests.unit.test_monitor import context_for as monitor_context

        monkeypatch.setattr(Message, "reply_text", AsyncMock())
        day = dt.date(2026, 10, 12)
        async with database.session() as db:
            row = await history.append(
                db, chat_id=GROUP, role="user", content=f"{SAM}: hi", speaker=SAM
            )
            await db.flush()
            row.created_at = dt.datetime.combine(day, dt.time(12), tzinfo=dt.UTC)
            await notes.add(db, GROUP, day, "- a tournament")

        await monitor.opt_out(
            reply_command("optout", about=SAM_USER), monitor_context(database, role="creator")
        )

        async with database.session() as db:
            assert (await db.execute(select(DailyNote))).scalars().all() == []

    async def test_reset_and_the_purge_job(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock

        from telegram import Chat, Message, Update, User

        from gptbot.handlers import commands

        monkeypatch.setattr(Message, "reply_text", AsyncMock())
        await noted(database, dt.date(2026, 10, 12))
        reset = Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=CHAT, type=Chat.SUPERGROUP),
            from_user=User(id=7, first_name="Sam", is_bot=False),
            text="/reset",
        )
        context = MagicMock()
        context.application.bot_data = {chat_handler.DB_KEY: database}
        await commands.reset(Update(update_id=1, message=reset), context)
        async with database.session() as db:
            assert (await db.execute(select(DailyNote))).scalars().all() == []

        await noted(database, dt.date(2020, 1, 2))
        context.application.bot_data[commands.HISTORY_KEEP_KEY] = dt.timedelta(days=90)
        await commands.purge_history(context)
        async with database.session() as db:
            assert (await db.execute(select(DailyNote))).scalars().all() == []


class TestBothRecallPathsReadThem:
    async def test_the_turn_carries_a_matching_note(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock

        from telegram import Message

        from tests.unit.test_memory_integration import RecordingChain, message
        from tests.unit.test_memory_integration import context_for as turn_context

        monkeypatch.setattr(Message, "reply_text", AsyncMock())
        async with database.session() as db:
            await notes.add(db, 7, dt.date(2026, 10, 12), "- planned the zygomorphic tournament")
        chain = RecordingChain()
        context = turn_context(chain, database)
        context.application.bot_data[chat_handler.RECALL_KEY] = 2000

        await chat_handler.respond(message("how did the zygomorphic tournament go?"), context)

        assert "planned the zygomorphic tournament" in str(chain.payloads[-1][-1]["content"])

    async def test_search_history_finds_a_note(self, database: Database) -> None:
        import httpx

        from gptbot.llm.catalogue import Catalogue
        from gptbot.llm.chain import ModelChain
        from gptbot.llm.client import OpenRouterClient
        from gptbot.llm.history import HistoryRequest
        from gptbot.llm.spend import Wall

        async with database.session() as db:
            await notes.add(db, 7, dt.date(2026, 10, 12), "- planned the zygomorphic tournament")
        turn = MagicMock()
        turn.wall = Wall(spent=0.0, limit=60.0)
        bot_data = {
            chat_handler.DB_KEY: database,
            chat_handler.RECALL_KEY: 2000,
            chat_handler.CATALOGUE_KEY: Catalogue("k", max_input_price=4, max_output_price=10),
        }
        chain = chat_handler._with_history(  # noqa: SLF001
            ModelChain(
                OpenRouterClient("k", client=httpx.AsyncClient()), chain=["m"], max_tokens=900
            ),
            bot_data,
            turn,
            7,
            before=None,
        )
        assert chain._history is not None  # noqa: SLF001
        found = await chain._history(HistoryRequest("zygomorphic"))  # noqa: SLF001
        assert found is not None and "zygomorphic tournament" in found


class TestTheFixes:
    def test_the_bots_answer_to_someone_left_out_goes_with_them(self) -> None:
        rows = [
            StoredMessage(
                id=1, chat_id=CHAT, role="user", content=f"{ALEX}: my secret", speaker=ALEX
            ),
            StoredMessage(id=2, chat_id=CHAT, role="assistant", content="about your secret..."),
            StoredMessage(id=3, chat_id=CHAT, role="user", content=f"{SAM}: hi", speaker=SAM),
            StoredMessage(id=4, chat_id=CHAT, role="assistant", content="hello"),
        ]
        assert noting.transcript(rows, left_out={9}) == ["Person 1: hi", "Bot: hello"]

    async def test_quiet_days_never_hide_a_real_note(self, database: Database) -> None:
        await noted(database, dt.date(2026, 10, 1), "- the real one")
        for day in range(2, 9):
            await noted(database, dt.date(2026, 10, day), "-")
        async with database.session() as db:
            found = await notes.search(
                db, CHAT, [], since=dt.date(2026, 10, 1), until=dt.date(2026, 10, 31)
            )
        assert [n.text for n in found] == ["- the real one"]

    def test_notes_take_at_most_a_third_of_a_turns_recall(self) -> None:
        big = "\n".join(f"- topic {n} " + "x" * 150 for n in range(8))
        found = recollection.Found(
            words=("x",),
            exchanges=(),
            notes=tuple(notes.Note(dt.date(2026, 10, d), big) for d in range(1, 4)),
        )
        per_turn = recollection.block(found, floor=None, cap=2000)
        asked = recollection.block(found, floor=None, cap=2000, notes_cap=2000)
        assert per_turn.notes < asked.notes
        assert per_turn.notes <= 1


class TestTheBudget:
    """A note gets its own output budget, and a cut-off one keeps only finished lines."""

    def test_a_cut_off_answer_drops_its_unfinished_line(self) -> None:
        answer = "- Planned a Helldivers night\n- Pizza at Luigi's on Fri"
        assert noting.read_note(answer, cut_short=True) == "- Planned a Helldivers night"
        # Not cut short, the same text is kept whole.
        assert noting.read_note(answer) == answer

    def test_a_line_a_newline_ended_was_finished(self) -> None:
        answer = "- Planned a Helldivers night\n- Pizza at Luigi's\n"
        assert noting.read_note(answer, cut_short=True) == (
            "- Planned a Helldivers night\n- Pizza at Luigi's"
        )

    def test_a_cut_off_answer_with_no_finished_line_keeps_nothing(self) -> None:
        assert noting.read_note("- Planned a Helldiv", cut_short=True) is None

    async def test_written_within_a_notes_own_budget(self, database: Database) -> None:
        await busy_day(database)
        writer = Writer()

        await notes_job.write_daily_notes(context_for(database, writer))

        assert writer.max_tokens == noting.MAX_TOKENS

    async def test_a_cut_off_note_keeps_its_finished_lines(self, database: Database) -> None:
        await busy_day(database)
        writer = Writer("- Planned a Helldivers night\n- Pizza at Lu", finish_reason="length")

        await notes_job.write_daily_notes(context_for(database, writer))

        async with database.session() as db:
            note = (await db.execute(select(DailyNote))).scalar_one()
        assert note.text == "- Planned a Helldivers night"

    async def test_a_cut_off_note_with_nothing_finished_marks_the_day_done(
        self, database: Database
    ) -> None:
        """Not retried: a retry at the same budget would most likely stop again, billed."""
        await busy_day(database)
        writer = Writer("- Planned a Helldiv", finish_reason="length")

        await notes_job.write_daily_notes(context_for(database, writer))
        await notes_job.write_daily_notes(context_for(database, writer))

        async with database.session() as db:
            note = (await db.execute(select(DailyNote))).scalar_one()
        assert note.text == "-"
        assert len(writer.asked) == 1


def _answered(model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [
                {"message": {"content": "- Planned a Helldivers night"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 300, "completion_tokens": 9, "cost": 0.001},
        },
    )


@respx.mock
async def test_the_primary_alone_writes_within_the_notes_budget(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real chain and client: the primary's reply budget is not the note's."""
    monkeypatch.setattr(notes_job, "ModelChain", ModelChain)
    route = respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_answered("paid/primary"))
    await busy_day(database)
    async with httpx.AsyncClient() as client:
        chain = ModelChain(
            OpenRouterClient("k", client=client),
            chain=["paid/primary", "free/one:free"],
            max_tokens=4000,
        )
        context = context_for(database, Writer())
        del context.application.bot_data[CHECK_CHAIN_KEY]
        context.application.bot_data[chat_handler.CHAIN_KEY] = chain
        await notes_job.write_daily_notes(context)

    body = json.loads(route.calls[0].request.content)
    assert body["models"] == ["paid/primary"]
    assert body["max_tokens"] == noting.MAX_TOKENS


@respx.mock
async def test_on_the_check_chain_the_note_gets_its_own_budget(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check chain's budget is sized for a few tokens of JSON, never a note."""
    monkeypatch.setattr(notes_job, "ModelChain", ModelChain)
    route = respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_answered("paid/check"))
    await busy_day(database)
    async with httpx.AsyncClient() as client:
        chain = ModelChain(
            OpenRouterClient("k", client=client), chain=["paid/primary"], max_tokens=2048
        )
        check = chain.checked_by("paid/check", effort="low", max_tokens=1000)
        await notes_job.write_daily_notes(context_for(database, check))  # type: ignore[arg-type]

    body = json.loads(route.calls[0].request.content)
    assert body["models"] == ["paid/check"]
    assert body["max_tokens"] == noting.MAX_TOKENS
