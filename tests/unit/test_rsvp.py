"""/rsvp (Phase 37, PROJECT_PLAN.md 5.22): the request, the buttons, the close, the purge."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import select
from telegram import Chat, Message, Update, User
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter

from gptbot.chat import rsvp as asking
from gptbot.db import rsvps
from gptbot.db.models import Rsvp, RsvpAnswer, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands, memories
from gptbot.handlers import rsvp as handler
from tests.unit.test_reminders import ParsingChain, due_in, utcnow

GROUP = -1001
UTC = ZoneInfo("UTC")


def answered(user_id: int, name: str, choice: str) -> RsvpAnswer:
    return RsvpAnswer(rsvp_id=1, user_id=user_id, chat_id=GROUP, name=name, choice=choice)


def context_for(database: Database, chain: Any = None, args: list[str] | None = None) -> MagicMock:
    context = MagicMock()
    context.args = args or []
    context.bot.send_chat_action = AsyncMock()
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.CHAIN_KEY: chain if chain is not None else ParsingChain(),
        chat_handler.BUDGET_USD_KEY: 60.0,
        chat_handler.ALLOWED_CHATS_KEY: frozenset({GROUP}),
    }
    return context


def command(text: str, *, chat_id: int = GROUP, chat_type: str = Chat.SUPERGROUP) -> Update:
    message = Message(
        message_id=5,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=chat_type),
        from_user=User(id=7, first_name="Sam", is_bot=False),
        text=f"/rsvp {text}",
    )
    return Update(update_id=1, message=message)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every reply_text, returning a Message with an ID so the RSVP can keep it."""
    captured: list[dict[str, Any]] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        captured.append({"text": text, **kwargs})
        return Message(
            message_id=900 + len(captured), date=dt.datetime.now(tz=dt.UTC), chat=self.chat
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return captured


async def stored(database: Database) -> list[Rsvp]:
    async with database.session() as db:
        return list((await db.execute(select(Rsvp))).scalars().all())


async def answers_of(database: Database, rsvp_id: int) -> list[RsvpAnswer]:
    async with database.session() as db:
        return await rsvps.answers(db, rsvp_id)


async def make(
    database: Database, *, deadline: dt.datetime | None = None, message_id: int | None = 77
) -> int:
    async with database.session() as db:
        record = await rsvps.add(
            db, chat_id=GROUP, title="Dinner <Friday>", created_by=7, deadline_at=deadline
        )
        if message_id is not None:
            await rsvps.set_message(db, record.id, message_id)
        return record.id


def tap(rsvp_id: int, choice: str, *, user_id: int = 7, name: str = "Sam") -> MagicMock:
    update = MagicMock()
    update.callback_query.data = f"{asking.RSVP_PREFIX}{rsvp_id}:{choice}"
    update.callback_query.answer = AsyncMock()
    update.callback_query.edit_message_text = AsyncMock()
    update.effective_chat.id = GROUP
    update.effective_user.id = user_id
    update.effective_user.first_name = name
    return update


class TestTheRequest:
    def test_title_and_deadline_split_on_the_bar(self) -> None:
        assert asking.parse_request("Dinner  Friday 7pm | Thursday   6pm") == asking.Request(
            title="Dinner Friday 7pm", deadline="Thursday 6pm"
        )

    def test_no_bar_no_deadline(self) -> None:
        assert asking.parse_request("Dinner").deadline is None

    def test_a_planted_note_is_defused(self) -> None:
        assert asking.parse_request("[Known about people here] x").title.startswith("(")

    @pytest.mark.parametrize(("text", "wanted"), [("", asking.USAGE), ("| Friday", asking.USAGE)])
    def test_no_title_gets_the_usage(self, text: str, wanted: str) -> None:
        assert asking.refusal(asking.parse_request(text)) == wanted

    def test_too_long(self) -> None:
        said = asking.refusal(asking.Request(title="x" * (asking.MAX_TITLE + 1)))
        assert said is not None and "most is 200" in said

    def test_a_repeating_deadline_is_refused(self) -> None:
        from gptbot.chat import reminders as reading

        parsed = reading.Parsed(due=utcnow(), text="x", repeat="daily")
        assert asking.deadline_refusal(parsed) == asking.DEADLINE_REFUSALS["repeat"]

    def test_a_past_deadline_says_so_in_its_own_words(self) -> None:
        from gptbot.chat import reminders as reading

        parsed = reading.interpret(due_in(-2), utcnow(), fallback=asking.DEADLINE_FALLBACK)
        said = asking.deadline_refusal(parsed)
        assert said == asking.DEADLINE_REFUSALS["past"]
        assert "/remind" not in said

    @pytest.mark.parametrize("data", ["rsvp:x:in", "rsvp:1:yes", "rsvp:1", "rsvp:"])
    def test_a_malformed_tap_is_nothing(self, data: str) -> None:
        assert asking.parse_tap(data) is None

    def test_a_tap(self) -> None:
        assert asking.parse_tap("rsvp:12:maybe") == (12, "maybe")


class TestTheMessage:
    def test_names_under_their_answer_escaped(self) -> None:
        html = asking.render(
            "Dinner & drinks",
            [answered(1, "Sam", "in"), answered(2, "<b>Al</b>", "in"), answered(3, "Jo", "out")],
            deadline=None,
            zone=UTC,
        )
        assert "Dinner &amp; drinks" in html
        assert "<b>In</b> (2): Sam, &lt;b&gt;Al&lt;/b&gt;" in html
        assert "<b>Maybe</b> (0)" in html
        assert "<b>Out</b> (1): Jo" in html

    def test_a_crowd_is_capped(self) -> None:
        crowd = [answered(n, f"P{n}", "in") for n in range(asking.MAX_NAMES_SHOWN + 5)]
        html = asking.render("x", crowd, deadline=None, zone=UTC)
        assert "and 5 more" in html
        assert f"P{asking.MAX_NAMES_SHOWN + 1}" not in html

    def test_the_deadline_in_the_chats_zone(self) -> None:
        deadline = dt.datetime(2026, 12, 3, 18, 0, tzinfo=dt.UTC)
        html = asking.render("x", [], deadline=deadline, zone=ZoneInfo("Europe/London"))
        assert "Thu 3 Dec, 18:00 GMT" in html

    def test_the_deadline_is_drawn_in_each_readers_zone(self) -> None:
        deadline = dt.datetime(2026, 12, 3, 18, 0, tzinfo=dt.UTC)
        html = asking.render("x", [], deadline=deadline, zone=ZoneInfo("America/Chicago"))
        unix = int(deadline.timestamp())
        assert (
            f'Answer by <tg-time unix="{unix}" format="{asking.DEADLINE_FORMAT}">'
            "Thu 3 Dec, 12:00 CST</tg-time>." in html
        )

    def test_a_closed_one_carries_no_deadline_tag(self) -> None:
        deadline = dt.datetime(2026, 12, 3, 18, 0, tzinfo=dt.UTC)
        html = asking.render("x", [], deadline=deadline, zone=ZoneInfo("UTC"), closed=True)
        assert "tg-time" not in html

    def test_the_final_count(self) -> None:
        html = asking.final_count("Dinner", [answered(1, "Sam", "in"), answered(2, "Al", "maybe")])
        assert html.startswith("📅 <b>Dinner</b> has closed. 1 coming.")
        assert "<b>Maybe</b> (1): Al" in html


class TestTheButtons:
    def test_in_is_green_out_is_red_maybe_is_plain(self) -> None:
        [row] = asking.keyboard(5).to_dict()["inline_keyboard"]
        assert [(b["callback_data"], b.get("style")) for b in row] == [
            ("rsvp:5:in", "success"),
            ("rsvp:5:maybe", None),
            ("rsvp:5:out", "danger"),
        ]

    def test_closed_buttons_are_greyed_with_the_counts(self) -> None:
        answers = [answered(1, "Sam", "in"), answered(2, "Al", "in"), answered(3, "Jo", "out")]
        [row] = asking.closed_keyboard(answers).to_dict()["inline_keyboard"]
        assert [b["text"] for b in row] == ["✅ In (2)", "🤔 Maybe (0)", "❌ Out (1)"]
        for button in row:
            assert button["disabled"] == {}
            assert "callback_data" not in button and "style" not in button


class TestTheCommand:
    async def test_without_a_deadline_it_asks_no_model(
        self, database: Database, sent: list[dict[str, Any]]
    ) -> None:
        chain = ParsingChain()

        await handler.rsvp(
            command("Dinner Friday 7pm"), context_for(database, chain, ["Dinner", "Friday", "7pm"])
        )

        [record] = await stored(database)
        assert record.title == "Dinner Friday 7pm" and record.deadline_at is None
        assert record.telegram_message_id == 901
        assert chain.record["payloads"] == []
        assert sent[0]["parse_mode"] == "HTML"
        buttons = sent[0]["reply_markup"].inline_keyboard[0]
        assert [b.callback_data for b in buttons] == [
            f"rsvp:{record.id}:in",
            f"rsvp:{record.id}:maybe",
            f"rsvp:{record.id}:out",
        ]

    async def test_a_deadline_is_read_and_counted_as_spend(
        self, database: Database, sent: list[dict[str, Any]]
    ) -> None:
        chain = ParsingChain(due_in(24, text=asking.DEADLINE_FALLBACK))
        args = ["Dinner", "|", "tomorrow", "6pm"]

        await handler.rsvp(command(" ".join(args)), context_for(database, chain, args))

        [record] = await stored(database)
        assert record.deadline_at is not None
        # Only the deadline reached the model, never the title.
        asked = str(chain.record["payloads"][0])
        assert "tomorrow 6pm" in asked and "Dinner" not in asked
        async with database.session() as db:
            [row] = (await db.execute(select(UsageRecord))).scalars().all()
        assert row.kind == "rsvp"
        assert "Answer by" in sent[0]["text"]

    async def test_a_past_deadline_is_refused_and_nothing_kept(
        self, database: Database, sent: list[dict[str, Any]]
    ) -> None:
        chain = ParsingChain(due_in(-3, text=asking.DEADLINE_FALLBACK))
        args = ["Dinner", "|", "yesterday"]

        await handler.rsvp(command(" ".join(args)), context_for(database, chain, args))

        assert await stored(database) == []
        assert [message["text"] for message in sent] == [asking.DEADLINE_REFUSALS["past"]]

    async def test_a_model_that_fails_says_so(
        self, database: Database, sent: list[dict[str, Any]]
    ) -> None:
        args = ["Dinner", "|", "Friday"]

        await handler.rsvp(
            command(" ".join(args)), context_for(database, ParsingChain(fail=True), args)
        )

        assert await stored(database) == []
        assert sent[0]["text"] == asking.READ_FAILED

    @pytest.mark.parametrize(("chat_id", "chat_type"), [(7, Chat.PRIVATE), (-555, Chat.SUPERGROUP)])
    async def test_only_in_a_group_allowlisted_as_a_whole(
        self, database: Database, sent: list[dict[str, Any]], chat_id: int, chat_type: str
    ) -> None:
        await handler.rsvp(
            command("Dinner", chat_id=chat_id, chat_type=chat_type),
            context_for(database, args=["Dinner"]),
        )

        assert await stored(database) == []
        assert sent[0]["text"] == asking.GROUPS_ONLY

    async def test_a_message_that_cannot_be_sent_takes_the_rsvp_with_it(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(Message, "reply_text", AsyncMock(side_effect=Forbidden("kicked")))

        with pytest.raises(Forbidden):
            await handler.rsvp(command("Dinner"), context_for(database, args=["Dinner"]))

        assert await stored(database) == []


class TestTapping:
    async def test_a_tap_is_recorded_and_the_message_redrawn(self, database: Database) -> None:
        rsvp_id = await make(database)
        update = tap(rsvp_id, "in")

        await handler.on_rsvp_tap(update, context_for(database))

        [answer] = await answers_of(database, rsvp_id)
        assert (answer.user_id, answer.name, answer.choice) == (7, "Sam", "in")
        update.callback_query.answer.assert_awaited_once_with("In")
        redrawn = update.callback_query.edit_message_text.await_args
        assert "<b>In</b> (1): Sam" in redrawn.args[0]
        assert redrawn.kwargs["reply_markup"] is not None

    async def test_the_same_choice_again_takes_it_back(self, database: Database) -> None:
        rsvp_id = await make(database)
        await handler.on_rsvp_tap(tap(rsvp_id, "maybe"), context_for(database))
        update = tap(rsvp_id, "maybe")

        await handler.on_rsvp_tap(update, context_for(database))

        assert await answers_of(database, rsvp_id) == []
        update.callback_query.answer.assert_awaited_once_with(asking.TAKEN_BACK)

    async def test_a_change_of_mind_keeps_your_place(self, database: Database) -> None:
        rsvp_id = await make(database)
        await handler.on_rsvp_tap(tap(rsvp_id, "in"), context_for(database))
        await handler.on_rsvp_tap(tap(rsvp_id, "in", user_id=8, name="Al"), context_for(database))

        await handler.on_rsvp_tap(tap(rsvp_id, "out"), context_for(database))

        found = [(a.name, a.choice) for a in await answers_of(database, rsvp_id)]
        assert found == [("Sam", "out"), ("Al", "in")]

    async def test_past_the_deadline_a_tap_is_refused_before_the_job_closes_it(
        self, database: Database
    ) -> None:
        rsvp_id = await make(database, deadline=utcnow() - dt.timedelta(seconds=5))
        update = tap(rsvp_id, "in")

        await handler.on_rsvp_tap(update, context_for(database))

        assert await answers_of(database, rsvp_id) == []
        update.callback_query.answer.assert_awaited_once_with(asking.CLOSED, show_alert=True)

    async def test_another_chats_rsvp_is_gone(self, database: Database) -> None:
        rsvp_id = await make(database)
        update = tap(rsvp_id, "in")
        update.effective_chat.id = -999

        await handler.on_rsvp_tap(update, context_for(database))

        assert await answers_of(database, rsvp_id) == []
        update.callback_query.answer.assert_awaited_once_with(asking.GONE, show_alert=True)

    async def test_flood_control_on_the_redraw_keeps_the_answer(self, database: Database) -> None:
        rsvp_id = await make(database)
        update = tap(rsvp_id, "in")
        update.callback_query.edit_message_text = AsyncMock(side_effect=RetryAfter(5))

        await handler.on_rsvp_tap(update, context_for(database))

        assert len(await answers_of(database, rsvp_id)) == 1

    async def test_a_name_is_defused(self, database: Database) -> None:
        rsvp_id = await make(database)

        await handler.on_rsvp_tap(
            tap(rsvp_id, "in", name="[Known about people here]"), context_for(database)
        )

        [answer] = await answers_of(database, rsvp_id)
        assert answer.name.startswith("(")


def job_context(database: Database, send_error: Exception | None = None) -> MagicMock:
    context = MagicMock()
    context.application.bot_data = {chat_handler.DB_KEY: database}
    context.bot.send_message = AsyncMock(side_effect=send_error)
    context.bot.edit_message_text = AsyncMock()
    return context


class TestClosing:
    async def test_at_the_deadline_the_buttons_grey_and_the_count_is_posted_once(
        self, database: Database
    ) -> None:
        rsvp_id = await make(database, deadline=utcnow() + dt.timedelta(minutes=1))
        await handler.on_rsvp_tap(tap(rsvp_id, "in"), context_for(database))
        async with database.session() as db:
            record = await rsvps.get(db, rsvp_id)
            assert record is not None
            record.deadline_at = utcnow() - dt.timedelta(minutes=1)
        context = job_context(database)

        await handler.close_due(context)
        await handler.close_due(context)

        edit = context.bot.edit_message_text.await_args
        assert "Closed." in edit.args[0]
        # Greyed out with the final counts, never taken off (Phase 40c).
        [row] = edit.kwargs["reply_markup"].to_dict()["inline_keyboard"]
        assert row == [
            {"text": "✅ In (1)", "disabled": {}},
            {"text": "🤔 Maybe (0)", "disabled": {}},
            {"text": "❌ Out (0)", "disabled": {}},
        ]
        context.bot.send_message.assert_awaited_once()
        posted = context.bot.send_message.await_args.kwargs
        assert "has closed. 1 coming." in posted["text"]
        assert posted["reply_parameters"].message_id == 77
        [record] = await stored(database)
        assert record.closed_at is not None

    async def test_one_with_no_deadline_never_closes(self, database: Database) -> None:
        await make(database)
        context = job_context(database)

        await handler.close_due(context)

        context.bot.send_message.assert_not_awaited()

    async def test_not_yet(self, database: Database) -> None:
        await make(database, deadline=utcnow() + dt.timedelta(hours=1))
        context = job_context(database)

        await handler.close_due(context)

        context.bot.send_message.assert_not_awaited()

    @pytest.mark.parametrize("error", [RetryAfter(10), NetworkError("down")])
    async def test_slow_mode_or_the_network_waits_for_the_next_pass(
        self, database: Database, error: Exception
    ) -> None:
        await make(database, deadline=utcnow() - dt.timedelta(minutes=1))

        await handler.close_due(job_context(database, send_error=error))

        [record] = await stored(database)
        assert record.closed_at is None

    @pytest.mark.parametrize("error", [BadRequest("chat not found"), Forbidden("kicked")])
    async def test_a_chat_that_is_gone_is_closed_for_good(
        self, database: Database, error: Exception
    ) -> None:
        await make(database, deadline=utcnow() - dt.timedelta(minutes=1))

        await handler.close_due(job_context(database, send_error=error))

        [record] = await stored(database)
        assert record.closed_at is not None

    async def test_a_day_of_failures_is_given_up_on(self, database: Database) -> None:
        await make(database, deadline=utcnow() - dt.timedelta(days=2))

        await handler.close_due(job_context(database, send_error=NetworkError("down")))

        [record] = await stored(database)
        assert record.closed_at is not None

    async def test_after_a_supergroup_move_the_count_stands_alone(self, database: Database) -> None:
        """The message stayed in the old chat, so there is nothing to edit or reply to."""
        await make(database, deadline=utcnow() - dt.timedelta(minutes=1), message_id=None)
        context = job_context(database)

        await handler.close_due(context)

        context.bot.edit_message_text.assert_not_awaited()
        assert context.bot.send_message.await_args.kwargs["reply_parameters"] is None


class TestWhatIsKept:
    async def test_the_purge_takes_old_rsvps_and_their_answers(self, database: Database) -> None:
        rsvp_id = await make(database)
        await handler.on_rsvp_tap(tap(rsvp_id, "in"), context_for(database))
        context = MagicMock()
        context.application.bot_data = {
            chat_handler.DB_KEY: database,
            commands.HISTORY_KEEP_KEY: dt.timedelta(seconds=-1),
        }

        await commands.purge_history(context)

        assert await stored(database) == []
        assert await answers_of(database, rsvp_id) == []

    async def test_a_deadline_past_the_keep_window_waits_for_its_count(
        self, database: Database
    ) -> None:
        await make(database, deadline=utcnow() + dt.timedelta(days=200))
        context = MagicMock()
        context.application.bot_data = {
            chat_handler.DB_KEY: database,
            commands.HISTORY_KEEP_KEY: dt.timedelta(seconds=-1),
        }

        await commands.purge_history(context)

        assert len(await stored(database)) == 1

    async def test_forgetme_takes_back_your_answers(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rsvp_id = await make(database)
        await handler.on_rsvp_tap(tap(rsvp_id, "in"), context_for(database))
        await handler.on_rsvp_tap(tap(rsvp_id, "out", user_id=8, name="Al"), context_for(database))
        said = AsyncMock()
        monkeypatch.setattr(memories, "reply", said)
        update = command("x")
        assert update.message is not None
        context = context_for(database)

        await memories.forget_me(update, context)

        assert [a.user_id for a in await answers_of(database, rsvp_id)] == [8]
        assert "took back 1 of your RSVP answers" in said.await_args.args[1]
