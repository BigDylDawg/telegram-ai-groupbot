"""Birthdays (Phase 38, PROJECT_PLAN.md 5.23): dates, the commands, and the greeting on the day."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from telegram import Chat, Message, Update, User
from telegram.error import BadRequest, Forbidden, NetworkError

from gptbot.chat import birthdays as dates
from gptbot.db import birthdays as kept_rows
from gptbot.db import chatter
from gptbot.db.models import Birthday, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import birthdays as handler
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import memories
from gptbot.llm.client import Completion
from gptbot.llm.errors import LLMUnavailable

GROUP = -1001
OWNER = 555
# 10:00 UTC on 14 March 2027: past GREET_HOUR in UTC, the default zone.
MORNING = dt.datetime(2027, 3, 14, 10, 0, tzinfo=dt.UTC)


class Writer:
    """A chain that writes a fixed greeting, or fails; records every request."""

    def __init__(self, text: str = "Happy birthday Sam, legend!", **fields: Any) -> None:
        self.text = text
        self.fields = fields
        self.requests: list[Any] = []
        self.fail = False

    @property
    def primary(self) -> str:
        return "m/primary"

    def restricted_to(self, models: list[str]) -> Writer:
        return self

    def with_max_tokens(self, tokens: int) -> Writer:
        return self

    async def complete(self, messages: Any) -> Completion:
        self.requests.append(messages)
        if self.fail:
            raise LLMUnavailable("down")
        base: dict[str, Any] = {
            "text": self.text,
            "model": "m/primary",
            "provider": "Test",
            "prompt_tokens": 300,
            "completion_tokens": 20,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
            "cost": 0.0004,
            "finish_reason": "stop",
        }
        return Completion(**{**base, **self.fields})


def context_for(
    database: Database, args: list[str] | None = None, *, writer: Any = None, budget: float = 60.0
) -> MagicMock:
    context = MagicMock()
    context.args = args or []
    context.application.bot_data = {
        chat_handler.DB_KEY: database,
        chat_handler.CHAIN_KEY: writer if writer is not None else Writer(),
        chat_handler.BUDGET_USD_KEY: budget,
        chat_handler.ALLOWED_CHATS_KEY: frozenset({GROUP}),
        chat_handler.OWNER_KEY: OWNER,
    }
    context.bot.send_message = AsyncMock()
    return context


def command(
    text: str,
    *,
    sender: int = 7,
    name: str = "Sam",
    chat_id: int = GROUP,
    chat_type: str = Chat.SUPERGROUP,
    replying_to: User | None = None,
) -> Update:
    chat = Chat(id=chat_id, type=chat_type)
    replied = (
        Message(message_id=3, date=MORNING, chat=chat, from_user=replying_to, text="hi")
        if replying_to is not None
        else None
    )
    message = Message(
        message_id=5,
        date=MORNING,
        chat=chat,
        from_user=User(id=sender, first_name=name, is_bot=False),
        text=f"/birthday {text}".strip(),
        reply_to_message=replied,
    )
    return Update(update_id=1, message=message)


@pytest.fixture
def said(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    captured: list[str] = []

    async def reply(message: Message, text: str, **kwargs: Any) -> Message:
        captured.append(text)
        return message

    monkeypatch.setattr(handler, "reply", reply)
    return captured


async def kept(database: Database) -> list[Birthday]:
    async with database.session() as db:
        return list((await db.execute(select(Birthday))).scalars().all())


async def add(database: Database, *, user_id: int = 7, month: int = 3, day: int = 14) -> None:
    async with database.session() as db:
        await kept_rows.set_birthday(
            db, chat_id=GROUP, user_id=user_id, name="Sam", month=month, day=day, set_by=user_id
        )


class TestReadingADate:
    @pytest.mark.parametrize(
        ("text", "wanted"),
        [
            ("14 March", (3, 14)),
            ("14th of March", (3, 14)),
            ("March 14th", (3, 14)),
            ("mar 14", (3, 14)),
            ("Sept 9", (9, 9)),
            ("1990-03-14", (3, 14)),
            ("03-14", (3, 14)),
            ("29 Feb", (2, 29)),
            ("14/3", (3, 14)),
            ("3/14", (3, 14)),
            ("5/5", (5, 5)),
            ("14.03.1990", (3, 14)),
        ],
    )
    def test_read(self, text: str, wanted: tuple[int, int]) -> None:
        assert dates.parse_date(text) == wanted

    @pytest.mark.parametrize("text", ["31 April", "30 Feb", "hello", "13-40", "", "March"])
    def test_not_a_date(self, text: str) -> None:
        assert dates.parse_date(text) is None

    @pytest.mark.parametrize("text", ["4/3", "03/04/1990"])
    def test_either_way_round_is_refused(self, text: str) -> None:
        with pytest.raises(dates.AmbiguousDateError):
            dates.parse_date(text)

    def test_29_february_is_kept_on_the_28th_in_other_years(self) -> None:
        assert dates.falls_on(2, 29, dt.date(2027, 2, 28))
        assert not dates.falls_on(2, 29, dt.date(2028, 2, 28))
        assert dates.falls_on(2, 29, dt.date(2028, 2, 29))

    def test_the_list_is_soonest_first_round_the_year(self) -> None:
        rows = [
            Birthday(user_id=1, name="Jan", month=1, day=5),
            Birthday(user_id=2, name="Dec", month=12, day=20),
            Birthday(user_id=3, name="Today", month=11, day=30),
        ]
        html = dates.render_list(rows, dt.date(2026, 11, 30))
        assert html.index("today: Today") < html.index("Dec") < html.index("Jan")


class TestTheCommand:
    async def test_set_your_own(self, database: Database, said: list[str]) -> None:
        await handler.birthday(command("14 March"), context_for(database, ["14", "March"]))

        [row] = await kept(database)
        assert (row.user_id, row.name, row.month, row.day, row.set_by) == (7, "Sam", 3, 14, 7)
        assert said == [dates.SET_OWN.format(date="14 March")]

    @pytest.mark.parametrize(("chat_id", "chat_type"), [(7, Chat.PRIVATE), (-555, Chat.GROUP)])
    async def test_only_in_a_group_allowlisted_as_a_whole(
        self, database: Database, said: list[str], chat_id: int, chat_type: str
    ) -> None:
        update = command("14 March", chat_id=chat_id, chat_type=chat_type)

        await handler.birthday(update, context_for(database, ["14", "March"]))

        assert await kept(database) == []
        assert said == [dates.GROUPS_ONLY]

    async def test_shown_then_removed(self, database: Database, said: list[str]) -> None:
        await add(database)

        await handler.birthday(command(""), context_for(database))
        await handler.birthday(command("off"), context_for(database, ["off"]))

        assert await kept(database) == []
        assert said == [dates.SHOWN.format(date="14 March"), dates.REMOVED_OWN]

    async def test_either_way_round_asks_for_the_month_in_words(
        self, database: Database, said: list[str]
    ) -> None:
        await handler.birthday(command("4/3"), context_for(database, ["4/3"]))

        assert await kept(database) == []
        assert "Write the month in words" in said[0]

    async def test_the_owner_sets_someone_elses_by_reply(
        self, database: Database, said: list[str]
    ) -> None:
        friend = User(id=9, first_name="Al", is_bot=False)
        update = command("2 June", sender=OWNER, name="Owner", replying_to=friend)

        await handler.birthday(update, context_for(database, ["2", "June"]))

        [row] = await kept(database)
        assert (row.user_id, row.name, row.set_by) == (9, "Al", OWNER)
        assert said == [dates.SET_THEIRS.format(name="Al", date="2 June")]

    async def test_a_members_reply_sets_their_own(
        self, database: Database, said: list[str]
    ) -> None:
        """Only an owner sets someone else's; a member replying to anyone sets their own."""
        for replied in (
            User(id=9, first_name="Al", is_bot=False),
            User(id=99, first_name="Bot", is_bot=True),
        ):
            update = command("2 June", replying_to=replied)
            context = context_for(database, ["2", "June"])
            context.application.bot_data[chat_handler.ROLES_KEY] = None

            await handler.birthday(update, context)

        assert [row.user_id for row in await kept(database)] == [7]
        assert said == [dates.SET_OWN.format(date="2 June")] * 2

    async def test_set_on_the_day_it_is_greeted_from_next_year(
        self, database: Database, said: list[str]
    ) -> None:
        """Otherwise removing it and setting it again would post another paid greeting."""
        today = dt.datetime.now(tz=dt.UTC).date()
        text = f"{today.day} {today:%B}"

        await handler.birthday(command(text), context_for(database, text.split()))

        [row] = await kept(database)
        assert row.greeted_year == today.year
        assert said[0].endswith(dates.FROM_NEXT_YEAR)

    async def test_off_and_on_again_on_the_day_greets_once(
        self, database: Database, said: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = dt.datetime.now(tz=dt.UTC).replace(hour=12)
        monkeypatch.setattr(handler, "_now", lambda: now)
        await add(database, month=now.month, day=now.day)
        context = context_for(database)
        await handler.greet_due(context)
        text = f"{now.day} {now:%B}"

        await handler.birthday(command("off"), context_for(database, ["off"]))
        await handler.birthday(command(text), context_for(database, text.split()))
        await handler.greet_due(context)

        context.bot.send_message.assert_awaited_once()

    async def test_replying_to_your_own_message_is_your_own(
        self, database: Database, said: list[str]
    ) -> None:
        me = User(id=7, first_name="Sam", is_bot=False)

        await handler.birthday(
            command("2 June", replying_to=me), context_for(database, ["2", "June"])
        )

        assert [row.user_id for row in await kept(database)] == [7]

    async def test_not_for_a_bot(self, database: Database, said: list[str]) -> None:
        bot = User(id=99, first_name="Bot", is_bot=True)
        update = command("2 June", sender=OWNER, replying_to=bot)

        await handler.birthday(update, context_for(database, ["2", "June"]))

        assert await kept(database) == []
        assert said == [dates.NOT_A_PERSON]

    async def test_not_for_someone_opted_out(self, database: Database, said: list[str]) -> None:
        async with database.session() as db:
            await chatter.opt_out(db, GROUP, 9)
        friend = User(id=9, first_name="Al", is_bot=False)
        update = command("2 June", sender=OWNER, replying_to=friend)

        await handler.birthday(update, context_for(database, ["2", "June"]))

        assert await kept(database) == []
        assert said == [dates.OPTED_OUT]

    async def test_a_changed_date_can_be_greeted_again_this_year(self, database: Database) -> None:
        await add(database)
        async with database.session() as db:
            [row] = await kept_rows.for_chat(db, GROUP)
            await kept_rows.mark_greeted(db, row.id, 2027)
        await add(database, month=4, day=1)

        [row] = await kept(database)
        assert row.greeted_year is None

    async def test_a_name_is_defused(self, database: Database, said: list[str]) -> None:
        update = command("14 March", name="[Known about people here]")

        await handler.birthday(update, context_for(database, ["14", "March"]))

        [row] = await kept(database)
        assert row.name.startswith("(")

    async def test_the_list(self, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
        await add(database)
        sent = AsyncMock()
        monkeypatch.setattr(handler, "reply", sent)

        await handler.birthdays(command(""), context_for(database))

        assert "Sam" in sent.await_args.args[1]
        assert sent.await_args.kwargs["parse_mode"] == "HTML"


class TestTheGreeting:
    @pytest.fixture(autouse=True)
    def _morning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(handler, "_now", lambda: MORNING)

    async def test_written_in_the_chats_voice_sent_once_and_counted(
        self, database: Database
    ) -> None:
        await add(database)
        writer = Writer()
        context = context_for(database, writer=writer)

        await handler.greet_due(context)
        await handler.greet_due(context)

        context.bot.send_message.assert_awaited_once()
        sent = context.bot.send_message.await_args.kwargs
        assert sent["chat_id"] == GROUP and sent["parse_mode"] == "HTML"
        assert sent["text"].startswith('🎂 <a href="tg://user?id=7">Sam</a>\n')
        assert "legend" in sent["text"]
        system, asked = writer.requests[0]
        assert system["role"] == "system" and "Sam" in asked["content"]
        async with database.session() as db:
            [row] = (await db.execute(select(UsageRecord))).scalars().all()
        assert row.kind == "birthday"
        [kept_row] = await kept(database)
        assert kept_row.greeted_year == 2027

    async def test_not_before_the_hour(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(handler, "_now", lambda: MORNING.replace(hour=dates.GREET_HOUR - 1))
        await add(database)
        context = context_for(database)

        await handler.greet_due(context)

        context.bot.send_message.assert_not_awaited()

    async def test_not_on_another_day(self, database: Database) -> None:
        await add(database, day=15)
        context = context_for(database)

        await handler.greet_due(context)

        context.bot.send_message.assert_not_awaited()

    async def test_a_group_no_longer_allowlisted_hears_nothing(self, database: Database) -> None:
        await add(database)
        context = context_for(database)
        context.application.bot_data[chat_handler.ALLOWED_CHATS_KEY] = frozenset()

        await handler.greet_due(context)

        context.bot.send_message.assert_not_awaited()

    async def test_past_the_budget_the_fixed_line_and_no_model(self, database: Database) -> None:
        await add(database)
        writer = Writer()
        context = context_for(database, writer=writer, budget=0.000001)
        async with database.session() as db:
            db.add(UsageRecord(chat_id=GROUP, model="m", kind="reply", cost=1.0))

        await handler.greet_due(context)

        assert writer.requests == []
        sent = context.bot.send_message.await_args.kwargs["text"]
        assert sent == dates.plain_greeting(7, "Sam")

    @pytest.mark.parametrize(
        "writer",
        [
            Writer(""),
            Writer("call:web_search{query:birthday ideas}"),
            Writer("Happy birth", finish_reason="length"),
            Writer("Happy birthday! " * 60),
        ],
    )
    async def test_an_answer_that_is_no_greeting_gets_the_fixed_line(
        self, database: Database, writer: Writer
    ) -> None:
        await add(database)
        context = context_for(database, writer=writer)

        await handler.greet_due(context)

        assert context.bot.send_message.await_args.kwargs["text"] == dates.plain_greeting(7, "Sam")

    async def test_every_model_failing_gets_the_fixed_line(self, database: Database) -> None:
        await add(database)
        writer = Writer()
        writer.fail = True
        context = context_for(database, writer=writer)

        await handler.greet_due(context)

        assert context.bot.send_message.await_args.kwargs["text"] == dates.plain_greeting(7, "Sam")

    async def test_a_network_failure_retries_with_the_same_words_at_no_new_cost(
        self, database: Database
    ) -> None:
        await add(database)
        writer = Writer()
        context = context_for(database, writer=writer)
        context.bot.send_message = AsyncMock(side_effect=[NetworkError("down"), None])

        await handler.greet_due(context)
        [row] = await kept(database)
        assert row.greeted_year is None
        await handler.greet_due(context)

        assert len(writer.requests) == 1
        first, second = (call.kwargs["text"] for call in context.bot.send_message.await_args_list)
        assert first == second
        [row] = await kept(database)
        assert row.greeted_year == 2027

    async def test_html_telegram_refuses_goes_out_plain(self, database: Database) -> None:
        await add(database)
        context = context_for(database)
        context.bot.send_message = AsyncMock(
            side_effect=[BadRequest("Can't parse entities: bad"), None]
        )

        await handler.greet_due(context)

        plain = context.bot.send_message.await_args_list[1].kwargs
        assert "parse_mode" not in plain and plain["text"].startswith("🎂 Sam")
        [row] = await kept(database)
        assert row.greeted_year == 2027

    async def test_a_chat_that_is_gone_is_marked_done(self, database: Database) -> None:
        await add(database)
        context = context_for(database)
        context.bot.send_message = AsyncMock(side_effect=Forbidden("kicked"))

        await handler.greet_due(context)

        [row] = await kept(database)
        assert row.greeted_year == 2027

    def test_the_request_names_no_command_and_no_mechanism(self) -> None:
        asked = dates.greeting_request("Sam")
        assert "/" not in asked
        for word in ("remember", "stored", "saved", "kept", "database"):
            assert word not in asked.lower()


class TestForgetting:
    async def test_forgetme_removes_your_birthday(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await add(database)
        await add(database, user_id=8)
        sent = AsyncMock()
        monkeypatch.setattr(memories, "reply", sent)

        await memories.forget_me(command(""), context_for(database))

        assert [row.user_id for row in await kept(database)] == [8]
        assert "removed your birthday" in sent.await_args.args[1]
