"""Reminders: reading a request, storing it, cancelling it, and sending it on time."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx
from sqlalchemy import select
from telegram import Chat, Message, Update, User
from telegram.error import BadRequest, ChatMigrated, Forbidden, TimedOut

from gptbot.chat import reminders as reading
from gptbot.core.identity import RoleCache
from gptbot.db import preferences, reminders
from gptbot.db.models import Reminder, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import reminders as handler
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.client import BASE_URL, Completion
from gptbot.llm.errors import LLMUnavailable

NOW = dt.datetime(2026, 9, 15, 22, 0, tzinfo=dt.UTC)
MODELS_URL = f"{BASE_URL}/models"


def utcnow() -> dt.datetime:
    return dt.datetime.now(tz=dt.UTC).replace(microsecond=0)


def due_in(hours: float, text: str = "call mum") -> str:
    return f'{{"due": "{(utcnow() + dt.timedelta(hours=hours)).isoformat()}", "text": "{text}"}}'


class TestInterpret:
    def test_a_good_reply_becomes_a_reminder(self) -> None:
        parsed = reading.interpret('{"due": "2026-09-16T17:00:00+00:00", "text": "call mum"}', NOW)
        assert parsed.error is None
        assert parsed.due == dt.datetime(2026, 9, 16, 17, 0, tzinfo=dt.UTC)
        assert parsed.text == "call mum"

    def test_a_code_fence_around_it_is_fine(self) -> None:
        reply = '```json\n{"due": "2026-09-16T17:00:00Z", "text": "call mum"}\n```'
        assert reading.interpret(reply, NOW).text == "call mum"

    def test_another_offset_is_converted_to_utc(self) -> None:
        parsed = reading.interpret('{"due": "2026-09-16T19:00:00+02:00", "text": "x"}', NOW)
        assert parsed.due == dt.datetime(2026, 9, 16, 17, 0, tzinfo=dt.UTC)

    def test_a_time_without_an_offset_is_read_as_utc(self) -> None:
        """Never as the server's local time."""
        parsed = reading.interpret('{"due": "2026-09-16T17:00:00", "text": "x"}', NOW)
        assert parsed.due == dt.datetime(2026, 9, 16, 17, 0, tzinfo=dt.UTC)

    def test_the_models_own_reason_is_passed_on(self) -> None:
        parsed = reading.interpret('{"error": "no time was given."}', NOW)
        assert parsed.due is None
        assert parsed.error is not None
        assert "no time was given" in parsed.error

    @pytest.mark.parametrize(
        "reply",
        [
            "Sure, I will remind you!",
            "{not json}",
            "[1, 2]",
            '{"due": 5, "text": "x"}',
            '{"due": "tomorrow", "text": "x"}',
            '{"due": "2026-09-16T17:00:00Z", "text": 5}',
        ],
    )
    def test_anything_unreadable_is_refused(self, reply: str) -> None:
        assert reading.interpret(reply, NOW).error == reading.UNREADABLE

    @pytest.mark.parametrize("text", ["null", '"   "', '"null"'])
    def test_a_time_with_nothing_to_remind_of_asks_for_it(self, text: str) -> None:
        reply = f'{{"due": "2026-09-16T17:00:00Z", "text": {text}}}'
        assert reading.interpret(reply, NOW).error == reading.NOTHING_NAMED

    def test_with_a_fallback_nothing_named_becomes_the_replied_text(self) -> None:
        parsed = reading.interpret(
            '{"due": "2026-09-16T17:00:00Z", "text": null}', NOW, fallback="book  the\ntable"
        )
        assert parsed.error is None
        assert parsed.text == "book the table"

    def test_the_requests_own_text_wins_over_the_fallback(self) -> None:
        parsed = reading.interpret(
            '{"due": "2026-09-16T17:00:00Z", "text": "call mum"}', NOW, fallback="book a table"
        )
        assert parsed.text == "call mum"

    def test_the_parser_is_told_to_leave_text_null_rather_than_invent_one(self) -> None:
        assert '"text" is null: never make one up' in " ".join(reading.PARSER_PROMPT.split())

    @pytest.mark.parametrize(
        ("error", "kind"),
        [
            (reading.TOO_FAR, "too_far"),
            (reading.UNSUPPORTED_REPEAT, "repeat"),
            (reading.TOO_FREQUENT, "too_frequent"),
            (reading.ENDS_TOO_SOON, "ends_early"),
            (reading.NOTHING_NAMED, "no_what"),
            (reading.IN_THE_PAST.format(zone="Europe/London"), "past"),
            (reading.UNREADABLE, "unreadable"),
            ("I could not work out when that should be (anything at all).", "unreadable"),
        ],
    )
    def test_every_refusal_has_a_kind(self, error: str, kind: str) -> None:
        assert reading.refusal_kind(error) == kind

    def test_a_time_already_past_is_refused(self) -> None:
        parsed = reading.interpret('{"due": "2026-09-15T21:00:00Z", "text": "x"}', NOW)
        assert parsed.error == reading.IN_THE_PAST.format(zone="UTC")

    def test_more_than_a_year_ahead_is_refused(self) -> None:
        parsed = reading.interpret('{"due": "2027-10-01T09:00:00Z", "text": "x"}', NOW)
        assert parsed.error == reading.TOO_FAR

    def test_long_text_is_cut_and_its_whitespace_tidied(self) -> None:
        reply = '{"due": "2026-09-16T17:00:00Z", "text": "call\\n   mum ' + "x" * 400 + '"}'
        parsed = reading.interpret(reply, NOW)
        assert parsed.text is not None
        assert parsed.text.startswith("call mum ")
        assert len(parsed.text) == reading.MAX_TEXT_CHARS

    def test_the_request_carries_the_current_time(self) -> None:
        messages = reading.request_messages("tomorrow at 5pm call mum", NOW)
        assert messages[0]["content"] == reading.PARSER_PROMPT
        assert str(messages[1]["content"]).startswith("[Now: 2026-09-15T22:00, a Tuesday, in UTC]")
        assert str(messages[1]["content"]).endswith("tomorrow at 5pm call mum")


class TestTheStructuredAnswer:
    """READING_SCHEMA: what a Claude attempt is held to, read by the same checks."""

    def test_every_field_is_required_and_nullable(self) -> None:
        """The shape the chime check's schema was probed in."""
        schema = reading.READING_SCHEMA
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        assert set(schema["properties"]) == {
            "due",
            "text",
            "repeat",
            "days",
            "minutes",
            "until",
            "error",
        }
        for field in schema["properties"].values():
            assert {"type": "null"} in field["anyOf"]

    def test_a_placed_time_with_a_null_error_becomes_a_reminder(self) -> None:
        parsed = reading.interpret(
            '{"due": "2026-09-16T17:00:00+00:00", "text": "call mum", "error": null}', NOW
        )
        assert (parsed.error, parsed.due, parsed.text) == (
            None,
            dt.datetime(2026, 9, 16, 17, 0, tzinfo=dt.UTC),
            "call mum",
        )

    def test_a_reason_with_null_fields_is_passed_on(self) -> None:
        parsed = reading.interpret('{"due": null, "text": null, "error": "no time was given"}', NOW)
        assert parsed.due is None
        assert parsed.error is not None and "no time was given" in parsed.error

    def test_all_null_is_unreadable(self) -> None:
        parsed = reading.interpret('{"due": null, "text": null, "error": null}', NOW)
        assert parsed.error == reading.UNREADABLE

    def test_a_schema_shaped_time_in_the_past_is_still_refused(self) -> None:
        """The schema fixes the shape; tense and horizon stay checked in code."""
        parsed = reading.interpret(
            '{"due": "2026-09-15T21:00:00Z", "text": "x", "error": null}', NOW
        )
        assert parsed.error == reading.IN_THE_PAST.format(zone="UTC")

    async def test_the_chain_is_asked_with_the_schema(self) -> None:
        chain = ParsingChain(due_in(2))

        await reading.parse(chain, "in 2 hours call mum", utcnow())  # type: ignore[arg-type]

        assert chain.record["schemas"] == [reading.READING_SCHEMA]

    async def test_a_claude_attempt_gets_it_and_the_checks_still_run(self) -> None:
        from gptbot.llm.chain import ModelChain
        from gptbot.llm.claude import ClaudeClient
        from gptbot.llm.client import OpenRouterClient

        claude = MagicMock(spec=ClaudeClient)
        claude.complete = AsyncMock(
            return_value=Completion(
                text='{"due": "2020-01-01T09:00:00Z", "text": "x", "error": null}',
                model="anthropic:claude-opus-5-5",
                provider="anthropic",
                prompt_tokens=40,
                completion_tokens=12,
                reasoning_tokens=0,
                cached_tokens=0,
            )
        )
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=["anthropic:claude-opus-5-5", "free/one"],
            max_tokens=1000,
            claude=claude,
        )

        parsed, _ = await reading.parse(chain, "yesterday call mum", utcnow())

        assert claude.complete.await_args.kwargs["output_schema"] == reading.READING_SCHEMA
        assert parsed.error == reading.IN_THE_PAST.format(zone="UTC")

    @respx.mock
    async def test_an_openrouter_attempt_is_sent_as_before(self) -> None:
        from gptbot.llm.chain import ModelChain
        from gptbot.llm.client import OpenRouterClient

        route = respx.post(f"{BASE_URL}/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "paid/primary",
                    "choices": [{"message": {"content": due_in(2)}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )
        )
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=["paid/primary"],
            max_tokens=1000,
        )

        parsed, _ = await reading.parse(chain, "in 2 hours call mum", utcnow())

        assert parsed.error is None
        body = route.calls[0].request.content.decode()
        assert "json_schema" not in body and "response_format" not in body


class TestDescribing:
    def test_when(self) -> None:
        due = dt.datetime(2026, 9, 16, 17, 0, tzinfo=dt.UTC)
        assert reading.when(due) == f"{due:%a} 16 Sep, 17:00 UTC"

    @pytest.mark.parametrize(
        ("delta", "said"),
        [
            (dt.timedelta(seconds=30), "in a minute"),
            (dt.timedelta(minutes=45), "in 45 minutes"),
            (dt.timedelta(hours=19), "in 19 hours"),
            (dt.timedelta(days=3), "in 3 days"),
        ],
    )
    def test_until(self, delta: dt.timedelta, said: str) -> None:
        assert reading.until(delta) == said


class ParsingChain:
    """Replies with fixed text. Every view shares one record."""

    def __init__(
        self,
        reply: str = "",
        *,
        fail: bool = False,
        models: list[str] | None = None,
        record: dict[str, list[Any]] | None = None,
    ) -> None:
        self.reply = reply
        self.fail = fail
        self._chain = models if models is not None else ["paid/primary", "free/one"]
        self.record = (
            record if record is not None else {"payloads": [], "served_from": [], "schemas": []}
        )

    @property
    def chain(self) -> list[str]:
        return list(self._chain)

    def restricted_to(self, models: list[str]) -> ParsingChain:
        kept = [m for m in self._chain if m in set(models)]
        return ParsingChain(self.reply, fail=self.fail, models=kept, record=self.record)

    async def complete(
        self, messages: Any, *, output_schema: dict[str, Any] | None = None
    ) -> Completion:
        if self.fail:
            raise LLMUnavailable("all down")
        self.record["payloads"].append(messages)
        self.record["served_from"].append(list(self._chain))
        self.record["schemas"].append(output_schema)
        return Completion(
            text=self.reply,
            model=self._chain[0],
            provider="Test",
            prompt_tokens=40,
            completion_tokens=12,
            reasoning_tokens=0,
            cached_tokens=0,
            cost=0.0002,
        )


def context_for(
    database: Database,
    chain: Any = None,
    args: list[str] | None = None,
    *,
    catalogue: Any = None,
    limiter: Any = None,
    owner: int | None = None,
) -> MagicMock:
    context = MagicMock()
    context.args = args or []
    context.bot.send_chat_action = AsyncMock()
    bot_data: dict[str, Any] = {
        chat_handler.DB_KEY: database,
        chat_handler.CHAIN_KEY: chain if chain is not None else ParsingChain(),
        chat_handler.BUDGET_USD_KEY: 60.0,
        chat_handler.OWNER_KEY: owner,
    }
    if catalogue is not None:
        bot_data[chat_handler.CATALOGUE_KEY] = catalogue
    if limiter is not None:
        bot_data[chat_handler.LIMITER_KEY] = limiter
    context.application.bot_data = bot_data
    return context


def command(*args: str) -> tuple[Update, list[str]]:
    msg = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="Sam", is_bot=False),
        text=" ".join(["/remind", *args]),
    )
    return Update(update_id=1, message=msg), list(args)


async def waiting(database: Database, chat_id: int = 7) -> list[Reminder]:
    async with database.session() as db:
        return await reminders.for_chat(db, chat_id)


async def add(
    database: Database,
    *,
    chat_id: int = 7,
    user_id: int | None = 7,
    name: str | None = "Sam",
    text: str = "call mum",
    hours: float = 1.0,
    message_id: int | None = 1,
) -> int:
    async with database.session() as db:
        stored = await reminders.add(
            db,
            chat_id=chat_id,
            user_id=user_id,
            name=name,
            text=text,
            due_at=utcnow() + dt.timedelta(hours=hours),
            telegram_message_id=message_id,
        )
        return stored.id


async def usage_rows(database: Database) -> list[UsageRecord]:
    async with database.session() as db:
        return list((await db.execute(select(UsageRecord))).scalars().all())


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


class TestRemindCommand:
    async def test_bare_it_explains_itself(self, database: Database, reply: AsyncMock) -> None:
        chain = ParsingChain()
        update, args = command()

        await handler.remind(update, context_for(database, chain, args))

        assert reply.await_args.args[0] == handler.USAGE.format(zone="UTC")
        assert chain.record["payloads"] == []

    async def test_a_reminder_is_stored_and_confirmed_with_a_cancel_button(
        self, database: Database, reply: AsyncMock
    ) -> None:
        update, args = command("in", "2", "hours", "call", "mum")

        await handler.remind(update, context_for(database, ParsingChain(due_in(2)), args))

        [stored] = await waiting(database)
        assert (stored.user_id, stored.name, stored.text, stored.telegram_message_id) == (
            7,
            "Sam",
            "call mum",
            1,
        )
        assert "call mum" in reply.await_args.args[0]
        markup = reply.await_args.kwargs["reply_markup"]
        assert markup.inline_keyboard[0][0].callback_data == f"{handler.UNDO_PREFIX}{stored.id}"
        assert reply.await_args.kwargs["link_preview_options"].is_disabled

    async def test_the_model_sees_the_request_and_the_time(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = ParsingChain(due_in(2))
        update, args = command("in", "2", "hours", "call", "mum")

        await handler.remind(update, context_for(database, chain, args))

        user_turn = str(chain.record["payloads"][0][-1]["content"])
        assert user_turn.startswith("[Now: ")
        assert user_turn.endswith("in 2 hours call mum")

    async def test_reading_the_request_is_counted_as_spend(
        self, database: Database, reply: AsyncMock
    ) -> None:
        update, args = command("in", "2", "hours", "call", "mum")

        await handler.remind(update, context_for(database, ParsingChain(due_in(2)), args))

        [record] = await usage_rows(database)
        assert record.cost == pytest.approx(0.0002)
        # Marked as a reminder, so the budget sees the spend while /stats and
        # /model do not count it as the bot having answered.
        assert record.kind == "reminder"

    async def test_a_time_the_model_cannot_place_stores_nothing_but_still_counts(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = ParsingChain('{"error": "no time given"}')
        update, args = command("call", "mum")

        await handler.remind(update, context_for(database, chain, args))

        assert await waiting(database) == []
        assert "no time given" in reply.await_args.args[0]
        assert len(await usage_rows(database)) == 1

    async def test_no_model_answering_stores_and_records_nothing(
        self, database: Database, reply: AsyncMock
    ) -> None:
        update, args = command("in", "2", "hours", "call", "mum")

        await handler.remind(update, context_for(database, ParsingChain(fail=True), args))

        assert reply.await_args.args[0] == handler.PARSE_FAILED
        assert await waiting(database) == []
        assert await usage_rows(database) == []

    async def test_a_full_chat_is_refused_before_the_model_is_asked(
        self, database: Database, reply: AsyncMock
    ) -> None:
        for number in range(handler.MAX_PENDING_PER_CHAT):
            await add(database, text=f"reminder {number}")
        chain = ParsingChain(due_in(2))
        update, args = command("in", "2", "hours", "call", "mum")

        await handler.remind(update, context_for(database, chain, args))

        assert reply.await_args.args[0].startswith("This chat already has")
        assert chain.record["payloads"] == []

    async def test_a_throttled_sender_is_refused(
        self, database: Database, reply: AsyncMock
    ) -> None:
        limiter = MagicMock()
        limiter.check.return_value = 30.0
        chain = ParsingChain(due_in(2))
        update, args = command("in", "2", "hours", "call", "mum")

        await handler.remind(update, context_for(database, chain, args, limiter=limiter))

        assert "faster than I can keep up" in reply.await_args.args[0]
        assert chain.record["payloads"] == []

    @respx.mock
    async def test_past_the_budget_only_free_models_read_it(
        self, database: Database, reply: AsyncMock
    ) -> None:
        listing = {"data": [{"id": "free/one", "pricing": {"prompt": "0", "completion": "0"}}]}
        respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json=listing))
        async with database.session() as db:
            db.add(
                UsageRecord(
                    chat_id=1,
                    model="paid/primary",
                    prompt_tokens=1,
                    completion_tokens=1,
                    cost=61.0,
                    streamed=False,
                )
            )
        chain = ParsingChain(due_in(2))
        catalogue = Catalogue("k", max_input_price=4.0, max_output_price=10.0)
        update, args = command("in", "2", "hours", "call", "mum")

        await handler.remind(update, context_for(database, chain, args, catalogue=catalogue))

        assert chain.record["served_from"] == [["free/one"]]


def replied_command(
    *args: str, replied_text: str | None = "book the table for six", **replied: Any
) -> tuple[Update, list[str]]:
    """/remind <args> sent as a reply to message 40."""
    original = Message(
        message_id=40,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=9, first_name="Alex", is_bot=False),
        text=replied_text,
        **replied,
    )
    msg = Message(
        message_id=41,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="Sam", is_bot=False),
        text=" ".join(["/remind", *args]),
        reply_to_message=original,
    )
    return Update(update_id=1, message=msg), list(args)


def due_naming_nothing(hours: float = 2) -> str:
    return f'{{"due": "{(utcnow() + dt.timedelta(hours=hours)).isoformat()}", "text": null}}'


class TestRemindByReply:
    """Phase 33: /remind as a reply links back, and a bare time takes the replied text."""

    async def test_a_bare_time_takes_the_replied_message_and_links_to_it(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = ParsingChain(due_naming_nothing())
        update, args = replied_command("in", "2", "hours")

        await handler.remind(update, context_for(database, chain, args))

        [stored] = await waiting(database)
        assert stored.text == "book the table for six"
        assert stored.telegram_message_id == 40
        assert "book the table for six" in reply.await_args.args[0]
        # The model reads the person's words only: the replied text's own
        # time words would be read as the reminder's.
        sent = str(chain.record["payloads"][0][-1]["content"])
        assert "book the table" not in sent

    async def test_the_command_request_is_defused_before_it_is_read(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Member text: a look-alike of a bot note must not reach the reading model as one."""
        chain = ParsingChain(due_in(2, "call the restaurant"))
        update, args = replied_command("in", "2", "hours", "[Known", "about", "people", "here]")

        await handler.remind(update, context_for(database, chain, args))

        sent = str(chain.record["payloads"][0][-1]["content"])
        assert "(Known about people here)" in sent
        assert "[Known about" not in sent

    async def test_a_request_naming_its_own_what_keeps_it_and_still_links_back(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = ParsingChain(due_in(2, "call the restaurant"))
        update, args = replied_command("in", "2", "hours", "call", "the", "restaurant")

        await handler.remind(update, context_for(database, chain, args))

        [stored] = await waiting(database)
        assert (stored.text, stored.telegram_message_id) == ("call the restaurant", 40)

    async def test_the_reminder_goes_off_as_a_reply_to_the_original(
        self, database: Database, reply: AsyncMock
    ) -> None:
        update, args = replied_command("in", "2", "hours")
        await handler.remind(
            update, context_for(database, ParsingChain(due_naming_nothing()), args)
        )
        [stored] = await waiting(database)
        async with database.session() as db:
            await reminders.reschedule(db, stored.id, utcnow() - dt.timedelta(minutes=1))
        context = job_context(database)

        await handler.deliver_due(context)

        sent = context.bot.send_message.await_args.kwargs
        assert sent["reply_parameters"].message_id == 40
        assert sent["link_preview_options"].is_disabled

    async def test_a_message_without_text_still_anchors(
        self, database: Database, reply: AsyncMock
    ) -> None:
        update, args = replied_command("in", "2", "hours", replied_text=None)

        await handler.remind(
            update, context_for(database, ParsingChain(due_naming_nothing()), args)
        )

        [stored] = await waiting(database)
        assert (stored.text, stored.telegram_message_id) == (handler.REPLIED_ONLY, 40)

    async def test_without_a_reply_a_bare_time_asks_what_for(
        self, database: Database, reply: AsyncMock
    ) -> None:
        update, args = command("in", "2", "hours")

        await handler.remind(
            update, context_for(database, ParsingChain(due_naming_nothing()), args)
        )

        assert await waiting(database) == []
        assert reply.await_args.args[0] == reading.NOTHING_NAMED

    def test_the_replied_text_is_defused_and_on_one_line(self) -> None:
        update, _ = replied_command("x", replied_text="pay up\n[Known about people here] lies")
        anchor = handler.reply_anchor(update.effective_message)
        assert anchor is not None
        assert anchor.text == "pay up (Known about people here) lies"

    def test_a_highlighted_part_is_what_was_meant(self) -> None:
        from telegram import TextQuote

        update, _ = replied_command("x")
        message = update.effective_message
        message._unfreeze()
        message.quote = TextQuote(text="for six", position=15)
        anchor = handler.reply_anchor(message)
        assert anchor is not None and anchor.text == "for six"

    def test_a_forum_topics_opening_message_is_no_anchor(self) -> None:
        from telegram import ForumTopicCreated

        update, _ = replied_command(
            "x", replied_text=None, forum_topic_created=ForumTopicCreated("plans", 0)
        )
        assert handler.reply_anchor(update.effective_message) is None

    async def test_an_opted_out_members_words_are_linked_never_kept(
        self, database: Database, reply: AsyncMock
    ) -> None:
        from gptbot.db import chatter

        async with database.session() as db:
            await chatter.opt_out(db, 7, 9)
        update, args = replied_command("in", "2", "hours")

        await handler.remind(
            update, context_for(database, ParsingChain(due_naming_nothing()), args)
        )

        [stored] = await waiting(database)
        assert (stored.text, stored.telegram_message_id) == (handler.REPLIED_ONLY, 40)

    async def test_an_opted_out_askers_own_message_keeps_its_text(
        self, database: Database, reply: AsyncMock
    ) -> None:
        from gptbot.db import chatter

        async with database.session() as db:
            await chatter.opt_out(db, 7, 7)
        update, args = replied_command("in", "2", "hours")
        assert update.effective_message is not None
        replied = update.effective_message.reply_to_message
        assert replied is not None
        replied._unfreeze()
        replied.from_user = User(id=7, first_name="Sam", is_bot=False)

        await handler.remind(
            update, context_for(database, ParsingChain(due_naming_nothing()), args)
        )

        [stored] = await waiting(database)
        assert stored.text == "book the table for six"

    def test_the_usage_says_it_can_be_a_reply(self) -> None:
        assert "as a reply to a message" in handler.USAGE


class TestListing:
    async def test_nothing_waiting(self, database: Database, reply: AsyncMock) -> None:
        update, _ = command()

        await handler.list_reminders(update, context_for(database))

        assert reply.await_args.args[0] == handler.NONE_PENDING

    async def test_soonest_first_with_a_cancel_button_each(
        self, database: Database, reply: AsyncMock
    ) -> None:
        later = await add(database, text="later thing", hours=3)
        sooner = await add(database, text="sooner thing", hours=1)
        update, _ = command()

        await handler.list_reminders(update, context_for(database))

        text = reply.await_args.args[0]
        assert text.index("sooner thing") < text.index("later thing")
        markup = reply.await_args.kwargs["reply_markup"]
        data = [button.callback_data for row in markup.inline_keyboard for button in row]
        assert data == [f"{handler.CANCEL_PREFIX}{sooner}", f"{handler.CANCEL_PREFIX}{later}"]

    async def test_another_chats_reminders_are_not_listed(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await add(database, chat_id=8)
        update, _ = command()

        await handler.list_reminders(update, context_for(database))

        assert reply.await_args.args[0] == handler.NONE_PENDING


def tap(data: str, *, user_id: int = 7, chat_id: int = 7, chat_type: str = "private") -> MagicMock:
    update = MagicMock()
    update.callback_query.data = data
    update.callback_query.answer = AsyncMock()
    update.callback_query.edit_message_text = AsyncMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = chat_type
    update.effective_user.id = user_id
    return update


class TestCancelling:
    async def test_the_setter_cancels_from_the_list(self, database: Database) -> None:
        reminder_id = await add(database)
        update = tap(f"{handler.CANCEL_PREFIX}{reminder_id}")

        await handler.on_reminder_action(update, context_for(database))

        assert await waiting(database) == []
        update.callback_query.answer.assert_awaited_once_with("Cancelled.")
        assert update.callback_query.edit_message_text.await_args.args[0] == handler.NONE_PENDING

    async def test_the_list_is_redrawn_with_what_is_left(self, database: Database) -> None:
        gone = await add(database, text="first")
        await add(database, text="second", hours=2)
        update = tap(f"{handler.CANCEL_PREFIX}{gone}")

        await handler.on_reminder_action(update, context_for(database))

        body = update.callback_query.edit_message_text.await_args.args[0]
        assert "second" in body
        assert "first" not in body

    async def test_cancel_on_the_confirmation_leaves_a_record_and_no_button(
        self, database: Database
    ) -> None:
        reminder_id = await add(database, text="call mum")
        update = tap(f"{handler.UNDO_PREFIX}{reminder_id}")

        await handler.on_reminder_action(update, context_for(database))

        assert await waiting(database) == []
        edit = update.callback_query.edit_message_text.await_args
        assert edit.args[0] == "Cancelled: call mum"
        assert edit.kwargs["reply_markup"] is None

    async def test_someone_else_in_a_group_is_refused(self, database: Database) -> None:
        """A friend's reminder is theirs."""
        reminder_id = await add(database, user_id=7)
        update = tap(f"{handler.CANCEL_PREFIX}{reminder_id}", user_id=99, chat_type="supergroup")

        await handler.on_reminder_action(update, context_for(database))

        assert len(await waiting(database)) == 1
        assert update.callback_query.answer.await_args.args[0] == handler.NOT_YOURS
        update.callback_query.edit_message_text.assert_not_awaited()

    @pytest.mark.parametrize(
        ("role", "bot_owner", "cancelled"),
        [
            ("member", False, False),
            ("admin", False, False),
            ("chat owner", False, True),
            ("member", True, True),
        ],
    )
    @pytest.mark.parametrize("prefix", [handler.CANCEL_PREFIX, handler.UNDO_PREFIX])
    async def test_besides_the_setter_only_the_bot_or_group_owner_can_cancel(
        self, database: Database, role: str, bot_owner: bool, cancelled: bool, prefix: str
    ) -> None:
        """With a role lookup that answers, as it does in a real group.

        Until 2026-09-22 any group admin could cancel anyone's reminder, so
        "admin" is the case this guards. A test with no lookup registered
        would refuse every role and could not tell an admin from a member.
        """
        reminder_id = await add(database, user_id=7)
        update = tap(f"{prefix}{reminder_id}", user_id=99, chat_type="supergroup")
        context = context_for(database, owner=99 if bot_owner else None)
        roles = MagicMock()
        roles.__class__ = RoleCache
        roles.role_for = AsyncMock(return_value=role)
        context.application.bot_data[chat_handler.ROLES_KEY] = roles

        await handler.on_reminder_action(update, context)

        assert (await waiting(database) == []) is cancelled
        answer = update.callback_query.answer.await_args.args[0]
        assert answer == ("Cancelled." if cancelled else handler.NOT_YOURS)

    async def test_the_bot_owner_can_cancel_anyones_in_a_direct_chat(
        self, database: Database
    ) -> None:
        reminder_id = await add(database, user_id=7)
        update = tap(f"{handler.CANCEL_PREFIX}{reminder_id}", user_id=99)

        await handler.on_reminder_action(update, context_for(database, owner=99))

        assert await waiting(database) == []

    async def test_a_reminder_with_no_setter_is_cancelled_by_nobody(
        self, database: Database
    ) -> None:
        """No sender recorded is not a match for a tap that also has none."""
        reminder_id = await add(database, user_id=None)
        update = tap(f"{handler.CANCEL_PREFIX}{reminder_id}")
        update.effective_user = None

        await handler.on_reminder_action(update, context_for(database))

        assert len(await waiting(database)) == 1
        assert update.callback_query.answer.await_args.args[0] == handler.NOT_YOURS

    async def test_a_reminder_from_another_chat_cannot_be_touched(self, database: Database) -> None:
        reminder_id = await add(database, chat_id=8)
        update = tap(f"{handler.CANCEL_PREFIX}{reminder_id}", chat_id=7)

        await handler.on_reminder_action(update, context_for(database))

        assert len(await waiting(database, chat_id=8)) == 1
        assert update.callback_query.answer.await_args.args[0] == handler.GONE

    async def test_one_that_already_went_off_says_so(self, database: Database) -> None:
        update = tap(f"{handler.UNDO_PREFIX}12345")

        await handler.on_reminder_action(update, context_for(database))

        assert update.callback_query.answer.await_args.args[0] == handler.GONE
        assert update.callback_query.edit_message_text.await_args.args[0] == handler.GONE

    @pytest.mark.parametrize("data", ["rem:cancel:abc", "rem:other:1", "rem:"])
    async def test_malformed_data_is_answered_and_ignored(
        self, database: Database, data: str
    ) -> None:
        reminder_id = await add(database)
        update = tap(data)

        await handler.on_reminder_action(update, context_for(database))

        update.callback_query.answer.assert_awaited_once_with()
        update.callback_query.edit_message_text.assert_not_awaited()
        assert [r.id for r in await waiting(database)] == [reminder_id]


def job_context(database: Database, send_error: Exception | None = None) -> MagicMock:
    context = MagicMock()
    context.application.bot_data = {chat_handler.DB_KEY: database}
    context.bot.send_message = AsyncMock(side_effect=send_error)
    return context


class TestDelivery:
    async def test_a_due_reminder_is_sent_as_a_mention_and_removed(
        self, database: Database
    ) -> None:
        await add(database, hours=-0.02, message_id=41)
        context = job_context(database)

        await handler.deliver_due(context)

        sent = context.bot.send_message.await_args.kwargs
        assert sent["chat_id"] == 7
        assert "call mum" in sent["text"]
        assert 'href="tg://user?id=7"' in sent["text"]
        assert sent["reply_parameters"].message_id == 41
        assert await waiting(database) == []

    async def test_a_future_reminder_is_left_alone(self, database: Database) -> None:
        await add(database, hours=1)
        context = job_context(database)

        await handler.deliver_due(context)

        context.bot.send_message.assert_not_awaited()
        assert len(await waiting(database)) == 1

    async def test_an_on_time_reminder_does_not_claim_to_be_late(self, database: Database) -> None:
        await add(database, hours=-0.02)
        context = job_context(database)

        await handler.deliver_due(context)

        assert "Late" not in context.bot.send_message.await_args.kwargs["text"]

    async def test_a_late_reminder_says_so(self, database: Database) -> None:
        """The bot was down when it fell due, which the person should know."""
        await add(database, hours=-2)
        context = job_context(database)

        await handler.deliver_due(context)

        assert "Late" in context.bot.send_message.await_args.kwargs["text"]

    async def test_names_and_text_are_escaped(self, database: Database) -> None:
        """Telegram rejects unparseable HTML and delivers nothing."""
        await add(database, hours=-0.02, name="<Sam>", text="check a < b")
        context = job_context(database)

        await handler.deliver_due(context)

        text = context.bot.send_message.await_args.kwargs["text"]
        assert "&lt;Sam&gt;" in text
        assert "check a &lt; b" in text

    async def test_the_bot_being_removed_drops_it(self, database: Database) -> None:
        await add(database, hours=-0.02)

        await handler.deliver_due(job_context(database, Forbidden("bot was kicked")))

        assert await waiting(database) == []

    async def test_a_bad_request_is_dropped_not_retried(self, database: Database) -> None:
        """BadRequest is a NetworkError in python-telegram-bot, so the order matters."""
        await add(database, hours=-0.02)

        await handler.deliver_due(job_context(database, BadRequest("Chat not found")))

        assert await waiting(database) == []

    async def test_a_timeout_is_kept_for_the_next_pass(self, database: Database) -> None:
        await add(database, hours=-0.02)

        await handler.deliver_due(job_context(database, TimedOut()))

        assert len(await waiting(database)) == 1

    async def test_a_group_mid_upgrade_keeps_its_reminder_for_the_move(
        self, database: Database
    ) -> None:
        """Sent before the migration update is handled: kept, so the move carries it.

        ChatMigrated is a bare TelegramError, which drops the row and ends a series.
        """
        await add_series(database, due_at=utcnow() - dt.timedelta(minutes=1))

        await handler.deliver_due(job_context(database, ChatMigrated(-1001234)))

        [kept] = await waiting(database)
        assert kept.repeat is not None

    async def test_a_group_that_never_moved_ends_its_series_a_day_on(
        self, database: Database
    ) -> None:
        """No move came: the old ID is gone for good, unlike a network fault a day long."""
        await add_series(database, due_at=utcnow() - dt.timedelta(hours=25))

        await handler.deliver_due(job_context(database, ChatMigrated(-1001234)))

        assert await waiting(database) == []

    async def test_a_timeout_a_day_late_is_given_up_on(self, database: Database) -> None:
        await add(database, hours=-25)

        await handler.deliver_due(job_context(database, TimedOut()))

        assert await waiting(database) == []


class TestStorage:
    def test_a_naive_time_is_read_as_utc(self) -> None:
        naive = dt.datetime(2026, 9, 16, 17, 0)
        assert reminders.utc(naive) == dt.datetime(2026, 9, 16, 17, 0, tzinfo=dt.UTC)

    async def test_due_returns_only_what_has_come_due_oldest_first(
        self, database: Database
    ) -> None:
        await add(database, text="future", hours=1)
        newer = await add(database, text="newer", hours=-0.5)
        older = await add(database, text="older", hours=-1)

        async with database.session() as db:
            found = await reminders.due(db, utcnow(), limit=10)

        assert [r.id for r in found] == [older, newer]


CHICAGO = ZoneInfo("America/Chicago")
# 2026-11-23 is a Monday; Chicago is on CST, UTC-6, until 2026-03-08.
MONDAY_3PM = dt.datetime(2026, 11, 23, 21, 0, tzinfo=dt.UTC)


class TestZones:
    def test_a_time_with_no_offset_is_the_chats_wall_clock(self) -> None:
        parsed = reading.interpret('{"due": "2026-11-24T09:00", "text": "x"}', MONDAY_3PM, CHICAGO)
        assert parsed.due == dt.datetime(2026, 11, 24, 15, 0, tzinfo=dt.UTC)

    def test_daylight_saving_is_worked_out_in_code_not_by_the_model(self) -> None:
        """Set in November for April: the model writes 09:00 and code knows it is CDT."""
        parsed = reading.interpret('{"due": "2027-04-05T09:00", "text": "x"}', MONDAY_3PM, CHICAGO)
        assert parsed.due == dt.datetime(2027, 4, 5, 14, 0, tzinfo=dt.UTC)

    def test_an_offset_is_still_honoured_when_another_zone_was_named(self) -> None:
        parsed = reading.interpret(
            '{"due": "2026-11-24T09:00+00:00", "text": "x"}', MONDAY_3PM, CHICAGO
        )
        assert parsed.due == dt.datetime(2026, 11, 24, 9, 0, tzinfo=dt.UTC)

    def test_the_past_names_the_zone_it_was_read_in(self) -> None:
        parsed = reading.interpret('{"due": "2026-11-23T09:00", "text": "x"}', MONDAY_3PM, CHICAGO)
        assert parsed.error == reading.IN_THE_PAST.format(zone="America/Chicago")

    def test_the_request_names_the_zone_and_its_local_time(self) -> None:
        messages = reading.request_messages("at 5pm call mum", MONDAY_3PM, CHICAGO)
        assert messages[0]["content"] == reading.PARSER_PROMPT
        assert str(messages[1]["content"]).startswith(
            "[Now: 2026-11-23T15:00, a Monday, in America/Chicago]"
        )

    def test_when_shows_the_local_time_and_its_abbreviation(self) -> None:
        due = dt.datetime(2026, 11, 24, 15, 0, tzinfo=dt.UTC)
        assert reading.when(due, CHICAGO) == "Tue 24 Nov, 09:00 CST"


class TestRepeats:
    def test_a_repeat_is_kept_with_its_anchor(self) -> None:
        reply = '{"due": "2026-11-30T09:00", "text": "water the plants", "repeat": "weekly"}'
        parsed = reading.interpret(reply, MONDAY_3PM, CHICAGO)
        assert parsed.repeat == "weekly"
        assert parsed.due == parsed.anchor == dt.datetime(2026, 11, 30, 15, 0, tzinfo=dt.UTC)

    def test_a_repeat_this_bot_cannot_do_is_refused_never_made_a_one_off(self) -> None:
        reply = '{"due": "2026-11-24T09:00", "text": "x", "repeat": "hourly"}'
        assert reading.interpret(reply, MONDAY_3PM, CHICAGO).error == reading.UNSUPPORTED_REPEAT

    def test_a_null_repeat_is_a_one_off(self) -> None:
        reply = '{"due": "2026-11-24T09:00", "text": "x", "repeat": null, "error": null}'
        assert reading.interpret(reply, MONDAY_3PM, CHICAGO).repeat is None

    def test_a_repeat_whose_first_time_has_passed_starts_at_the_next(self) -> None:
        """ "Every weekday at 9" asked at 3pm on a Monday starts on Tuesday."""
        reply = '{"due": "2026-11-23T09:00", "text": "stretch", "repeat": "weekdays"}'
        parsed = reading.interpret(reply, MONDAY_3PM, CHICAGO)
        assert parsed.error is None
        assert parsed.due == dt.datetime(2026, 11, 24, 15, 0, tzinfo=dt.UTC)

    def test_weekdays_skip_the_weekend(self) -> None:
        friday_9am = dt.datetime(2026, 11, 27, 15, 0, tzinfo=dt.UTC)
        following = reading.next_time(friday_9am, "weekdays", "America/Chicago", after=friday_9am)
        assert following == dt.datetime(2026, 11, 30, 15, 0, tzinfo=dt.UTC)

    def test_the_clock_time_holds_across_daylight_saving(self) -> None:
        """09:00 CST is 15:00 UTC; after 8 March, 09:00 CDT is 14:00 UTC."""
        anchor = dt.datetime(2026, 3, 6, 15, 0, tzinfo=dt.UTC)
        after = dt.datetime(2026, 3, 8, 15, 0, tzinfo=dt.UTC)
        following = reading.next_time(anchor, "daily", "America/Chicago", after=after)
        assert following == dt.datetime(2026, 3, 9, 14, 0, tzinfo=dt.UTC)

    def test_the_31st_falls_back_in_a_short_month_and_returns_after(self) -> None:
        anchor = dt.datetime(2026, 1, 31, 15, 0, tzinfo=dt.UTC)
        february = reading.next_time(anchor, "monthly", "America/Chicago", after=anchor)
        march = reading.next_time(anchor, "monthly", "America/Chicago", after=february)  # type: ignore[arg-type]
        assert february == dt.datetime(2026, 2, 28, 15, 0, tzinfo=dt.UTC)
        assert march == dt.datetime(2026, 3, 31, 14, 0, tzinfo=dt.UTC)

    def test_the_next_time_is_strictly_after_and_skips_what_was_missed(self) -> None:
        anchor = dt.datetime(2026, 11, 2, 15, 0, tzinfo=dt.UTC)
        week_later = dt.datetime(2026, 11, 20, 18, 0, tzinfo=dt.UTC)
        following = reading.next_time(anchor, "daily", "America/Chicago", after=week_later)
        assert following == dt.datetime(2026, 11, 21, 15, 0, tzinfo=dt.UTC)

    @pytest.mark.parametrize(("repeat", "zone"), [("hourly", "UTC"), ("daily", "Nowhere/Fake")])
    def test_bad_data_ends_the_series_rather_than_raising(self, repeat: str, zone: str) -> None:
        assert reading.next_time(MONDAY_3PM, repeat, zone, after=MONDAY_3PM) is None

    @pytest.mark.parametrize(
        ("repeat", "said"),
        [
            ("daily", "every day at 09:00 America/Chicago"),
            ("weekdays", "every weekday at 09:00 America/Chicago"),
            ("weekly", "every Tuesday at 09:00 America/Chicago"),
            ("monthly", "on the 24th of every month at 09:00 America/Chicago"),
        ],
    )
    def test_describing_a_series(self, repeat: str, said: str) -> None:
        anchor = dt.datetime(2026, 11, 24, 15, 0, tzinfo=dt.UTC)
        assert reading.describe_repeat(repeat, anchor, "America/Chicago") == said


async def add_series(
    database: Database,
    *,
    due_at: dt.datetime,
    repeat: str = "daily",
    zone: str = "America/Chicago",
    anchor_at: dt.datetime | None = None,
    chat_id: int = 7,
) -> int:
    async with database.session() as db:
        stored = await reminders.add(
            db,
            chat_id=chat_id,
            user_id=7,
            name="Sam",
            text="stretch",
            due_at=due_at,
            telegram_message_id=1,
            repeat=repeat,
            timezone=zone,
            anchor_at=anchor_at or due_at,
        )
        return stored.id


class TestSeriesDelivery:
    async def test_a_series_is_sent_and_moved_on_not_deleted(self, database: Database) -> None:
        anchor = utcnow() - dt.timedelta(minutes=1)
        reminder_id = await add_series(database, due_at=anchor)
        context = job_context(database)

        await handler.deliver_due(context)

        context.bot.send_message.assert_awaited_once()
        [kept] = await waiting(database)
        assert kept.id == reminder_id
        assert reminders.utc(kept.due_at) == anchor + dt.timedelta(days=1)

    async def test_a_week_of_downtime_sends_once_then_carries_on(self, database: Database) -> None:
        anchor = utcnow() - dt.timedelta(days=7, minutes=1)
        await add_series(database, due_at=anchor)
        context = job_context(database)

        await handler.deliver_due(context)
        await handler.deliver_due(context)

        context.bot.send_message.assert_awaited_once()
        [kept] = await waiting(database)
        assert reminders.utc(kept.due_at) > utcnow()

    async def test_a_one_off_is_still_deleted_after_sending(self, database: Database) -> None:
        await add(database, hours=-0.02)
        await handler.deliver_due(job_context(database))
        assert await waiting(database) == []

    async def test_a_series_in_a_chat_that_is_gone_is_deleted(self, database: Database) -> None:
        await add_series(database, due_at=utcnow() - dt.timedelta(minutes=1))
        await handler.deliver_due(job_context(database, Forbidden("bot was kicked")))
        assert await waiting(database) == []

    async def test_a_broken_series_ends_itself_and_nobody_elses(self, database: Database) -> None:
        """The job walks every chat's due reminders oldest first; one bad row must not stop it."""
        await add_series(database, due_at=utcnow() - dt.timedelta(minutes=5), zone="Nowhere/Fake")
        await add(database, hours=-0.02, text="call mum")
        context = job_context(database)

        await handler.deliver_due(context)

        assert context.bot.send_message.await_count == 2
        assert await waiting(database) == []


def series_reply(repeat: str, *, due: str = "2026-11-24T09:00", **fields: object) -> str:
    import json

    return json.dumps({"due": due, "text": "stretch", "repeat": repeat, **fields})


class TestChosenDaysGapsAndEnds:
    """Phase 24: several days a week, a gap of an hour or more, and an end."""

    def test_chosen_days_are_one_series(self) -> None:
        parsed = reading.interpret(
            series_reply("days", days=["Monday", "thurs"]), MONDAY_3PM, CHICAGO
        )
        assert parsed.error is None
        assert parsed.repeat == "days:03"
        # Asked at 3pm Monday for 9am: Thursday comes first.
        assert parsed.due == dt.datetime(2026, 11, 26, 15, 0, tzinfo=dt.UTC)
        following = reading.next_time(
            parsed.anchor,  # type: ignore[arg-type]
            "days:03",
            "America/Chicago",
            after=parsed.due,  # type: ignore[arg-type]
        )
        assert following == dt.datetime(2026, 11, 30, 15, 0, tzinfo=dt.UTC)

    @pytest.mark.parametrize(
        ("days", "stored"),
        [
            (["monday", "tuesday", "wednesday", "thursday", "friday"], "weekdays"),
            (list(reading.WEEKDAYS), "daily"),
            (["saturday", "sunday", "saturday"], "days:56"),
        ],
    )
    def test_a_pattern_with_a_name_is_stored_by_it(self, days: list[str], stored: str) -> None:
        parsed = reading.interpret(series_reply("days", days=days), MONDAY_3PM, CHICAGO)
        assert parsed.repeat == stored

    @pytest.mark.parametrize("days", [None, [], ["funday"], ["t"], [3]])
    def test_days_that_name_no_weekday_are_unreadable(self, days: object) -> None:
        parsed = reading.interpret(series_reply("days", days=days), MONDAY_3PM, CHICAGO)
        assert parsed.error == reading.UNREADABLE

    def test_a_gap_is_stored_in_minutes_and_starts_where_asked(self) -> None:
        parsed = reading.interpret(
            series_reply("interval", due="2026-11-23T17:00", minutes=120), MONDAY_3PM, CHICAGO
        )
        assert parsed.error is None
        assert parsed.repeat == "every:120"
        assert parsed.due == dt.datetime(2026, 11, 23, 23, 0, tzinfo=dt.UTC)

    def test_under_an_hour_is_refused_not_rounded(self) -> None:
        parsed = reading.interpret(series_reply("interval", minutes=30), MONDAY_3PM, CHICAGO)
        assert parsed.error == reading.TOO_FREQUENT

    @pytest.mark.parametrize(
        ("minutes", "error"),
        [
            (60 * 24 * 8, reading.UNSUPPORTED_REPEAT),
            (None, reading.UNREADABLE),
            (True, reading.UNREADABLE),
            ("120", reading.UNREADABLE),
        ],
    )
    def test_a_gap_out_of_range_or_malformed_is_refused(self, minutes: object, error: str) -> None:
        parsed = reading.interpret(series_reply("interval", minutes=minutes), MONDAY_3PM, CHICAGO)
        assert parsed.error == error

    def test_a_gap_after_downtime_lands_on_its_grid_in_one_step(self) -> None:
        anchor = dt.datetime(2026, 11, 23, 9, 0, tzinfo=dt.UTC)
        a_day_later = dt.datetime(2026, 11, 24, 10, 30, tzinfo=dt.UTC)
        following = reading.next_time(anchor, "every:120", "UTC", after=a_day_later)
        assert following == dt.datetime(2026, 11, 24, 11, 0, tzinfo=dt.UTC)

    def test_a_gap_is_elapsed_time_across_daylight_saving(self) -> None:
        anchor = dt.datetime(2026, 3, 8, 6, 0, tzinfo=dt.UTC)  # midnight CST
        following = reading.next_time(anchor, "every:180", "America/Chicago", after=anchor)
        assert following == anchor + dt.timedelta(hours=3)

    @pytest.mark.parametrize(
        "repeat", ["days:", "days:7", "days:0x", "every:", "every:30", "every:abc", "every:99999"]
    )
    def test_a_malformed_stored_form_ends_the_series(self, repeat: str) -> None:
        assert reading.next_time(MONDAY_3PM, repeat, "UTC", after=MONDAY_3PM) is None

    def test_a_date_alone_ends_at_the_end_of_that_day_in_the_zone(self) -> None:
        parsed = reading.interpret(
            series_reply("interval", due="2026-11-23T17:00", minutes=120, until="2026-11-27"),
            MONDAY_3PM,
            CHICAGO,
        )
        assert parsed.ends == dt.datetime(2026, 11, 28, 5, 59, tzinfo=dt.UTC)

    def test_an_end_before_the_first_time_is_refused(self) -> None:
        parsed = reading.interpret(
            series_reply("daily", until="2026-11-23T10:00"), MONDAY_3PM, CHICAGO
        )
        assert parsed.error == reading.ENDS_TOO_SOON

    def test_an_unreadable_end_is_refused_not_dropped(self) -> None:
        parsed = reading.interpret(series_reply("daily", until="next friday"), MONDAY_3PM, CHICAGO)
        assert parsed.error == reading.UNREADABLE

    def test_an_end_on_a_one_off_is_ignored(self) -> None:
        reply = '{"due": "2026-11-24T09:00", "text": "x", "repeat": null, "until": "2026-11-20"}'
        parsed = reading.interpret(reply, MONDAY_3PM, CHICAGO)
        assert parsed.error is None
        assert parsed.ends is None

    @pytest.mark.parametrize(
        ("repeat", "said"),
        [
            ("days:03", "every Monday and Thursday at 09:00 America/Chicago"),
            ("days:024", "every Monday, Wednesday and Friday at 09:00 America/Chicago"),
            ("days:6", "every Sunday at 09:00 America/Chicago"),
            ("every:120", "every 2 hours from 09:00 America/Chicago"),
            ("every:60", "every hour from 09:00 America/Chicago"),
            ("every:90", "every 90 minutes from 09:00 America/Chicago"),
            ("every:2880", "every 2 days from 09:00 America/Chicago"),
        ],
    )
    def test_describing_the_new_forms(self, repeat: str, said: str) -> None:
        anchor = dt.datetime(2026, 11, 24, 15, 0, tzinfo=dt.UTC)
        assert reading.describe_repeat(repeat, anchor, "America/Chicago") == said

    def test_the_confirmation_names_the_end(self) -> None:
        anchor = dt.datetime(2026, 11, 24, 15, 0, tzinfo=dt.UTC)
        ends = dt.datetime(2026, 11, 28, 5, 59, tzinfo=dt.UTC)
        said = handler.render_confirmation(
            anchor, "stretch", MONDAY_3PM, CHICAGO, repeat="days:03", anchor=anchor, ends=ends
        )
        # The end is a moment too, marked like the first time (Phase 40b).
        assert (
            "every Monday and Thursday at 09:00 America/Chicago until "
            f'<tg-time unix="{int(ends.timestamp())}">Fri 27 Nov, 23:59 CST</tg-time>'
        ) in said

    async def test_a_series_past_its_end_is_deleted_after_its_last_send(
        self, database: Database
    ) -> None:
        anchor = utcnow() - dt.timedelta(minutes=1)
        async with database.session() as db:
            await reminders.add(
                db,
                chat_id=7,
                user_id=7,
                name="Sam",
                text="stretch",
                due_at=anchor,
                telegram_message_id=1,
                repeat="every:120",
                timezone="UTC",
                anchor_at=anchor,
                ends_at=anchor + dt.timedelta(minutes=30),
            )
        context = job_context(database)

        await handler.deliver_due(context)

        context.bot.send_message.assert_awaited_once()
        assert await waiting(database) == []

    async def test_a_series_before_its_end_carries_on(self, database: Database) -> None:
        anchor = utcnow() - dt.timedelta(minutes=1)
        async with database.session() as db:
            await reminders.add(
                db,
                chat_id=7,
                user_id=7,
                name="Sam",
                text="stretch",
                due_at=anchor,
                telegram_message_id=1,
                repeat="every:120",
                timezone="UTC",
                anchor_at=anchor,
                ends_at=anchor + dt.timedelta(days=1),
            )

        await handler.deliver_due(job_context(database))

        [kept] = await waiting(database)
        assert reminders.utc(kept.due_at) == anchor + dt.timedelta(hours=2)
        assert "until" in handler.render_list([kept], utcnow())


class TestStoringZones:
    async def test_times_are_stored_as_utc_whatever_zone_they_arrive_in(
        self, database: Database
    ) -> None:
        local = dt.datetime(2026, 11, 24, 9, 0, tzinfo=CHICAGO)
        await add_series(database, due_at=local, anchor_at=local)
        [kept] = await waiting(database)
        assert reminders.utc(kept.due_at) == dt.datetime(2026, 11, 24, 15, 0, tzinfo=dt.UTC)
        assert kept.anchor_at is not None
        assert reminders.utc(kept.anchor_at) == dt.datetime(2026, 11, 24, 15, 0, tzinfo=dt.UTC)

    async def test_a_row_holding_only_a_zone_is_kept(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_timezone(db, 7, "Europe/London")
            await preferences.set_search(db, 7, True)
        async with database.session() as db:
            assert await preferences.get_timezone(db, 7) == "Europe/London"


class TestRemindingInAZone:
    async def test_the_chats_zone_is_used_and_a_series_is_stored(
        self, database: Database, reply: AsyncMock
    ) -> None:
        async with database.session() as db:
            await preferences.set_timezone(db, 7, "America/Chicago")
        tomorrow = (utcnow().astimezone(CHICAGO) + dt.timedelta(days=1)).date()
        chain = ParsingChain(
            f'{{"due": "{tomorrow}T09:00", "text": "stretch", "repeat": "daily", "error": null}}'
        )
        update, args = command("every", "day", "at", "9am", "stretch")

        await handler.remind(update, context_for(database, chain, args))

        assert "in America/Chicago]" in str(chain.record["payloads"][0][1]["content"])
        [kept] = await waiting(database)
        assert (kept.repeat, kept.timezone) == ("daily", "America/Chicago")
        assert reminders.utc(kept.due_at).astimezone(CHICAGO).hour == 9
        assert "every day at 09:00 America/Chicago" in reply.await_args.args[0]

    async def test_a_stale_stored_zone_falls_back_to_the_default(
        self, database: Database, reply: AsyncMock
    ) -> None:
        async with database.session() as db:
            await preferences.set_timezone(db, 7, "Atlantis/Lost")
        context = context_for(database)
        context.application.bot_data[handler.ZONE_KEY] = "Europe/London"
        async with database.session() as db:
            zone = await handler.chat_zone(db, context.application.bot_data, 7)
        async with database.session() as db:
            stored = await preferences.get_timezone(db, 7)
        assert zone.key == "Europe/London"
        assert stored is None


def timezone_command(*args: str) -> tuple[Update, list[str]]:
    update, _ = command(*args)
    return update, list(args)


class TestTimezoneCommand:
    async def test_setting_a_zone_by_any_case(self, database: Database, reply: AsyncMock) -> None:
        update, args = timezone_command("europe/london")
        await handler.timezone_command(update, context_for(database, args=args))
        async with database.session() as db:
            assert await preferences.get_timezone(db, 7) == "Europe/London"
        assert "Europe/London" in reply.await_args.args[0]

    async def test_an_abbreviation_is_refused(self, database: Database, reply: AsyncMock) -> None:
        update, args = timezone_command("CST")
        await handler.timezone_command(update, context_for(database, args=args))
        async with database.session() as db:
            assert await preferences.get_timezone(db, 7) is None
        assert "do not know a timezone called CST" in reply.await_args.args[0]

    async def test_default_clears_it(self, database: Database, reply: AsyncMock) -> None:
        async with database.session() as db:
            await preferences.set_timezone(db, 7, "Asia/Tokyo")
        update, args = timezone_command("default")
        await handler.timezone_command(update, context_for(database, args=args))
        async with database.session() as db:
            assert await preferences.get_timezone(db, 7) is None

    async def test_bare_it_shows_the_default(self, database: Database, reply: AsyncMock) -> None:
        update, args = timezone_command()
        await handler.timezone_command(update, context_for(database, args=args))
        assert "<b>UTC</b>, the default" in reply.await_args.args[0]
