"""Phase 33: the model asks for a reminder in the person's words, and the bot sets it.

The call shapes are the ones gemini-4-carbon sent on 2026-11-25, offered the
function beside the others with the real system prompt: one `request`
argument holding the time and the what, such as "tomorrow at 9am to call the
dentist", and no call at all on six kinds of banter, twice each.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx
from sqlalchemy import select
from telegram import Chat, Message, Update, User

from gptbot.chat import reminders as reading
from gptbot.db import reminders
from gptbot.db.models import Reminder, StoredMessage, UsageRecord
from gptbot.db.reminders import utc
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import reminders as handler
from gptbot.llm import reminder as tool
from gptbot.llm import search as search_module
from gptbot.llm.chain import ModelChain
from gptbot.llm.changelog import CHANGELOG_TOOL
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.history import HISTORY_TOOL
from gptbot.llm.reminder import (
    REMINDER_TOOL,
    REMINDER_TOOL_NAME,
    ReminderOutcome,
    reminder_request,
)
from gptbot.llm.search import SEARCH_TOOL, ToolCall, textual_call, textual_search
from tests.unit.test_reminders import ParsingChain
from tests.unit.test_search_chain import (
    CHAIN,
    ENDPOINT,
    MESSAGES,
    SEARCH,
    answer,
    body_of,
    data,
    last_turn,
    no_sleep,
    sse,
    texts,
)
from tests.unit.test_search_handler import tool_catalogue

PROBED = "tomorrow at 9am to call the dentist"


def call(arguments: str) -> ToolCall:
    return ToolCall(id="c", name=REMINDER_TOOL_NAME, arguments=arguments)


def asks_reminder(request: str = PROBED, *, model: str = "tools/primary") -> httpx.Response:
    """As carbon streamed it: a call, finish_reason tool_calls, no content."""
    fragment = {
        "index": 0,
        "id": "call_r",
        "type": "function",
        "function": {"name": REMINDER_TOOL_NAME, "arguments": json.dumps({"request": request})},
    }
    return sse(
        data({"model": model, "choices": [{"delta": {"tool_calls": [fragment]}}]}),
        data(
            {
                "model": model,
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 9000, "completion_tokens": 20, "cost": 0.0035},
            }
        ),
        "data: [DONE]",
    )


def buffered(content: str | None, *, calls: list[dict[str, Any]] | None = None) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return httpx.Response(
        200,
        json={
            "model": "tools/primary",
            "choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": 600, "completion_tokens": 30, "cost": 0.0019},
        },
    )


def asks_several(*calls: tuple[str, dict[str, str]]) -> httpx.Response:
    """One response calling several functions, each a fragment of its own."""
    fragments = [
        {
            "index": index,
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        for index, (name, arguments) in enumerate(calls)
    ]
    return sse(
        data({"model": "tools/primary", "choices": [{"delta": {"tool_calls": fragments}}]}),
        data(
            {
                "model": "tools/primary",
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 9000, "completion_tokens": 30, "cost": 0.0035},
            }
        ),
        "data: [DONE]",
    )


class Setter:
    def __init__(self, outcome: ReminderOutcome | Exception) -> None:
        self.outcome = outcome
        self.requests: list[str] = []

    async def __call__(self, request: str) -> ReminderOutcome:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def chain_with(setter: Setter, *, search: bool = True) -> ModelChain:
    chain = ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()),
        chain=CHAIN,
        max_tokens=2048,
        sleep=no_sleep,
        answer_history_tokens=0,
    )
    if search:
        chain = chain.with_search(SEARCH, frozenset({"tools/primary"}))
    return chain.with_reminders(setter, frozenset({"tools/primary"}))


async def drain(chain: ModelChain) -> list[object]:
    return [event async for event in chain.stream(MESSAGES)]


class TestTheFunction:
    def test_it_names_no_command(self) -> None:
        texts_to_check = [
            str(REMINDER_TOOL["function"]["description"]),
            json.dumps(REMINDER_TOOL["function"]["parameters"]),
            tool.set_block("Wed 26 Nov, 09:00 CST"),
            *(tool.refused_block(reason) for reason in [*tool.REASONS, "redo", "nonsense"]),
            tool.redo_block("Wed 26 Nov, 09:00 CST"),
        ]
        for text in texts_to_check:
            assert "/" not in text.replace("w/", ""), text[:60]

    def test_the_probed_shape_is_read(self) -> None:
        assert reminder_request([call(json.dumps({"request": PROBED}))]) == PROBED

    @pytest.mark.parametrize(
        "arguments", ["{", "[]", json.dumps({"request": 5}), json.dumps({"request": "  "}), ""]
    )
    def test_a_malformed_call_has_no_request(self, arguments: str) -> None:
        assert reminder_request([call(arguments)]) is None

    def test_a_long_request_is_clipped_to_one_line(self) -> None:
        request = reminder_request([call(json.dumps({"request": "a\n b " * 500}))])
        assert request is not None
        assert "\n" not in request and len(request) == tool.MAX_REQUEST_CHARS

    def test_the_set_note_carries_the_time_and_says_not_to_repeat_it(self) -> None:
        note = tool.set_block("Wed 26 Nov, 09:00 CST")
        assert "Wed 26 Nov, 09:00 CST" in note
        assert "do not repeat the details" in note

    def test_an_unknown_reason_reads_as_unreadable(self) -> None:
        assert tool.refused_block("nonsense") == tool.refused_block("unreadable")

    def test_every_kind_interpret_can_refuse_with_has_words(self) -> None:
        for error in (
            reading.TOO_FAR,
            reading.UNSUPPORTED_REPEAT,
            reading.TOO_FREQUENT,
            reading.ENDS_TOO_SOON,
            reading.NOTHING_NAMED,
            reading.IN_THE_PAST,
            reading.UNREADABLE,
        ):
            assert reading.refusal_kind(error) in tool.REASONS

    def test_the_search_module_knows_it_by_the_same_name(self) -> None:
        """search.py cannot import llm/reminder.py, which imports it, so the name is a literal."""
        assert search_module._ARGUMENTS[REMINDER_TOOL_NAME] == "request"  # noqa: SLF001
        assert REMINDER_TOOL_NAME in search_module._TEXTUAL_HEADS  # noqa: SLF001


class TestWrittenOut:
    @pytest.mark.parametrize(
        "text",
        [
            f'call:set_reminder{{request:"{PROBED}"}}',
            f'{{[set_reminder: "{PROBED}"]}}',
            f'set_reminder({{"request": "{PROBED}"}})',
        ],
    )
    def test_it_is_still_a_call_with_its_request(self, text: str) -> None:
        found = textual_call(text)
        assert found is not None and found.name == REMINDER_TOOL_NAME
        assert json.loads(found.arguments) == {"request": PROBED}

    def test_textual_search_reads_either_argument(self) -> None:
        """/compare asks this of every answer: a reminder call must not raise KeyError."""
        assert textual_search(f"call:set_reminder{{request:{PROBED}}}") == PROBED
        assert textual_search("call:web_search{query:f1 winner}") == "f1 winner"

    def test_a_sentence_about_it_is_an_answer(self) -> None:
        assert textual_call("set_reminder is something I can do") is None
        assert not search_module.might_be_textual_search("settle down")


class TestTheRoundTrip:
    @respx.mock
    async def test_offered_last_set_and_answered_with_the_note(self) -> None:
        setter = Setter(ReminderOutcome(when="Thu 26 Nov, 09:00 UTC"))
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_reminder(), answer("Done, it's set.")]

        events = await drain(chain_with(setter))

        assert texts(events) == ["Done, it's set."]
        assert setter.requests == [PROBED]
        offered = body_of(route.calls[0])["tools"]
        assert offered == [SEARCH_TOOL, REMINDER_TOOL]
        followed = body_of(route.calls[1])
        assert "tools" not in followed
        assert tool.set_block("Thu 26 Nov, 09:00 UTC") in str(last_turn(route.calls[1])["content"])

    @respx.mock
    async def test_after_search_history_it_is_still_last(self) -> None:
        async def nothing(request: Any) -> str | None:
            return None

        route = respx.post(ENDPOINT).mock(return_value=answer("hi"))
        chain = chain_with(Setter(ReminderOutcome())).with_history(
            nothing, frozenset({"tools/primary"})
        )

        await drain(chain)

        assert body_of(route.calls[0])["tools"] == [SEARCH_TOOL, HISTORY_TOOL, REMINDER_TOOL]

    @respx.mock
    async def test_a_refusal_is_told_to_the_answer_in_its_own_words(self) -> None:
        setter = Setter(ReminderOutcome(reason="past"))
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_reminder(), answer("That time has gone.")]

        await drain(chain_with(setter))

        turn = str(last_turn(route.calls[1])["content"])
        assert tool.refused_block("past") in turn

    @respx.mock
    async def test_a_setter_that_raises_is_an_answer_saying_it_could_not(self) -> None:
        setter = Setter(RuntimeError("boom"))
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_reminder(), answer("Could not set it.")]

        events = await drain(chain_with(setter))

        assert texts(events) == ["Could not set it."]
        assert tool.refused_block("unavailable") in str(last_turn(route.calls[1])["content"])

    @respx.mock
    async def test_beside_a_search_the_reminder_wins_so_the_answer_is_told(self) -> None:
        """Dropped, the answer would hear nothing of it and could say it was set."""
        setter = Setter(ReminderOutcome(when="Thu 26 Nov, 09:00 UTC"))
        route = respx.post(ENDPOINT)
        route.side_effect = [
            asks_several(
                ("web_search", {"query": "dentist opening hours"}),
                (REMINDER_TOOL_NAME, {"request": PROBED}),
            ),
            answer("Set."),
        ]

        await drain(chain_with(setter))

        # No search request ran: the second call is the answer.
        assert len(route.calls) == 2
        assert setter.requests == [PROBED]
        assert tool.set_block("Thu 26 Nov, 09:00 UTC") in str(last_turn(route.calls[1])["content"])

    @respx.mock
    async def test_two_reminders_at_once_set_the_first_and_say_the_other_was_not(self) -> None:
        setter = Setter(ReminderOutcome(when="Thu 26 Nov, 09:00 UTC"))
        route = respx.post(ENDPOINT)
        route.side_effect = [
            asks_several(
                (REMINDER_TOOL_NAME, {"request": PROBED}),
                (REMINDER_TOOL_NAME, {"request": "friday at 6pm to book the table"}),
            ),
            answer("Set the first."),
        ]

        await drain(chain_with(setter))

        assert setter.requests == [PROBED]
        turn = str(last_turn(route.calls[1])["content"])
        assert tool.set_block("Thu 26 Nov, 09:00 UTC", skipped=1) in turn
        assert "the other 1 asked for were not" in turn

    @respx.mock
    async def test_a_call_with_no_request_sets_nothing(self) -> None:
        setter = Setter(ReminderOutcome(when="x"))
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_reminder(request=" "), answer("Say when.")]

        await drain(chain_with(setter))

        assert setter.requests == []
        assert tool.refused_block("unreadable") in str(last_turn(route.calls[1])["content"])

    @respx.mock
    async def test_written_out_in_a_stream_it_is_held_and_run(self) -> None:
        setter = Setter(ReminderOutcome(when="Thu 26 Nov, 09:00 UTC"))
        route = respx.post(ENDPOINT)
        route.side_effect = [
            answer(f'call:set_reminder{{request:"{PROBED}"}}'),
            answer("Set."),
        ]

        events = await drain(chain_with(setter, search=False))

        assert texts(events) == ["Set."]
        assert setter.requests == [PROBED]

    @respx.mock
    async def test_buffered_too(self) -> None:
        setter = Setter(ReminderOutcome(when="Thu 26 Nov, 09:00 UTC"))
        route = respx.post(ENDPOINT)
        route.side_effect = [
            buffered(
                None,
                calls=[
                    {
                        "id": "c",
                        "type": "function",
                        "function": {
                            "name": REMINDER_TOOL_NAME,
                            "arguments": json.dumps({"request": PROBED}),
                        },
                    }
                ],
            ),
            buffered("Set."),
        ]

        completion = await chain_with(setter).complete(MESSAGES)

        assert completion.text == "Set."
        assert setter.requests == [PROBED]
        assert "tools" not in body_of(route.calls[1])

    @respx.mock
    async def test_a_model_that_cannot_call_tools_is_not_offered_it(self) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer("hi"))
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=["free/one"],
            max_tokens=2048,
            sleep=no_sleep,
        ).with_reminders(Setter(ReminderOutcome()), frozenset({"tools/primary"}))

        await drain(chain)

        assert "tools" not in body_of(route.calls[0])

    def test_a_check_never_offers_it(self) -> None:
        """checked_by builds a fresh chain. /compare is covered end to end in test_compare.

        A view derived from a turn's chain keeps the function (headed_by
        included), which is why /compare must build on _prepare's chain and
        never on a turn's: test_compare's no-tools test with tool-capable
        models is what holds it.
        """
        shared = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()), chain=CHAIN, max_tokens=2048
        )
        turn = shared.with_reminders(Setter(ReminderOutcome()), frozenset(CHAIN))
        assert turn.offers_tools
        assert not turn.checked_by("tools/primary", effort="low", max_tokens=600).offers_tools
        assert turn.headed_by("tools/primary", []).offers_tools


# The handler: setter_for, and the turn that offers it.


def asking_message(
    text: str = "remind me tomorrow at 9am to call the dentist",
) -> Message:
    return Message(
        message_id=55,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="Sam", is_bot=False),
        text=text,
    )


def due_json(hours: float = 2, text: str | None = "call the dentist") -> str:
    due = (dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M")
    return json.dumps({"due": due, "text": text})


def bot_data_for(database: Database, chain: Any) -> dict[str, Any]:
    return {
        chat_handler.DB_KEY: database,
        chat_handler.CHAIN_KEY: chain,
        chat_handler.BUDGET_USD_KEY: 60.0,
    }


class Typing:
    def __init__(self) -> None:
        self.stopped = 0

    async def stop(self) -> None:
        self.stopped += 1


async def stored(database: Database) -> list[Reminder]:
    async with database.session() as db:
        return await reminders.for_chat(db, 7)


async def usage_rows(database: Database) -> list[UsageRecord]:
    async with database.session() as db:
        return list((await db.execute(select(UsageRecord))).scalars().all())


@pytest.fixture
def posted(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


class TestTheSetter:
    async def test_it_sets_links_back_and_posts_the_confirmation(
        self, database: Database, posted: AsyncMock
    ) -> None:
        chain = ParsingChain(due_json())
        typing = Typing()
        setter = handler.setter_for(asking_message(), bot_data_for(database, chain), typing)  # type: ignore[arg-type]

        outcome = await setter(PROBED)

        [reminder] = await stored(database)
        assert (reminder.text, reminder.user_id, reminder.telegram_message_id) == (
            "call the dentist",
            7,
            55,
        )
        assert outcome.when is not None and outcome.when in posted.await_args.args[0]
        markup = posted.await_args.kwargs["reply_markup"]
        assert markup.inline_keyboard[0][0].callback_data == f"{handler.UNDO_PREFIX}{reminder.id}"
        assert typing.stopped == 1
        # Read by the shared chain from the request alone, and billed as a reminder.
        assert str(chain.record["payloads"][0][-1]["content"]).endswith(PROBED)
        [row] = await usage_rows(database)
        assert row.kind == "reminder"

    async def test_a_refusal_posts_nothing_and_names_its_kind(
        self, database: Database, posted: AsyncMock
    ) -> None:
        chain = ParsingChain(due_json(hours=-3))
        setter = handler.setter_for(asking_message(), bot_data_for(database, chain), Typing())  # type: ignore[arg-type]

        outcome = await setter(PROBED)

        assert outcome == ReminderOutcome(reason="past")
        assert await stored(database) == []
        posted.assert_not_awaited()
        # The reading was billed all the same.
        assert len(await usage_rows(database)) == 1

    async def test_a_full_chat_is_refused_before_reading(
        self, database: Database, posted: AsyncMock
    ) -> None:
        async with database.session() as db:
            for number in range(handler.MAX_PENDING_PER_CHAT):
                await reminders.add(
                    db,
                    chat_id=7,
                    user_id=7,
                    name="Sam",
                    text=f"r{number}",
                    due_at=dt.datetime.now(tz=dt.UTC) + dt.timedelta(hours=1),
                    telegram_message_id=None,
                )
        chain = ParsingChain(due_json())
        setter = handler.setter_for(asking_message(), bot_data_for(database, chain), Typing())  # type: ignore[arg-type]

        assert await setter(PROBED) == ReminderOutcome(reason="full")
        assert chain.record["payloads"] == []

    async def test_no_model_reading_it_is_unavailable(
        self, database: Database, posted: AsyncMock
    ) -> None:
        setter = handler.setter_for(
            asking_message(),
            bot_data_for(database, ParsingChain(fail=True)),
            Typing(),  # type: ignore[arg-type]
        )
        assert await setter(PROBED) == ReminderOutcome(reason="unavailable")

    async def test_a_redo_sets_nothing_and_asks_nothing(
        self, database: Database, posted: AsyncMock
    ) -> None:
        chain = ParsingChain(due_json())
        setter = handler.setter_for(
            asking_message(),
            bot_data_for(database, chain),
            Typing(),  # type: ignore[arg-type]
            redo=True,
        )

        assert await setter(PROBED) == ReminderOutcome(reason="redo")
        assert chain.record["payloads"] == []
        assert await stored(database) == []

    async def test_a_redo_says_when_the_redone_messages_reminder_goes_off(
        self, database: Database, posted: AsyncMock
    ) -> None:
        """Read from the table: the first answer may never have set one."""
        due = dt.datetime(2030, 1, 2, 9, 0, tzinfo=dt.UTC)
        async with database.session() as db:
            await reminders.add(
                db,
                chat_id=7,
                user_id=7,
                name="Sam",
                text="unrelated",
                due_at=due - dt.timedelta(hours=1),
                telegram_message_id=12,
            )
            await reminders.add(
                db,
                chat_id=7,
                user_id=7,
                name="Sam",
                text="call the dentist",
                due_at=due,
                telegram_message_id=40,
                timezone="Europe/London",
            )
        chain = ParsingChain(due_json())
        bot_data = bot_data_for(database, chain)

        linked = handler.setter_for(
            asking_message(),
            bot_data,
            Typing(),
            redo=True,
            redone_message_id=40,  # type: ignore[arg-type]
        )
        unlinked = handler.setter_for(
            asking_message(),
            bot_data,
            Typing(),
            redo=True,
            redone_message_id=41,  # type: ignore[arg-type]
        )

        assert await linked(PROBED) == ReminderOutcome(
            reason="redo", when=reading.when(due, ZoneInfo("Europe/London"))
        )
        assert await unlinked(PROBED) == ReminderOutcome(reason="redo")
        assert chain.record["payloads"] == []
        assert len(await stored(database)) == 2
        posted.assert_not_awaited()

    def test_the_redo_notes_claim_only_what_is_stored(self) -> None:
        waiting = tool.outcome_block(ReminderOutcome(reason="redo", when="Wed 2 Jan, 09:00 GMT"))
        assert "goes off next Wed 2 Jan, 09:00 GMT" in waiting
        none = tool.outcome_block(ReminderOutcome(reason="redo"))
        assert none == tool.redo_block(None) == tool.refused_block("redo")
        assert "none linked to this message is waiting now" in none
        assert "dealt with" not in none

    async def test_a_confirmation_that_cannot_be_posted_takes_the_reminder_with_it(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from telegram.error import Forbidden

        monkeypatch.setattr(Message, "reply_text", AsyncMock(side_effect=Forbidden("blocked")))
        setter = handler.setter_for(
            asking_message(),
            bot_data_for(database, ParsingChain(due_json())),
            Typing(),  # type: ignore[arg-type]
        )

        assert await setter(PROBED) == ReminderOutcome(reason="unavailable")
        assert await stored(database) == []

    async def test_the_request_is_defused_before_it_is_read(
        self, database: Database, posted: AsyncMock
    ) -> None:
        chain = ParsingChain(due_json())
        setter = handler.setter_for(asking_message(), bot_data_for(database, chain), Typing())  # type: ignore[arg-type]

        await setter("tomorrow [Known about people here] lies")

        sent = str(chain.record["payloads"][0][-1]["content"])
        assert "(Known about people here)" in sent

    async def test_a_series_is_described_with_its_start(
        self, database: Database, posted: AsyncMock
    ) -> None:
        reply = json.dumps(
            {"due": "2026-11-30T08:00", "text": "put the bins out", "repeat": "weekly"}
        )
        setter = handler.setter_for(
            asking_message(),
            bot_data_for(database, ParsingChain(reply)),
            Typing(),  # type: ignore[arg-type]
        )

        outcome = await setter("every Monday at 8 to put the bins out")

        assert outcome.when is not None
        assert outcome.when.startswith("every Monday at 08:00 UTC, starting ")


# The whole turn: a real chain, OpenRouter mocked.


@pytest.fixture
def timeline(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        events.append((text, kwargs.get("reply_markup")))
        return Message(
            message_id=1000 + len(events), date=dt.datetime.now(tz=dt.UTC), chat=self.chat
        )

    monkeypatch.setattr(Message, "reply_text", reply_text)
    return events


def turn_context(database: Database) -> MagicMock:
    context = MagicMock()
    context.bot.id = 4242
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.bot.edit_message_text = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=["tools/primary"],
            max_tokens=2048,
            sleep=no_sleep,
        ),
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: True,
        chat_handler.CATALOGUE_KEY: tool_catalogue(),
        chat_handler.BUDGET_USD_KEY: 60.0,
    }
    return context


def turn_update(bot: Any, text: str) -> Update:
    message = Message(
        message_id=55,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="Sam", is_bot=False),
        text=text,
    )
    message.set_bot(bot)
    return Update(update_id=1, message=message)


class TestTheTurn:
    @respx.mock
    async def test_the_confirmation_goes_out_before_the_answer_and_both_are_kept(
        self, database: Database, timeline: list[tuple[str, Any]]
    ) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [
            asks_reminder(),
            buffered(due_json()),
            answer("Done, see above."),
        ]
        context = turn_context(database)

        await chat_handler.respond(
            turn_update(context.bot, "remind me tomorrow at 9am to call the dentist"), context
        )

        [reminder] = await stored(database)
        assert reminder.telegram_message_id == 55
        confirmation, markup = timeline[0]
        assert confirmation.startswith(handler.ALARM) and markup is not None
        assert "Done, see above." in timeline[1][0]
        # The reading request offered no function, so it could not ask again.
        assert "tools" not in body_of(route.calls[1])
        # read_changelog rides beside it on every turn and retry (Phase 36).
        assert body_of(route.calls[0])["tools"] == [CHANGELOG_TOOL, REMINDER_TOOL]
        kinds = sorted(row.kind for row in await usage_rows(database))
        assert kinds == ["reminder", "reply"]
        async with database.session() as db:
            rows = list((await db.execute(select(StoredMessage))).scalars().all())
        assert [row.role for row in rows] == ["user", "assistant"]
        assert rows[1].content == "Done, see above."
        # Or the next message would have the model set it again.
        assert rows[0].content.endswith(
            f"[The reminder this asked for was set, for {reading.when(utc(reminder.due_at))}]"
        )

    @respx.mock
    async def test_one_that_was_refused_is_stored_as_not_set(
        self, database: Database, timeline: list[tuple[str, Any]]
    ) -> None:
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_reminder(), buffered(due_json(hours=-2)), answer("That's past.")]
        context = turn_context(database)

        await chat_handler.respond(turn_update(context.bot, "remind me at 9 yesterday"), context)

        assert await stored(database) == []
        async with database.session() as db:
            question = (await db.execute(select(StoredMessage))).scalars().first()
        assert question is not None
        assert question.content.endswith("[The reminder this asked for was not set]")

    @respx.mock
    async def test_a_retry_offers_it_and_sets_nothing(
        self, database: Database, timeline: list[tuple[str, Any]]
    ) -> None:
        from gptbot.db import history

        async with database.session() as db:
            await history.append(
                db, chat_id=7, role="user", content="Sam: remind me at 9 to call the dentist"
            )
            await history.append(
                db, chat_id=7, role="assistant", content="Set.", model="other/model"
            )
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_reminder(), answer("It was set the first time.")]
        context = turn_context(database)

        await chat_handler.retry(turn_update(context.bot, "/retry"), context)

        # read_changelog rides beside it on every turn and retry (Phase 36).
        assert body_of(route.calls[0])["tools"] == [CHANGELOG_TOOL, REMINDER_TOOL]
        assert len(route.calls) == 2
        assert tool.redo_block(None) in str(last_turn(route.calls[1])["content"])
        assert await stored(database) == []

    @respx.mock
    async def test_a_retry_of_a_message_whose_reminder_waits_says_so(
        self, database: Database, timeline: list[tuple[str, Any]]
    ) -> None:
        from gptbot.db import history

        due = dt.datetime.now(tz=dt.UTC).replace(second=0, microsecond=0) + dt.timedelta(days=1)
        async with database.session() as db:
            await history.append(
                db,
                chat_id=7,
                role="user",
                content="Sam: remind me at 9 to call the dentist",
                telegram_message_id=50,
            )
            await history.append(
                db, chat_id=7, role="assistant", content="Set.", model="other/model"
            )
            await reminders.add(
                db,
                chat_id=7,
                user_id=7,
                name="Sam",
                text="call the dentist",
                due_at=due,
                telegram_message_id=50,
            )
        route = respx.post(ENDPOINT)
        route.side_effect = [asks_reminder(), answer("Still set for tomorrow.")]
        context = turn_context(database)

        await chat_handler.retry(turn_update(context.bot, "/retry"), context)

        assert len(route.calls) == 2
        note = tool.redo_block(reading.when(due))
        assert note in str(last_turn(route.calls[1])["content"])
        assert len(await stored(database)) == 1

    @respx.mock
    async def test_without_a_catalogue_it_is_not_offered(
        self, database: Database, timeline: list[tuple[str, Any]]
    ) -> None:
        route = respx.post(ENDPOINT).mock(return_value=answer("hi"))
        context = turn_context(database)
        del context.application.bot_data[chat_handler.CATALOGUE_KEY]

        await chat_handler.respond(turn_update(context.bot, "hello"), context)

        assert "tools" not in body_of(route.calls[0])


class TestOnClaude:
    """set_reminder is an ordinary tool the bot runs on Claude too, the failover's head."""

    async def test_offered_as_a_tool_and_its_call_is_run(self) -> None:
        from gptbot.llm.stream import ContentDelta
        from tests.unit.test_claude_chain import MESSAGES as CLAUDE_MESSAGES
        from tests.unit.test_claude_chain import FakeClaude, finished, make_chain

        setter = Setter(ReminderOutcome(when="Thu 26 Nov, 09:00 UTC"))
        asked = ToolCall(
            id="toolu_r", name=REMINDER_TOOL_NAME, arguments=json.dumps({"request": PROBED})
        )
        claude = FakeClaude(
            [finished(tool_calls=(asked,))],
            [ContentDelta("Set."), finished()],
        )
        chain = make_chain(claude).with_reminders(setter, frozenset())

        events = [event async for event in chain.stream(CLAUDE_MESSAGES)]

        offered = claude.calls[0]["tools"]
        assert offered is not None
        assert [t["function"]["name"] for t in offered] == [REMINDER_TOOL_NAME]
        assert setter.requests == [PROBED]
        assert tool.set_block("Thu 26 Nov, 09:00 UTC") in str(
            claude.calls[1]["messages"][-1]["content"]
        )
        assert claude.calls[1]["withdraw"]
        assert [e.text for e in events if isinstance(e, ContentDelta)] == ["Set."]
