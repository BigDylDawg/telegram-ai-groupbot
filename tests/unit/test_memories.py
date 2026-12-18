"""/remember, /memory, /forgetme: the limits, the buttons, and a fact reaching a turn."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from telegram import Chat, Message, Update, User
from telegram.error import BadRequest

from gptbot.chat import memories as remembered
from gptbot.chat import persona as voice
from gptbot.chat import recall
from gptbot.chat.persona import PERSONAS, SYSTEM_PROMPT, system_prompt
from gptbot.chat.session import build
from gptbot.chat.tokens import estimate_tokens
from gptbot.core.identity import RoleCache
from gptbot.db import chatter as chatter_db
from gptbot.db import history as history_db
from gptbot.db import memories
from gptbot.db.models import Memory, StoredMessage
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import memories as handler
from gptbot.handlers.commands import keep_days
from gptbot.llm.client import Completion

# What /forgetme quotes when nothing overrides HISTORY_KEEP_DAYS.
KEEP_DAYS = keep_days({})


def fact(text: str, *, user_id: int = 7, name: str | None = "Sam") -> remembered.Fact:
    return remembered.Fact(user_id=user_id, name=name, text=text)


def row(text: str, *, user_id: int = 7, name: str | None = "Sam", row_id: int = 1) -> Memory:
    return Memory(id=row_id, chat_id=7, user_id=user_id, name=name, text=text)


async def keep(
    database: Database,
    text: str = "I'm vegetarian",
    *,
    chat_id: int = 7,
    user_id: int = 7,
    name: str | None = "Sam",
) -> int:
    async with database.session() as db:
        stored = await memories.add(db, chat_id=chat_id, user_id=user_id, name=name, text=text)
        return stored.id


async def kept(database: Database, chat_id: int = 7) -> list[str]:
    async with database.session() as db:
        return [m.text for m in await memories.for_chat(db, chat_id)]


def context_for(database: Database, args: list[str] | None = None, **extra: Any) -> MagicMock:
    context = MagicMock()
    context.args = args or []
    context.application.bot_data = {chat_handler.DB_KEY: database, **extra}
    return context


def command(
    name: str, *args: str, user: User | None = None, chat_id: int = 7, chat_type: str = "private"
) -> Update:
    msg = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=chat_type),
        from_user=user if user is not None else User(id=7, first_name="Sam", is_bot=False),
        text=" ".join([f"/{name}", *args]),
    )
    return Update(update_id=1, message=msg)


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


class TestTheNote:
    def test_nothing_kept_is_no_note(self) -> None:
        assert remembered.render([]) is None

    def test_each_fact_is_under_its_authors_name_and_id(self) -> None:
        note = remembered.render([fact("I'm vegetarian"), fact("I live in Leeds", user_id=9)])

        assert note == (
            f"{remembered.HEADER}\n- Sam (id 7): I'm vegetarian\n- Sam (id 9): I live in Leeds"
        )

    def test_a_nameless_author_still_reads(self) -> None:
        assert "- someone (id 7): x" in (remembered.render([fact("x", name=None)]) or "")

    def test_it_rides_between_the_date_and_the_message(self) -> None:
        payload = build(
            [], "Sam: hi", token_budget=8000, today=dt.date(2026, 9, 22), memories="[note]"
        )

        lines = str(payload[-1]["content"]).split("\n")
        assert lines[0].startswith("[Today is")
        assert lines[1] == "[note]"
        assert lines[2] == "Sam: hi"
        assert payload[0]["content"] == SYSTEM_PROMPT

    def test_it_counts_against_the_history_budget(self) -> None:
        history = [
            StoredMessage(id=i, chat_id=7, role="user" if i % 2 else "assistant", content="x" * 240)
            for i in range(1, 41)
        ]
        without = build(history, "hi", token_budget=4000)
        with_note = build(history, "hi", token_budget=4000, memories="y" * 2400)

        assert len(with_note) < len(without)

    def test_the_model_is_never_told_how_anything_is_kept(self) -> None:
        """The owner's rule since 2026-09-23: no command names, no mechanism, in any
        voice or in the facts' own labels. Only that it must not claim to keep things."""
        prompts = [system_prompt(None), *(system_prompt(p.key) for p in PERSONAS)]
        headers = [remembered.HEADER, recall.HEADER, recall.FOOTER]
        headers += [voice.CUSTOM_PREAMBLE, voice.CUSTOM_START, voice.CUSTOM_END]
        headers += [voice.CHARACTER_PREAMBLE, voice.CHARACTER_START, voice.CHARACTER_END]
        # search_history's description and its notes are the one place the model
        # is told older messages can be searched, the owner's choice on
        # 2026-11-24 (Phase 22). They still name no command.
        from gptbot.llm import history as searchable

        exceptions = [
            str(searchable.HISTORY_TOOL["function"]["description"]),
            searchable.found_block(searchable.HistoryRequest("x"), ""),
            searchable.nothing_block(searchable.HistoryRequest("x")),
        ]
        # set_reminder's description and its notes tell the model a reminder
        # can be set, the owner's choice on 2026-11-25 (Phase 33). They still
        # name no command, /remind and /reminders included.
        from gptbot.llm import reminder as reminding

        exceptions += [
            str(reminding.REMINDER_TOOL["function"]["description"]),
            reminding.set_block("Wed 26 Nov, 09:00 UTC"),
            *(reminding.refused_block(reason) for reason in [*reminding.REASONS, "redo"]),
            reminding.redo_block("Wed 26 Nov, 09:00 UTC"),
        ]
        # read_changelog hands the model the changelog, which names commands,
        # /remember and /forgetme among them: the owner's choice on 2026-11-30
        # (Phase 36), told this rule first. The function and its notes still
        # name none, and the changelog reaches the model only when it asks.
        # The birthday greeting's request (Phase 38) is not an exception: it
        # names nothing about how the date was kept.
        from gptbot.chat import birthdays as born
        from gptbot.llm import changelog as changes

        headers.append(born.greeting_request("Sam"))
        exceptions += [
            str(changes.CHANGELOG_TOOL["function"]["description"]),
            changes.read_block(""),
            changes.unread_block(),
        ]
        for text in [*prompts, *headers, *exceptions]:
            for leak in (
                "/remember",
                "/memory",
                "/forgetme",
                "/learn",
                "/remind",
                "asked you to remember",
            ):
                assert leak not in text, (leak, text[:60])
        assert "Never say that you will remember something" in " ".join(SYSTEM_PROMPT.split())


class TestTheLimits:
    def test_a_normal_fact_is_accepted(self) -> None:
        assert remembered.refusal([], fact("I'm vegetarian")) is None

    def test_an_empty_one_gets_the_usage(self) -> None:
        assert remembered.refusal([], fact("")) == remembered.USAGE

    def test_too_long(self) -> None:
        text = "x" * (remembered.MAX_FACT_CHARS + 1)
        assert remembered.refusal([], fact(text)) == remembered.TOO_LONG.format(
            limit=remembered.MAX_FACT_CHARS
        )

    def test_the_same_fact_twice_ignoring_case(self) -> None:
        refused = remembered.refusal([row("I'm vegetarian")], fact("i'm VEGETARIAN"))
        assert refused == remembered.ALREADY

    def test_someone_elses_identical_fact_is_not_a_duplicate(self) -> None:
        assert (
            remembered.refusal([row("I'm vegetarian", user_id=9)], fact("I'm vegetarian")) is None
        )

    def test_a_person_can_fill_their_own_allowance_and_no_more(self) -> None:
        full = [row(f"fact {i}", row_id=i) for i in range(remembered.MAX_FACTS_PER_PERSON)]
        assert remembered.refusal(full, fact("one more")) == remembered.PERSON_FULL.format(
            limit=remembered.MAX_FACTS_PER_PERSON
        )
        # Someone else in the same chat is unaffected.
        assert remembered.refusal(full, fact("mine", user_id=9)) is None

    def test_the_chat_fills_by_size(self) -> None:
        # Long facts from many people: the token cap binds before any count.
        people = range(100, 100 + remembered.MAX_FACTS_PER_CHAT)
        long = [row("y" * remembered.MAX_FACT_CHARS, user_id=u, row_id=u) for u in people]
        under: list[Memory] = []
        refused: str | None = None
        for memory in long:
            refused = remembered.refusal(under, fact(memory.text, user_id=memory.user_id))
            if refused is not None:
                break
            under.append(memory)

        assert refused == remembered.CHAT_FULL
        assert len(under) < remembered.MAX_FACTS_PER_CHAT
        assert estimate_tokens(remembered.render(under) or "") <= remembered.NOTE_TOKEN_CAP

    def test_the_chat_fills_by_count_when_every_fact_is_short(self) -> None:
        tiny = [row("x", user_id=u, row_id=u) for u in range(remembered.MAX_FACTS_PER_CHAT)]
        assert remembered.refusal(tiny, fact("y", user_id=10_000)) == remembered.CHAT_FULL

    def test_a_full_personal_allowance_fits_under_the_chat_cap(self) -> None:
        """The person talking can always have all of theirs, with a long name."""
        mine = [
            row("x" * remembered.MAX_FACT_CHARS, name="A" * 32, user_id=10**12, row_id=i)
            for i in range(remembered.MAX_FACTS_PER_PERSON)
        ]
        assert estimate_tokens(remembered.render(mine) or "") <= remembered.NOTE_TOKEN_CAP

    def test_a_full_chat_lists_in_one_message(self) -> None:
        """/memory relies on the cap on storing to fit Telegram's 4096 characters."""
        full: list[Memory] = []
        user = 1
        while True:
            candidate = fact("w" * remembered.MAX_FACT_CHARS, user_id=user, name="B" * 32)
            if remembered.refusal(full, candidate) is not None:
                break
            full.append(row(candidate.text, user_id=user, name=candidate.name, row_id=user))
            user += 1

        assert len(handler.render_list(full)) < 4096


class TestRemember:
    async def test_it_is_kept_as_typed_and_confirmed(
        self, database: Database, reply: AsyncMock
    ) -> None:
        update = command("remember", "I'm", "vegetarian")

        await handler.remember(update, context_for(database, ["I'm", "vegetarian"]))

        assert await kept(database) == ["I'm vegetarian"]
        assert reply.await_args.args[0] == handler.SAVED.format(text="I'm vegetarian")

    async def test_the_author_and_their_name_are_recorded(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await handler.remember(command("remember", "x"), context_for(database, ["x"]))

        async with database.session() as db:
            stored = (await db.execute(select(Memory))).scalar_one()
        assert (stored.chat_id, stored.user_id, stored.name) == (7, 7, "Sam")

    async def test_nothing_to_keep_gets_the_usage(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await handler.remember(command("remember"), context_for(database))

        assert reply.await_args.args[0] == remembered.USAGE
        assert await kept(database) == []

    async def test_a_refusal_stores_nothing_and_says_why(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await keep(database, "I'm vegetarian")

        await handler.remember(
            command("remember", "I'm", "vegetarian"), context_for(database, ["I'm", "vegetarian"])
        )

        assert reply.await_args.args[0] == remembered.ALREADY
        assert await kept(database) == ["I'm vegetarian"]

    async def test_no_sender_keeps_nothing(self, database: Database, reply: AsyncMock) -> None:
        update = MagicMock()
        update.effective_message.from_user = None

        await handler.remember(update, context_for(database, ["x"]))

        assert await kept(database) == []


class TestListing:
    async def test_nothing_kept(self, database: Database, reply: AsyncMock) -> None:
        await handler.list_memories(command("memory"), context_for(database))

        assert reply.await_args.args[0] == handler.NONE_KEPT

    async def test_everyone_in_the_chat_is_listed_with_a_button_each(
        self, database: Database, reply: AsyncMock
    ) -> None:
        mine = await keep(database, "I'm vegetarian")
        theirs = await keep(database, "I live in Leeds", user_id=9, name="Alex")

        await handler.list_memories(command("memory"), context_for(database))

        text = reply.await_args.args[0]
        assert "1. Sam: I'm vegetarian" in text
        assert "2. Alex: I live in Leeds" in text
        markup = reply.await_args.kwargs["reply_markup"]
        data = [button.callback_data for row in markup.inline_keyboard for button in row]
        assert data == [f"{handler.DELETE_PREFIX}{mine}", f"{handler.DELETE_PREFIX}{theirs}"]

    async def test_another_chats_facts_are_not_listed(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await keep(database, chat_id=8)

        await handler.list_memories(command("memory"), context_for(database))

        assert reply.await_args.args[0] == handler.NONE_KEPT


def tap(data: str, *, user_id: int = 7, chat_id: int = 7, chat_type: str = "private") -> MagicMock:
    update = MagicMock()
    update.callback_query.data = data
    update.callback_query.answer = AsyncMock()
    update.callback_query.edit_message_text = AsyncMock()
    update.callback_query.edit_message_reply_markup = AsyncMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = chat_type
    update.effective_user.id = user_id
    return update


class TestDeleting:
    async def test_the_author_deletes_theirs(self, database: Database) -> None:
        memory_id = await keep(database)
        update = tap(f"{handler.DELETE_PREFIX}{memory_id}")

        await handler.on_memory_action(update, context_for(database))

        assert await kept(database) == []
        update.callback_query.answer.assert_awaited_once_with("Deleted.")
        assert update.callback_query.edit_message_text.await_args.args[0] == handler.NONE_KEPT

    async def test_the_list_is_redrawn_with_what_is_left(self, database: Database) -> None:
        gone = await keep(database, "first")
        await keep(database, "second")
        update = tap(f"{handler.DELETE_PREFIX}{gone}")

        await handler.on_memory_action(update, context_for(database))

        body = update.callback_query.edit_message_text.await_args.args[0]
        assert "second" in body
        assert "first" not in body

    @pytest.mark.parametrize(
        ("role", "bot_owner", "deleted"),
        [
            ("member", False, False),
            ("admin", False, False),
            ("chat owner", False, True),
            ("member", True, True),
        ],
    )
    async def test_besides_the_author_only_the_bot_or_group_owner_can_delete(
        self, database: Database, role: str, bot_owner: bool, deleted: bool
    ) -> None:
        """The reminder rule, with a role lookup that answers as a real group's does."""
        memory_id = await keep(database, user_id=7)
        update = tap(f"{handler.DELETE_PREFIX}{memory_id}", user_id=99, chat_type="supergroup")
        roles = MagicMock()
        roles.__class__ = RoleCache
        roles.role_for = AsyncMock(return_value=role)
        context = context_for(
            database,
            **{
                chat_handler.ROLES_KEY: roles,
                chat_handler.OWNER_KEY: 99 if bot_owner else None,
            },
        )

        await handler.on_memory_action(update, context)

        assert (await kept(database) == []) is deleted
        answer = update.callback_query.answer.await_args.args[0]
        assert answer == ("Deleted." if deleted else handler.NOT_YOURS)
        if not deleted:
            update.callback_query.edit_message_text.assert_not_awaited()

    async def test_one_from_another_chat_cannot_be_touched(self, database: Database) -> None:
        memory_id = await keep(database, chat_id=8)
        update = tap(f"{handler.DELETE_PREFIX}{memory_id}", chat_id=7)

        await handler.on_memory_action(update, context_for(database))

        assert await kept(database, chat_id=8) == ["I'm vegetarian"]
        assert update.callback_query.answer.await_args.args[0] == handler.GONE

    @pytest.mark.parametrize("data", ["mem:del:abc", "mem:other:1", "mem:"])
    async def test_malformed_data_is_answered_and_ignored(
        self, database: Database, data: str
    ) -> None:
        await keep(database)
        update = tap(data)

        await handler.on_memory_action(update, context_for(database))

        update.callback_query.answer.assert_awaited_once_with()
        update.callback_query.edit_message_text.assert_not_awaited()
        assert await kept(database) == ["I'm vegetarian"]


class TestRetiredButtons:
    """The daily notes /learn posted are still in the chat, Keep and Forget and all."""

    @pytest.mark.parametrize("prefix", handler.RETIRED_PREFIXES)
    async def test_a_tap_deletes_nothing_even_where_the_id_was_reused(
        self, database: Database, prefix: str
    ) -> None:
        memory_id = await keep(database)
        update = tap(f"{prefix}{memory_id}")

        await handler.on_memory_action(update, context_for(database))

        assert await kept(database) == ["I'm vegetarian"]
        update.callback_query.answer.assert_awaited_once_with(handler.RETIRED, show_alert=True)
        update.callback_query.edit_message_reply_markup.assert_awaited_once_with(reply_markup=None)
        update.callback_query.edit_message_text.assert_not_awaited()

    async def test_buttons_that_cannot_be_removed_are_still_answered(
        self, database: Database
    ) -> None:
        update = tap(f"{handler.RETIRED_PREFIXES[0]}1")
        update.callback_query.edit_message_reply_markup.side_effect = BadRequest(
            "Message to edit not found"
        )

        await handler.on_memory_action(update, context_for(database))

        update.callback_query.answer.assert_awaited_once_with(handler.RETIRED, show_alert=True)


class TestForgetMe:
    async def test_only_the_senders_facts_in_this_chat_go(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await keep(database, "mine here")
        await keep(database, "theirs here", user_id=9)
        await keep(database, "mine elsewhere", chat_id=8)

        await handler.forget_me(command("forgetme"), context_for(database))

        assert await kept(database) == ["theirs here"]
        assert await kept(database, chat_id=8) == ["mine elsewhere"]
        assert reply.await_args.args[0] == handler.FORGOTTEN.format(
            facts=1, messages=0, days=KEEP_DAYS
        )

    async def test_kept_messages_go_too_and_only_the_senders(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """What the /monitor announcement promises /forgetme does."""
        for user_id, text in ((7, "mine"), (9, "theirs")):
            async with database.session() as db:
                await chatter_db.add(
                    db,
                    chat_id=7,
                    user_id=user_id,
                    speaker=f"U (id {user_id})",
                    text=text,
                    telegram_message_id=user_id,
                    created_at=dt.datetime.now(tz=dt.UTC),
                )

        await handler.forget_me(command("forgetme"), context_for(database))

        async with database.session() as db:
            assert [row.text for row in await chatter_db.recent(db, 7, limit=10)] == ["theirs"]
        assert reply.await_args.args[0] == handler.FORGOTTEN.format(
            facts=0, messages=1, days=KEEP_DAYS
        )

    async def test_nothing_to_forget(self, database: Database, reply: AsyncMock) -> None:
        await handler.forget_me(command("forgetme"), context_for(database))

        assert reply.await_args.args[0] == handler.NOTHING_TO_FORGET.format(days=KEEP_DAYS)

    @pytest.mark.parametrize("keeps_a_fact", [True, False])
    async def test_it_says_the_conversation_stays_because_it_does(
        self, database: Database, reply: AsyncMock, keeps_a_fact: bool
    ) -> None:
        """/forgetme cannot reach history, so it must not claim to have.

        Until 2026-09-23 it said "I deleted everything I kept about you" while
        the sender's turns, with their name and ID, stayed in `messages`.
        """
        if keeps_a_fact:
            await keep(database, "mine here")
        async with database.session() as db:
            await history_db.append(db, chat_id=7, role="user", content="hi", speaker="Sam (id 7)")

        await handler.forget_me(command("forgetme"), context_for(database))

        async with database.session() as db:
            assert [m.content for m in await history_db.recent(db, 7)] == ["hi"]
        said = reply.await_args.args[0]
        assert handler.CONVERSATION_STAYS.format(days=KEEP_DAYS) in said
        assert "everything" not in said


class TestAFactReachesTheTurn:
    """A fact that is stored and never sent does nothing, and every other test passes."""

    def turn_context(self, chain: MagicMock, database: Database) -> MagicMock:
        context = MagicMock()
        context.bot.id = 42
        context.bot.username = "gptbot"
        context.bot.send_chat_action = AsyncMock()
        context.application.bot_data = {
            chat_handler.CHAIN_KEY: chain,
            chat_handler.DB_KEY: database,
            chat_handler.BUDGET_KEY: 8000,
            chat_handler.STREAM_KEY: False,
        }
        return context

    def chain(self) -> MagicMock:
        chain = MagicMock()
        chain.for_chat.return_value = chain
        chain.without_walled.return_value = chain
        chain.with_background.return_value = chain
        chain.complete = AsyncMock(
            return_value=Completion(
                text="an answer",
                model="p/primary",
                provider="Test",
                prompt_tokens=1,
                completion_tokens=1,
                reasoning_tokens=0,
                cached_tokens=0,
            )
        )
        return chain

    def turn(self, chat_id: int = 7) -> Update:
        msg = Message(
            message_id=1,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=chat_id, type=Chat.PRIVATE),
            from_user=User(id=7, first_name="Sam", is_bot=False),
            text="what should I cook",
        )
        return Update(update_id=1, message=msg)

    async def test_it_rides_on_the_current_turn_only(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await keep(database, "I'm vegetarian")
        chain = self.chain()

        await chat_handler.respond(self.turn(), self.turn_context(chain, database))

        payload = chain.complete.await_args.args[0]
        assert "- Sam (id 7): I'm vegetarian" in payload[-1]["content"]
        assert "vegetarian" not in payload[0]["content"]

    async def test_it_is_never_stored_in_history(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await keep(database, "I'm vegetarian")

        await chat_handler.respond(self.turn(), self.turn_context(self.chain(), database))

        async with database.session() as db:
            rows = list((await db.execute(select(StoredMessage))).scalars().all())
        assert rows
        assert all("vegetarian" not in stored.content for stored in rows)

    async def test_a_fact_from_another_chat_never_arrives(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Told privately, never raised in the group: facts are per chat."""
        await keep(database, "I'm interviewing at Acme", chat_id=7)
        chain = self.chain()

        await chat_handler.respond(self.turn(chat_id=-100), self.turn_context(chain, database))

        payload = chain.complete.await_args.args[0]
        assert all("Acme" not in str(message["content"]) for message in payload)
        assert remembered.HEADER not in str(payload[-1]["content"])
