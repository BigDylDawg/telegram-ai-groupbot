"""Memory end to end: through the handler, into the database, and back out.

These go through `respond` rather than calling the storage layer directly, so
they cover the wiring as well as the pieces.
"""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Message, MessageEntity, TextQuote, Update, User

from gptbot.db import history
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.client import Completion

BOT_ID = 42
GROUP = -1001234567890


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


class RecordingChain:
    """Captures the payload it is asked to complete."""

    def __init__(self, answer: str = "an answer") -> None:
        self.answer = answer
        self.payloads: list[list[dict[str, str]]] = []

    # The handler reads the configured chain to validate a stored pin, so a
    # double has to answer that too. led_by is not exercised here: these tests
    # never pin, and a double that silently reordered nothing would hide a bug
    # rather than expose one.
    @property
    def chain(self) -> list[str]:
        return ["p/primary"]

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    async def complete(self, messages: list[dict[str, str]]) -> Completion:
        self.payloads.append(messages)
        return Completion(
            text=self.answer,
            model="p/primary",
            provider="Test",
            prompt_tokens=1,
            completion_tokens=1,
            reasoning_tokens=0,
            cached_tokens=0,
        )

    @property
    def last(self) -> list[dict[str, str]]:
        return self.payloads[-1]


def context_for(chain: Any, database: Database) -> MagicMock:
    context = MagicMock()
    context.bot.id = BOT_ID
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        # Buffered path: these exercise memory, not streaming.
        chat_handler.STREAM_KEY: False,
    }
    return context


def message(
    text: str,
    *,
    chat_id: int = 7,
    is_group: bool = False,
    user_id: int = 7,
    name: str = "Alice",
    message_id: int = 1,
    reply_to: Message | None = None,
    quote: str | None = None,
) -> Update:
    """A message addressed to the bot.

    In a group the bot only answers a mention or a reply to itself, so a group
    message here is prefixed with "@gptbot" and carries the matching entity.
    Without that the handler correctly ignores it, and the test would be
    asserting against silence.
    """
    replying_to_bot = (
        reply_to is not None and reply_to.from_user is not None and reply_to.from_user.id == BOT_ID
    )

    entities: tuple[MessageEntity, ...] = ()
    # A reply to the bot addresses it on its own. Anything else in a group
    # needs the mention, including a reply to another person.
    if is_group and not replying_to_bot:
        handle = "@gptbot"
        text = f"{handle} {text}"
        entities = (MessageEntity(type=MessageEntity.MENTION, offset=0, length=len(handle)),)

    msg = Message(
        message_id=message_id,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=Chat.GROUP if is_group else Chat.PRIVATE),
        from_user=User(id=user_id, first_name=name, is_bot=False),
        text=text,
        entities=entities,
        reply_to_message=reply_to,
        quote=None if quote is None else TextQuote(text=quote, position=0, is_manual=True),
    )
    return Update(update_id=message_id, message=msg)


def bot_message(text: str, chat_id: int = 7) -> Message:
    return Message(
        message_id=99,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat_id, type=Chat.PRIVATE),
        from_user=User(id=BOT_ID, first_name="Bot", is_bot=True, username="gptbot"),
        text=text,
    )


async def test_second_message_carries_the_first(database: Database, reply: AsyncMock) -> None:
    """The whole point of the phase: a follow-up sees what came before."""
    chain = RecordingChain("Paris")
    context = context_for(chain, database)

    await chat_handler.respond(message("What is the capital of France?"), context)
    await chat_handler.respond(message("What about Germany?", message_id=2), context)

    # Substrings, not equality: a user turn is stored with its speaker prefix.
    contents = " ".join(str(m["content"]) for m in chain.last)
    assert "What is the capital of France?" in contents
    assert "Paris" in contents
    assert str(chain.last[-1]["content"]).endswith("What about Germany?")


async def test_first_message_has_no_history(database: Database, reply: AsyncMock) -> None:
    chain = RecordingChain()
    await chat_handler.respond(message("hello"), context_for(chain, database))

    assert [m["role"] for m in chain.last] == ["system", "user"]


async def test_history_survives_a_restart(reply: AsyncMock, tmp_path: Any) -> None:
    """Phase 3 acceptance criterion, on a real file rather than in memory.

    The Database is rebuilt between turns, which is what a container restart
    amounts to: same file, new process, new engine.
    """
    url = f"sqlite+aiosqlite:///{tmp_path}/gptbot.db"

    first = Database(url)
    await first.create_all()
    chain = RecordingChain("Paris")
    await chat_handler.respond(message("What is the capital of France?"), context_for(chain, first))
    await first.aclose()

    # New process, same volume.
    second = Database(url)
    await chat_handler.respond(
        message("What about Germany?", message_id=2), context_for(chain, second)
    )
    contents = " ".join(str(m["content"]) for m in chain.last)
    await second.aclose()

    assert "What is the capital of France?" in contents
    assert "Paris" in contents


async def test_group_messages_are_attributed_to_their_speaker(
    database: Database, reply: AsyncMock
) -> None:
    chain = RecordingChain()
    context = context_for(chain, database)

    await chat_handler.respond(
        message("what is x", chat_id=GROUP, is_group=True, name="Alice"), context
    )

    # The last line: the current turn opens with today's date, which is context
    # for the model and not part of the attribution under test.
    assert str(chain.last[-1]["content"]).splitlines()[-1] == "Alice (id 7): @gptbot what is x"


async def test_direct_messages_are_attributed_too(database: Database, reply: AsyncMock) -> None:
    """The model is told who it is talking to even when there is only one of them.

    It used to be skipped here as wasted tokens. The ID is what makes the
    attribution useful: a display name is neither unique nor stable.
    """
    chain = RecordingChain()
    await chat_handler.respond(message("what is x"), context_for(chain, database))

    assert str(chain.last[-1]["content"]).splitlines()[-1] == "Alice (id 7): what is x"


async def test_attribution_never_reaches_the_system_prompt(
    database: Database, reply: AsyncMock
) -> None:
    """It rides on the user turn, so the cached prefix stays byte-stable."""
    chain = RecordingChain()
    await chat_handler.respond(message("what is x", user_id=99), context_for(chain, database))

    system = chain.last[0]
    assert system["role"] == "system"
    assert "99" not in system["content"]
    assert "Alice" not in system["content"]


async def test_group_conversation_is_shared_between_speakers(
    database: Database, reply: AsyncMock
) -> None:
    chain = RecordingChain("Paris")
    context = context_for(chain, database)

    await chat_handler.respond(
        message("capital of France?", chat_id=GROUP, is_group=True, user_id=1, name="Alice"),
        context,
    )
    await chat_handler.respond(
        message("and Germany?", chat_id=GROUP, is_group=True, user_id=2, name="Bob", message_id=2),
        context,
    )

    contents = " ".join(m["content"] for m in chain.last)
    assert "Alice (id 1): @gptbot capital of France?" in contents
    assert contents.endswith("Bob (id 2): @gptbot and Germany?")


async def test_quoted_message_becomes_context(database: Database, reply: AsyncMock) -> None:
    """Replying to another person's message pulls it in, though it is not history."""
    chain = RecordingChain()
    quoted = Message(
        message_id=50,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=GROUP, type=Chat.GROUP),
        from_user=User(id=9, first_name="Bob", is_bot=False),
        text="the deploy failed on staging",
    )

    await chat_handler.respond(
        message("what does this mean?", chat_id=GROUP, is_group=True, reply_to=quoted),
        context_for(chain, database),
    )

    content = chain.last[-1]["content"]
    assert "the deploy failed on staging" in content
    assert "Replying to Bob" in content
    assert content.endswith("what does this mean?")


async def test_quoting_a_bot_message_still_in_history_is_not_duplicated(
    database: Database, reply: AsyncMock
) -> None:
    chain = RecordingChain("The capital is Paris.")
    context = context_for(chain, database)

    await chat_handler.respond(message("capital of France?"), context)
    await chat_handler.respond(
        message("why?", message_id=2, reply_to=bot_message("The capital is Paris.")), context
    )

    # Present once, from history, rather than twice.
    assert " ".join(m["content"] for m in chain.last).count("The capital is Paris.") == 1


async def test_quoting_a_bot_message_no_longer_in_history_is_included(
    database: Database, reply: AsyncMock
) -> None:
    """The case that makes quoting worth having: the window scrolled past it."""
    chain = RecordingChain("short")
    context = context_for(chain, database)

    async with database.session() as db:
        await history.append(db, chat_id=7, role="user", content="filler " * 500)

    await chat_handler.respond(
        message("explain", reply_to=bot_message("a fact from long ago")), context
    )

    assert "a fact from long ago" in chain.last[-1]["content"]


class TestPartialQuotes:
    """Telegram sends the highlighted span as `quote`; the span is what was meant."""

    LONG = "First, the deploy failed on staging. " + "Unrelated detail. " * 60 + "Then prod OOMed."

    async def test_the_highlighted_part_is_what_the_model_sees(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Until 2026-11-23 the whole message went, cut at 600 characters, losing the end."""
        chain = RecordingChain()
        theirs = Message(
            message_id=50,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=GROUP, type=Chat.GROUP),
            from_user=User(id=9, first_name="Bob", is_bot=False),
            text=self.LONG,
        )

        await chat_handler.respond(
            message(
                "why?", chat_id=GROUP, is_group=True, reply_to=theirs, quote="Then prod OOMed."
            ),
            context_for(chain, database),
        )

        content = chain.last[-1]["content"]
        assert 'Replying to Bob, about this part: "Then prod OOMed."' in content
        assert "Unrelated detail" not in content

    async def test_a_span_of_a_message_already_in_history_is_still_sent(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """The whole message is not repeated, but which part was meant is new."""
        chain = RecordingChain("Paris is the capital. Berlin is not.")
        context = context_for(chain, database)
        await chat_handler.respond(message("capitals?"), context)

        await chat_handler.respond(
            message(
                "sure?",
                message_id=2,
                reply_to=bot_message("Paris is the capital. Berlin is not."),
                quote="Berlin is not.",
            ),
            context,
        )

        assert 'Replying to you, about this part: "Berlin is not."' in chain.last[-1]["content"]

    async def test_a_span_that_is_the_whole_message_is_an_ordinary_quote(
        self, database: Database, reply: AsyncMock
    ) -> None:
        chain = RecordingChain("The capital is Paris.")
        context = context_for(chain, database)
        await chat_handler.respond(message("capital of France?"), context)

        await chat_handler.respond(
            message(
                "why?",
                message_id=2,
                reply_to=bot_message("The capital is Paris."),
                quote="The capital is Paris.",
            ),
            context,
        )

        assert " ".join(m["content"] for m in chain.last).count("The capital is Paris.") == 1


async def test_reset_clears_the_conversation(database: Database, reply: AsyncMock) -> None:
    from gptbot.handlers import commands

    chain = RecordingChain()
    context = context_for(chain, database)

    await chat_handler.respond(message("remember this"), context)
    await commands.reset(message("/reset", message_id=2), context)
    await chat_handler.respond(message("what did I say?", message_id=3), context)

    assert [m["role"] for m in chain.last] == ["system", "user"]


async def test_reset_only_affects_its_own_chat(database: Database, reply: AsyncMock) -> None:
    from gptbot.handlers import commands

    chain = RecordingChain()
    context = context_for(chain, database)

    await chat_handler.respond(message("dm message"), context)
    await chat_handler.respond(
        message("group message", chat_id=GROUP, is_group=True, message_id=2), context
    )
    await commands.reset(message("/reset", message_id=3), context)

    await chat_handler.respond(
        message("still there?", chat_id=GROUP, is_group=True, message_id=4), context
    )
    assert "group message" in " ".join(m["content"] for m in chain.last)


async def test_a_failed_reply_is_not_stored(database: Database, reply: AsyncMock) -> None:
    """A turn the user never saw must not pollute the next one's context."""
    from gptbot.llm.errors import LLMUnavailable

    failing = MagicMock()
    failing.complete = AsyncMock(side_effect=LLMUnavailable("all down"))
    context = context_for(failing, database)

    await chat_handler.respond(message("this will fail"), context)

    async with database.session() as db:
        assert await history.recent(db, 7) == []


class TestAdminStatus:
    """Admin status is not on the User object: it is a per-chat lookup.

    Which makes the wiring the risk. A role that is fetched but never reaches
    the prompt, or a lookup spent in a direct chat where the answer is always
    nothing, both pass a test of the cache alone.
    """

    @staticmethod
    def _bot_returning(status: str) -> MagicMock:
        member = MagicMock()
        member.status = status
        bot = MagicMock()
        bot.id = BOT_ID
        bot.get_chat_member = AsyncMock(return_value=member)
        return bot

    async def test_a_group_message_carries_the_role(
        self, database: Database, reply: AsyncMock
    ) -> None:
        from gptbot.core.identity import RoleCache

        chain = RecordingChain()
        context = context_for(chain, database)
        context.application.bot_data[chat_handler.ROLES_KEY] = RoleCache()

        update = message("what is x", chat_id=GROUP, is_group=True, name="Alice")
        assert update.message is not None
        update.message.set_bot(self._bot_returning("administrator"))

        await chat_handler.respond(update, context)

        # The last line, since the turn opens with today's date.
        last_line = str(chain.last[-1]["content"]).splitlines()[-1]
        assert last_line == "Alice (id 7, admin): @gptbot what is x"

    async def test_a_direct_message_does_not_spend_the_lookup(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """A direct chat has no administrators, so asking would learn nothing."""
        from gptbot.core.identity import RoleCache

        chain = RecordingChain()
        context = context_for(chain, database)
        context.application.bot_data[chat_handler.ROLES_KEY] = RoleCache()

        bot = self._bot_returning("administrator")
        update = message("what is x")
        assert update.message is not None
        update.message.set_bot(bot)

        await chat_handler.respond(update, context)

        bot.get_chat_member.assert_not_awaited()
        assert str(chain.last[-1]["content"]).splitlines()[-1] == "Alice (id 7): what is x"


async def test_quoting_a_message_loaded_but_outside_the_window_is_included(
    database: Database, reply: AsyncMock
) -> None:
    """Loaded is not shown: the handler reads up to 800 rows and sends ~100.

    Until 2026-09-23 the quote was checked against every row loaded, so a
    reply to one beyond the window was dropped as already present, and the
    model saw neither the quote nor the message.
    """
    async with database.session() as db:
        await history.append(db, chat_id=7, role="user", content="Alice: what is the tide table?")
        await history.append(db, chat_id=7, role="assistant", content="High water at 06:12.")
        for n in range(60):
            await history.append(db, chat_id=7, role="user", content=f"filler {n} " * 20)
            await history.append(db, chat_id=7, role="assistant", content="ok " * 40)
    chain = RecordingChain()

    await chat_handler.respond(
        message("and tomorrow?", message_id=2, reply_to=bot_message("High water at 06:12.")),
        context_for(chain, database),
    )

    window = " ".join(m["content"] for m in chain.last[1:-1])
    assert "High water at 06:12." not in window
    assert 'Replying to you: "High water at 06:12."' in chain.last[-1]["content"]
