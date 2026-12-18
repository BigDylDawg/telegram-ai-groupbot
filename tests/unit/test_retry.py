"""/retry: redo the latest reply on a different model, replacing it in history."""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy import select
from telegram import Chat, Message, Update, User

from gptbot.chat import persona as voices
from gptbot.db import history, memories, preferences
from gptbot.db.models import StoredMessage, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import Completion, OpenRouterClient
from gptbot.llm.errors import LLMUnavailable
from gptbot.llm.stream import ContentDelta, StreamFinished

QUESTION = "T (id 7): what is 2 + 2?"
NEW_ANSWER = "Four. The last one was wrong."


class RetryChain:
    """Answers as whichever model heads it. Every view shares one record."""

    def __init__(
        self,
        models: list[str] | None = None,
        *,
        record: dict[str, list[Any]] | None = None,
        fail: bool = False,
    ) -> None:
        self._chain = models if models is not None else ["p/primary", "f/one"]
        self.record = (
            record if record is not None else {"excluded": [], "payloads": [], "served": []}
        )
        self.fail = fail

    @property
    def chain(self) -> list[str]:
        return list(self._chain)

    def excluding(self, model: str) -> RetryChain:
        self.record["excluded"].append(model)
        kept = [m for m in self._chain if m != model] or self._chain
        return RetryChain(kept, record=self.record, fail=self.fail)

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    async def complete(self, messages: Any) -> Completion:
        if self.fail:
            raise LLMUnavailable("all down")
        self.record["payloads"].append(messages)
        self.record["served"].append(self._chain[0])
        return Completion(
            text=NEW_ANSWER,
            model=self._chain[0],
            provider="Test",
            prompt_tokens=10,
            completion_tokens=5,
            reasoning_tokens=0,
            cached_tokens=0,
            cost=0.001,
        )

    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        self.record["payloads"].append(messages)
        self.record["served"].append(self._chain[0])
        yield ContentDelta(NEW_ANSWER)
        yield StreamFinished(
            model=self._chain[0],
            provider="Test",
            finish_reason="stop",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
        )


def context_for(
    chain: Any, database: Database, *, stream: bool = False, limiter: Any = None
) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.bot.edit_message_text = AsyncMock()
    bot_data: dict[str, Any] = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: stream,
    }
    if limiter is not None:
        bot_data[chat_handler.LIMITER_KEY] = limiter
    context.application.bot_data = bot_data
    return context


def retry_command(bot: Any = None) -> Update:
    msg = Message(
        message_id=50,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text="/retry",
    )
    if bot is not None:
        msg.set_bot(bot)
    return Update(update_id=1, message=msg)


async def seed(
    database: Database,
    *,
    question: str = QUESTION,
    answer: str = "5",
    model: str | None = "p/primary",
) -> None:
    async with database.session() as db:
        await history.append(db, chat_id=7, role="user", content=question, telegram_message_id=10)
        await history.append(db, chat_id=7, role="assistant", content=answer, model=model)


async def stored(database: Database) -> list[StoredMessage]:
    async with database.session() as db:
        return await history.recent(db, 7)


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


class TestRetry:
    async def test_the_latest_reply_is_replaced_in_place(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Same rows, same IDs: only the answer text and its model change."""
        await seed(database)
        before = [row.id for row in await stored(database)]

        await chat_handler.retry(retry_command(), context_for(RetryChain(), database))

        rows = await stored(database)
        assert [row.id for row in rows] == before
        assert rows[0].content == QUESTION
        assert rows[1].content == NEW_ANSWER
        assert rows[1].model == "f/one"

    async def test_it_asks_a_different_model(self, database: Database, reply: AsyncMock) -> None:
        await seed(database, model="p/primary")
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        assert chain.record["excluded"] == ["p/primary"]
        assert chain.record["served"] == ["f/one"]

    async def test_the_question_is_asked_again_without_the_old_answer(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await seed(database, answer="5")
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        payload = chain.record["payloads"][0]
        assert str(payload[-1]["content"]).endswith(QUESTION)
        assert all(message["content"] != "5" for message in payload)

    async def test_earlier_history_is_still_sent(
        self, database: Database, reply: AsyncMock
    ) -> None:
        async with database.session() as db:
            await history.append(db, chat_id=7, role="user", content="T (id 7): hi")
            await history.append(db, chat_id=7, role="assistant", content="hey")
        await seed(database)
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        contents = [message["content"] for message in chain.record["payloads"][0]]
        assert "T (id 7): hi" in contents
        assert "hey" in contents

    async def test_the_new_answer_is_sent_and_tagged(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await seed(database)

        await chat_handler.retry(retry_command(), context_for(RetryChain(), database))

        text = reply.await_args.args[0]
        assert text.startswith(NEW_ANSWER)
        assert text.endswith("via <code>f/one</code>")

    async def test_the_retry_is_counted_as_spend(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await seed(database)

        await chat_handler.retry(retry_command(), context_for(RetryChain(), database))

        async with database.session() as db:
            record = (await db.execute(select(UsageRecord))).scalar_one()
        assert record.cost == pytest.approx(0.001)
        assert record.model == "f/one"

    async def test_the_chats_persona_applies(self, database: Database, reply: AsyncMock) -> None:
        await seed(database)
        async with database.session() as db:
            await preferences.set_persona(db, 7, "roast")
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        assert chain.record["payloads"][0][0]["content"] == voices.system_prompt("roast")

    async def test_the_chats_memories_apply(self, database: Database, reply: AsyncMock) -> None:
        """A retry is the same turn, so what the chat keeps rides on it too."""
        await seed(database)
        async with database.session() as db:
            await memories.add(db, chat_id=7, user_id=7, name="T", text="I'm vegetarian")
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        assert "- T (id 7): I'm vegetarian" in chain.record["payloads"][0][-1]["content"]

    async def test_a_reply_stored_without_a_model_uses_the_normal_chain(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Replies from before the column existed carry no model to avoid."""
        await seed(database, model=None)
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        assert chain.record["excluded"] == []
        assert chain.record["served"] == ["p/primary"]

    async def test_a_streamed_retry_replaces_it_too(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
            return Message(
                message_id=99, date=dt.datetime.now(tz=dt.UTC), chat=self.chat, text=text
            )

        monkeypatch.setattr(Message, "reply_text", reply_text)
        await seed(database)
        context = context_for(RetryChain(), database, stream=True)

        await chat_handler.retry(retry_command(context.bot), context)

        rows = await stored(database)
        assert rows[1].content == NEW_ANSWER
        assert rows[1].model == "f/one"


class TestWhenThereIsNothingToRetry:
    async def test_an_empty_chat(self, database: Database, reply: AsyncMock) -> None:
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        assert reply.await_args.args[0] == chat_handler.NOTHING_TO_RETRY
        assert chain.record["payloads"] == []

    async def test_a_chat_whose_last_row_is_not_a_reply(
        self, database: Database, reply: AsyncMock
    ) -> None:
        async with database.session() as db:
            await history.append(db, chat_id=7, role="user", content=QUESTION)
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        assert reply.await_args.args[0] == chat_handler.NOTHING_TO_RETRY
        assert chain.record["payloads"] == []

    async def test_a_reply_to_an_image(self, database: Database, reply: AsyncMock) -> None:
        """The image itself is never stored, so the question cannot be asked again."""
        await seed(database, question="T (id 7): what is this?\n\n[attached image: photo_x.jpg]")
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database))

        assert reply.await_args.args[0] == chat_handler.CANNOT_RETRY_IMAGE
        assert chain.record["payloads"] == []


class TestAFailedRetry:
    async def test_it_leaves_the_old_answer_and_records_nothing(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Never persist a turn the user did not see."""
        await seed(database, answer="5")

        await chat_handler.retry(retry_command(), context_for(RetryChain(fail=True), database))

        assert reply.await_args.args[0] == chat_handler.UNAVAILABLE
        rows = await stored(database)
        assert rows[1].content == "5"
        assert rows[1].model == "p/primary"
        async with database.session() as db:
            assert (await db.execute(select(UsageRecord))).first() is None

    async def test_a_throttled_sender_is_refused_before_anything_runs(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """A retry is a completion, so it counts against the same limit as a message."""
        await seed(database)
        limiter = MagicMock()
        limiter.check.return_value = 30.0
        chain = RetryChain()

        await chat_handler.retry(retry_command(), context_for(chain, database, limiter=limiter))

        assert "faster than I can keep up" in reply.await_args.args[0]
        assert chain.record["payloads"] == []


def real_chain(models: list[str]) -> ModelChain:
    return ModelChain(
        OpenRouterClient("k", client=httpx.AsyncClient()), chain=models, max_tokens=4000
    )


class TestExcluding:
    def test_the_model_is_dropped_and_the_order_kept(self) -> None:
        chain = real_chain(["a/one", "b/two", "c/three"])
        assert chain.excluding("b/two").chain == ["a/one", "c/three"]

    def test_excluding_the_head_promotes_the_next(self) -> None:
        chain = real_chain(["a/one", "b/two", "c/three"])
        assert chain.excluding("a/one").chain == ["b/two", "c/three"]

    def test_a_model_not_in_the_chain_changes_nothing(self) -> None:
        """What openrouter/free routed to is not an entry, so it cannot be avoided."""
        chain = real_chain(["a/one", "openrouter/free"])
        assert chain.excluding("vendor/whatever-it-routed-to").chain == [
            "a/one",
            "openrouter/free",
        ]

    def test_the_only_model_is_kept(self) -> None:
        """The same model answering again beats nobody answering."""
        chain = real_chain(["a/one"])
        assert chain.excluding("a/one").chain == ["a/one"]

    def test_the_shared_chain_is_left_alone(self) -> None:
        chain = real_chain(["a/one", "b/two"])
        chain.excluding("a/one")
        assert chain.chain == ["a/one", "b/two"]


class TestReplaceReply:
    async def test_content_and_model_change_and_the_id_does_not(self, database: Database) -> None:
        await seed(database)
        answer_id = (await stored(database))[1].id

        async with database.session() as db:
            assert await history.replace_reply(db, answer_id, "four", model="f/one", voice="roast")

        redone = (await stored(database))[1]
        assert (redone.id, redone.content) == (answer_id, "four")
        assert (redone.model, redone.voice) == ("f/one", "roast")

    async def test_a_missing_row_says_so(self, database: Database) -> None:
        async with database.session() as db:
            assert await history.replace_reply(db, 12345, "four", model=None, voice=None) is False

    async def test_a_persons_message_is_never_replaced(self, database: Database) -> None:
        await seed(database)
        question_id = (await stored(database))[0].id

        async with database.session() as db:
            assert (
                await history.replace_reply(db, question_id, "four", model=None, voice=None)
                is False
            )

        assert (await stored(database))[0].content == QUESTION
