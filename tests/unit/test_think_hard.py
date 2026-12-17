"""Asking for one reply to be thought through (Phase 48, PROJECT_PLAN.md 5.35)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
import respx
from telegram import Message

from gptbot.chat.depth import asks_to_think_hard
from gptbot.config import Settings
from gptbot.db import history, preferences
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import commands
from gptbot.llm.budget import CLAUDE_MAX_TOKENS_CEILING
from gptbot.llm.errors import EmptyCompletion, LLMError
from gptbot.llm.stream import ContentDelta, Working
from tests.unit.claude_listing import knowing_client
from tests.unit.test_claude_chain import (
    ENDPOINT,
    MESSAGES,
    FakeClaude,
    answer,
    finished,
    make_chain,
    ok_stream,
)
from tests.unit.test_claude_client import message, text
from tests.unit.test_claude_pins import OPUS, command, context_for, pin
from tests.unit.test_progress import SLOW, slow_context
from tests.unit.test_stream_handler import make_update, sent

__all__ = ["sent"]  # A fixture, imported for its name.

HARD = {
    chat_handler.THINK_HARD_KEY: "xhigh",
    chat_handler.STREAM_KEY: False,
    chat_handler.BUDGET_KEY: 8000,
}


class TestAsking:
    @pytest.mark.parametrize(
        "said",
        [
            "think hard",
            "Think hard: is a hot dog a sandwich",
            "@gptbot think hard about the plan",
            "opus, think hard: which one",
            "please think really hard about this",
            "which laptop should we get? think hard",
            "compare these and think harder!",
            "settle this (think hard)",
            "which one, think hard about it please",
            "which one? think hard @gptbot",
            "remind me to pick one, think hard\n\n[The reminder this asked for was not set]",
        ],
    )
    def test_at_either_end_it_is_a_request(self, said: str) -> None:
        assert asks_to_think_hard(said)

    @pytest.mark.parametrize(
        "said",
        [
            "that one made me think hard",
            "i had to think hard",
            "don't think hard",
            "don\u2019t think hard",
            "I think hard work pays off",
            "think hard work is overrated",
            "think hard hats look good",
            "think hardly any of them came",
            "rethink hard",
            "that one made me think hard @gptbot",
            "they said think hard and then left the room",
        ],
    )
    def test_said_in_passing_it_is_only_words(self, said: str) -> None:
        assert not asks_to_think_hard(said)


class TestTheChain:
    async def test_claude_gets_the_effort_and_the_most_room(self) -> None:
        claude = FakeClaude(answer())
        chain = make_chain(claude, claude_max_tokens=6000)

        await chain.thinking_hard("xhigh").complete(MESSAGES)

        assert claude.calls[0]["effort"] == "xhigh"
        assert claude.calls[0]["max_tokens"] == CLAUDE_MAX_TOKENS_CEILING
        assert chain.claude_effort != "xhigh"

    async def test_with_no_more_room_to_give_it_is_not_asked_twice(self) -> None:
        starved = EmptyCompletion("thought it all", finish_reason="length", reasoning_tokens=1)
        claude = FakeClaude(starved, answer())

        with pytest.raises(LLMError):
            await make_chain(claude, chain=[OPUS]).thinking_hard("xhigh").complete(MESSAGES)

        assert len(claude.calls) == 1

    def test_never_less_than_the_chat_already_has(self) -> None:
        chain = make_chain(FakeClaude()).with_claude_effort("high")
        assert chain.thinking_hard("high") is chain


async def asked(database: Database, words: str, **extra: Any) -> tuple[dict[str, Any], list[Any]]:
    """The body the Claude API was sent for `words`, and what was logged."""
    bodies: list[dict[str, Any]] = []

    def serve(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=message([text("hello")]))

    await pin(database, OPUS)
    context = context_for(database, await knowing_client(serve), **{**HARD, **extra})
    handler = chat_handler.retry if words.startswith("/retry") else chat_handler.respond
    log = MagicMock()
    # Swapped, not captured: structlog caches a logger once another test uses it.
    with patch.object(chat_handler, "log", log):
        await handler(command(words), context)
    said = [call.kwargs for call in log.info.call_args_list if call.args == ("think_hard",)]
    return bodies[-1], said


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock(return_value=MagicMock(spec=Message, message_id=2))
    monkeypatch.setattr(Message, "reply_text", mock)
    return mock


@pytest.mark.usefixtures("reply")
class TestTheTurn:
    async def test_the_words_raise_that_reply_and_are_stored_as_written(
        self, database: Database
    ) -> None:
        body, logs = await asked(database, "which one? think hard")

        assert body["output_config"] == {"effort": "xhigh"}
        assert body["max_tokens"] == CLAUDE_MAX_TOKENS_CEILING
        assert [entry["applied"] for entry in logs] == [True]
        async with database.session() as db:
            rows = await history.recent(db, 7)
        assert rows[0].content.endswith("which one? think hard")

        body, logs = await asked(database, "and the other?")
        assert body["output_config"] == {"effort": "medium"}
        assert logs == []

    async def test_it_goes_over_the_chats_own_effort(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_claude_effort(db, 7, "low")
        body, _ = await asked(database, "think hard: which one")
        assert body["output_config"] == {"effort": "xhigh"}

    async def test_switched_off_they_are_only_words(self, database: Database) -> None:
        body, logs = await asked(
            database, "which one? think hard", **{chat_handler.THINK_HARD_KEY: None}
        )
        assert body["output_config"] == {"effort": "medium"}
        assert logs == []

    async def test_a_retry_can_ask_for_it_of_the_same_model(self, database: Database) -> None:
        """Any other /retry asks a different one, which here has no such setting."""
        async with database.session() as db:
            await history.append(db, chat_id=7, role="user", content="T: which one?")
            await history.append(db, chat_id=7, role="assistant", content="that", model=OPUS)

        body, logs = await asked(database, "/retry think hard")

        assert body["model"] == "claude-opus-5-5"
        assert body["output_config"] == {"effort": "xhigh"}
        assert [entry["applied"] for entry in logs] == [True]


class SlowClaude(FakeClaude):
    """Thinks for a while, runs code, then answers."""

    def stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        events = super().stream(*args, **kwargs)

        async def slowly() -> AsyncIterator[Any]:
            async for event in events:
                await asyncio.sleep(SLOW * 4)
                yield event

        return slowly()


class TestAStreamedReply:
    @pytest.fixture(autouse=True)
    def impatient(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(chat_handler, "QUIET_SECONDS", SLOW)
        monkeypatch.setattr("gptbot.core.progress.MIN_LINE_INTERVAL", 0)

    def context(self, chain: Any, database: Database) -> MagicMock:
        context = slow_context(chain, database)
        context.application.bot_data[chat_handler.THINK_HARD_KEY] = "xhigh"
        return context

    async def test_it_says_so_and_the_answer_takes_over(
        self, database: Database, sent: list[str]
    ) -> None:
        claude = SlowClaude([Working("code"), ContentDelta("That one."), finished()])
        chain = make_chain(claude, chain=[OPUS], claude_max_tokens=6000)
        context = self.context(chain, database)

        await chat_handler.respond(make_update(context.bot, "which one? think hard"), context)

        assert claude.calls[0]["effort"] == "xhigh"
        assert claude.calls[0]["max_tokens"] == CLAUDE_MAX_TOKENS_CEILING
        assert sent == ["<i>Thinking hard...</i>"]
        shown = [call.args[0] for call in context.bot.edit_message_text.await_args_list]
        assert shown[0] == "<i>Running code...</i>"
        assert shown[-1].startswith("That one.")

    @respx.mock
    async def test_another_model_leading_claims_nothing(
        self, database: Database, sent: list[str]
    ) -> None:
        respx.post(ENDPOINT).mock(return_value=ok_stream("p/primary"))
        chain = make_chain(FakeClaude(), chain=["p/primary", OPUS])
        context = self.context(chain, database)

        with patch.object(chat_handler, "log", MagicMock()) as log:
            await chat_handler.respond(make_update(context.bot, "which one? think hard"), context)

        said = [call.kwargs for call in log.info.call_args_list if call.args == ("think_hard",)]
        assert [(entry["applied"], entry["reason"]) for entry in said] == [
            (False, "another model leads")
        ]
        assert not any("Thinking" in text for text in sent)


class TestTheSwitch:
    @pytest.mark.parametrize(("value", "wanted"), [("", None), ("xhigh", "xhigh")])
    def test_blank_is_off(
        self, monkeypatch: pytest.MonkeyPatch, value: str, wanted: str | None
    ) -> None:
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")
        monkeypatch.setenv("ALLOWED_USER_IDS", "1")
        monkeypatch.setenv("LLM_THINK_HARD_EFFORT", value)
        assert Settings(_env_file=None).llm_think_hard_effort == wanted  # type: ignore[call-arg]

    def test_help_mentions_it_only_while_it_works(self) -> None:
        assert "think hard" not in commands.help_text({})
        assert "think hard" in commands.help_text({chat_handler.THINK_HARD_KEY: "xhigh"})
