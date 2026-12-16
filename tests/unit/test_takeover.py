"""One Claude model finishing a reply another declined part way through."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from gptbot.core.streaming import taken_over
from gptbot.db import history
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.stream import ContentDelta, StreamFinished
from tests.unit.test_stream_handler import StreamingChain, make_context, make_update, sent

__all__ = ["sent"]


def joined(before: str, after: str) -> str:
    surplus, gap = taken_over(before, after)
    return before[: len(before) - surplus] + gap + after


@pytest.mark.parametrize(
    ("before", "after", "whole"),
    [
        # The reply a chat got, shortened: cut back to its last whole sentence.
        (
            "I can't. It's an empty sandbox for running sc",
            "Still nothing to show.",
            "I can't.\n\nStill nothing to show.",
        ),
        # Nothing finished to keep, so the second model has it alone.
        ("An empty sandbox for running sc", "Still nothing.", "Still nothing."),
        # A whole sentence is kept and a paragraph starts.
        ("All done.", "**Still** nothing.", "All done.\n\n**Still** nothing."),
        # Carrying on: mid-word, or after a space.
        ("for running sc", "ripts and such.", "for running scripts and such."),
        ("I went to", " Paris.", "I went to Paris."),
        # Never cut inside code.
        ("Here. Run:\n```python\nx = ", "None\n```", "Here. Run:\n```python\nx = None\n```"),
        ("Run:\n```python\nraise", "ValueError\n```", "Run:\n```python\nraiseValueError\n```"),
    ],
)
def test_how_the_two_parts_join(before: str, after: str, whole: str) -> None:
    assert joined(before, after) == whole


class TakeoverChain(StreamingChain):
    async def stream(self, messages: Any) -> AsyncIterator[Any]:
        yield ContentDelta("I can't. It's an empty box for running sc")
        yield ContentDelta("Still nothing", takes_over=True)
        yield ContentDelta(" to show.")
        yield StreamFinished(
            model="anthropic:claude-opus-4-8", provider="Anthropic", finish_reason="stop", usage={}
        )


async def test_the_chat_and_the_history_get_the_clean_join(
    database: Database, sent: list[str]
) -> None:
    context = make_context(TakeoverChain(), database)
    bot = context.bot

    await chat_handler.respond(make_update(bot), context)

    last = bot.edit_message_text.await_args_list[-1].args[0]
    assert "running sc" not in last and "\n\nStill nothing to show." in last
    async with database.session() as db:
        rows = await history.recent(db, 7, limit=5)
    assert rows[-1].content == "I can't.\n\nStill nothing to show."
