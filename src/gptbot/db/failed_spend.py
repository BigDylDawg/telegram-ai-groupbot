"""Recording requests that were billed and gave no answer (llm/billed.py).

A row of its own, kind `failed`, never folded into the answer that follows:
that one may come from the other API, and cash and Claude credit are told
apart by the row's model.
"""

from __future__ import annotations

import asyncio

from sqlalchemy.exc import SQLAlchemyError

from gptbot.db import usage
from gptbot.db.models import FAILED
from gptbot.db.session import Database
from gptbot.llm.billed import Billed
from gptbot.log import get_logger

log = get_logger(__name__)

# The chat a row is stored under when none was named. Never a real chat's ID.
NO_CHAT = 0


class FailedSpend:
    """Writes each one in the background, since the chain may be about to answer."""

    def __init__(self, database: Database) -> None:
        self._database = database
        self._running: set[asyncio.Task[None]] = set()

    def __call__(self, chat_id: int | None, billed: Billed) -> None:
        task = asyncio.create_task(self._write(chat_id, billed))
        self._running.add(task)
        task.add_done_callback(self._running.discard)

    async def drain(self) -> None:
        """Wait for the rows still being written, before the database closes."""
        await asyncio.gather(*self._running, return_exceptions=True)

    async def _write(self, chat_id: int | None, billed: Billed) -> None:
        tokens = billed.tokens
        try:
            async with self._database.session() as db:
                await usage.record(
                    db,
                    chat_id=NO_CHAT if chat_id is None else chat_id,
                    model=billed.model,
                    prompt_tokens=tokens.prompt,
                    completion_tokens=tokens.completion,
                    cost=tokens.cost,
                    cached_tokens=tokens.cached,
                    cache_write_tokens=tokens.cache_write,
                    provider=billed.provider,
                    kind=FAILED,
                    streamed=False,
                )
        except SQLAlchemyError as exc:
            log.warning("failed_spend_not_recorded", error=str(exc)[:200])
