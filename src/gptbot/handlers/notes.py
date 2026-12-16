"""The job that writes each chat's daily note of what it discussed (Phase 23).

PROJECT_PLAN.md 5.14. Hourly rather than at one time of day, so a bot that
was down at that time still writes yesterday's notes: a chat gets one when it
has at least HISTORY_NOTES_MIN_MESSAGES stored for the previous UTC day and
no note for it yet. Never a reply, never sent to a chat; a completion each,
recorded as usage of kind `note`, and skipped past the monthly budget.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, cast

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from gptbot.chat import notes as noting
from gptbot.db import notes, usage
from gptbot.db.models import NOTE, ChatOptOut
from gptbot.db.session import Database
from gptbot.handlers.chat import BUDGET_USD_KEY, CHAIN_KEY, DB_KEY
from gptbot.handlers.chime import CHECK_CHAIN_KEY
from gptbot.llm.chain import ModelChain
from gptbot.llm.errors import LLMError
from gptbot.llm.spend import Wall
from gptbot.log import get_logger

log = get_logger(__name__)

NOTES_MIN_KEY = "notes_min_messages"
INTERVAL_SECONDS = 3600


def _writer(bot_data: dict[str, Any]) -> ModelChain:
    """The chime check's chain when one is configured, else the configured primary alone.

    The lowest-priority traffic the bot sends, like the check: never the free
    chain, whose daily cap is account-wide and belongs to replies.
    """
    own = bot_data.get(CHECK_CHAIN_KEY)
    if isinstance(own, ModelChain):
        return own
    chain = cast(ModelChain, bot_data[CHAIN_KEY])
    return chain.restricted_to([chain.primary])


async def write_daily_notes(context: object) -> None:
    """The job: yesterday's note for every chat that has enough to note and none yet."""
    application = getattr(context, "application", None)
    bot_data: dict[str, Any] = application.bot_data if application else {}
    database = bot_data.get(DB_KEY)
    if not isinstance(database, Database):
        return
    day = dt.datetime.now(tz=dt.UTC).date() - dt.timedelta(days=1)
    minimum = int(bot_data.get(NOTES_MIN_KEY) or 6)
    try:
        async with database.session() as db:
            chats = await notes.chats_to_note(db, day, min_messages=minimum)
            spent = await usage.month_to_date_cost(db)
    except SQLAlchemyError as exc:
        log.warning("notes_unreadable", error=str(exc)[:200])
        return
    if not chats:
        return
    if Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0)).reached:
        log.info("notes_skipped", reason="budget", chats=len(chats))
        return
    # Its own budget on either chain: the check chain's fits a few tokens of
    # JSON, the primary's a whole reply.
    writer = _writer(bot_data).with_max_tokens(noting.MAX_TOKENS)
    for chat_id in chats:
        await _write(database, writer, chat_id, day, minimum)


async def _write(
    database: Database, writer: ModelChain, chat_id: int, day: dt.date, minimum: int
) -> None:
    """One chat's note. Every failure is logged and left for the next pass."""
    async with database.session() as db:
        rows = await notes.day_rows(db, chat_id, day)
        left_out = set(
            (
                await db.execute(select(ChatOptOut.user_id).where(ChatOptOut.chat_id == chat_id))
            ).scalars()
        )
    lines = noting.transcript(rows, left_out=left_out)
    if len(lines) < minimum:
        return
    request = noting.request_for(day, lines)
    try:
        completion = await writer.complete(request.messages)
    except LLMError as exc:
        log.warning("note_failed", chat_id=chat_id, day=str(day), error=str(exc)[:200])
        return
    # Stopped for length: only the lines that were finished are kept.
    cut_short = completion.finish_reason == "length"
    note = noting.read_note(completion.text, cut_short=cut_short)
    async with database.session() as db:
        await usage.record(
            db,
            chat_id=chat_id,
            model=completion.model or "unknown",
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cost=completion.cost,
            cached_tokens=completion.cached_tokens if completion.tokens else None,
            provider=completion.provider,
            streamed=False,
            kind=NOTE,
        )
        # Written even when empty, as a note that says nothing would be
        # retried every hour: a "-" line marks the day done.
        await notes.add(db, chat_id, day, note or "-")
    # Counts only: the note is about what people said.
    log.info(
        "note_written",
        chat_id=chat_id,
        day=str(day),
        lines_read=request.lines,
        note_lines=0 if note is None else note.count("\n") + 1,
        cut_short=cut_short,
        cost_usd=completion.cost,
    )
