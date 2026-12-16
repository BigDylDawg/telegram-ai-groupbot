"""What the owner's weekly summary counts, read from rows already kept (Phase 35).

PROJECT_PLAN.md 5.20. Counts only: no query here returns message text, a
member's name or a member's ID. The summary is written in chat/weekly.py,
and the weeks already sent are recorded in `weekly_summaries`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db import prices
from gptbot.db.models import (
    CHIME,
    IMAGE,
    REPLY,
    ChatTraffic,
    Memory,
    Quote,
    Reminder,
    UsageRecord,
    WeeklySummary,
)


@dataclass(frozen=True)
class Figures:
    """The window's counts, across every chat."""

    # Usage rows by kind, replies included.
    kinds: dict[str, int]
    streamed_replies: int
    # Replies by the model that served them, most first.
    models: dict[str, int]
    # Rows whose usage the provider never reported (cached_tokens null), the
    # closest thing to a failure count kept: a failed turn writes nothing.
    # Pictures are left out, written without a cache figure by design.
    estimated: int
    quotes_saved: int
    reminders_waiting: int
    facts_kept: int
    facts_added: int
    # Per chat, for the groups section; the chat module decides which are named.
    replies_by_chat: dict[int, int]
    chimes_by_chat: dict[int, int]
    seen_by_chat: dict[int, int]
    # What replies used, from the columns 0028 added: replies that searched
    # the web and how many searches they ran, replies with a PDF, and replies
    # Claude read for a link. Rows from before 0028 count in none.
    searched_replies: int = 0
    searches: int = 0
    pdf_replies: int = 0
    link_reads: int = 0
    # Models the price watch saw change in the window (0032), newest first:
    # (model, change, was prompt, was completion, now prompt, now completion).
    price_changes: tuple[tuple[str, str, str | None, str | None, str | None, str | None], ...] = ()

    @property
    def rows(self) -> int:
        return sum(self.kinds.values())

    @property
    def estimable(self) -> int:
        """The rows `estimated` counts among: every row but a picture's."""
        return self.rows - self.kinds.get(IMAGE, 0)


async def read(session: AsyncSession, *, since: dt.datetime, now: dt.datetime) -> Figures:
    """Everything the summary counts between `since` and `now`, both UTC."""
    in_window = (UsageRecord.created_at >= since, UsageRecord.created_at <= now)

    kinds = {
        str(kind): int(count)
        for kind, count in (
            await session.execute(
                select(UsageRecord.kind, func.count(UsageRecord.id))
                .where(*in_window)
                .group_by(UsageRecord.kind)
            )
        ).all()
    }
    streamed = (
        await session.execute(
            select(func.count(UsageRecord.id)).where(
                *in_window, UsageRecord.kind == REPLY, UsageRecord.streamed.is_(True)
            )
        )
    ).scalar()
    models = {
        str(model): int(count)
        for model, count in (
            await session.execute(
                select(UsageRecord.model, func.count(UsageRecord.id))
                .where(*in_window, UsageRecord.kind == REPLY)
                .group_by(UsageRecord.model)
                .order_by(func.count(UsageRecord.id).desc(), UsageRecord.model)
            )
        ).all()
    }
    estimated = (
        await session.execute(
            select(func.count(UsageRecord.id)).where(
                *in_window, UsageRecord.cached_tokens.is_(None), UsageRecord.kind != IMAGE
            )
        )
    ).scalar()

    by_chat: dict[str, dict[int, int]] = {}
    for kind in (REPLY, CHIME):
        by_chat[kind] = {
            int(chat): int(count)
            for chat, count in (
                await session.execute(
                    select(UsageRecord.chat_id, func.count(UsageRecord.id))
                    .where(*in_window, UsageRecord.kind == kind)
                    .group_by(UsageRecord.chat_id)
                )
            ).all()
        }
    # Traffic is kept by whole UTC day, so read every day the window touches,
    # the day `since` falls on included. Starting the day after it, as this
    # did at first, left the hours after Monday's send out of every summary
    # (each week began reading on Tuesday), the busy part of the day; this
    # overlaps the last summary by the hours before it instead.
    first_day = since.date()
    seen = {
        int(chat): int(count or 0)
        for chat, count in (
            await session.execute(
                select(ChatTraffic.chat_id, func.sum(ChatTraffic.messages))
                .where(ChatTraffic.day >= first_day, ChatTraffic.day <= now.date())
                .group_by(ChatTraffic.chat_id)
            )
        ).all()
    }

    replies = (*in_window, UsageRecord.kind == REPLY)

    async def count(query: Select[tuple[int]] | Select[tuple[int | None]]) -> int:
        return int((await session.execute(query)).scalar() or 0)

    return Figures(
        kinds=kinds,
        streamed_replies=int(streamed or 0),
        models=models,
        estimated=int(estimated or 0),
        quotes_saved=await count(
            select(func.count(Quote.id)).where(Quote.created_at >= since, Quote.created_at <= now)
        ),
        reminders_waiting=await count(select(func.count(Reminder.id))),
        facts_kept=await count(select(func.count(Memory.id))),
        facts_added=await count(
            select(func.count(Memory.id)).where(
                Memory.created_at >= since, Memory.created_at <= now
            )
        ),
        replies_by_chat=by_chat[REPLY],
        chimes_by_chat=by_chat[CHIME],
        seen_by_chat=seen,
        searched_replies=await count(
            select(func.count(UsageRecord.id)).where(*replies, UsageRecord.web_searches > 0)
        ),
        searches=await count(select(func.sum(UsageRecord.web_searches)).where(*replies)),
        pdf_replies=await count(
            select(func.count(UsageRecord.id)).where(*replies, UsageRecord.pdf.is_(True))
        ),
        link_reads=await count(
            select(func.count(UsageRecord.id)).where(*replies, UsageRecord.link_read.is_(True))
        ),
        price_changes=tuple(
            (
                row.model,
                row.change or "",
                row.was_prompt,
                row.was_completion,
                row.prompt,
                row.completion,
            )
            for row in await prices.changes_between(session, since, now)
        ),
    )


async def sent(session: AsyncSession, week_start: dt.date) -> bool:
    """Whether the summary for the week beginning `week_start` has gone out."""
    return await session.get(WeeklySummary, week_start) is not None


async def record(session: AsyncSession, week_start: dt.date, sent_at: dt.datetime) -> None:
    session.add(WeeklySummary(week_start=week_start, sent_at=sent_at))
