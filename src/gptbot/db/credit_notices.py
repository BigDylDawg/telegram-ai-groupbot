"""Heads-ups about the Claude credit already sent, per chat (Phase 19).

The rows are the job's memory. The credit wall lives in memory and a deploy
forgets it, so these are what stop a restart repeating an "out" or losing one.
"""

from __future__ import annotations

import datetime as dt

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import CreditNotice, NoticeKind


async def sent(session: AsyncSession, chat_id: int) -> list[CreditNotice]:
    """Every notice this chat has been sent, oldest first. A few a month."""
    result = await session.execute(
        select(CreditNotice)
        .where(CreditNotice.chat_id == chat_id)
        .order_by(CreditNotice.sent_at, CreditNotice.id)
    )
    return list(result.scalars().all())


async def record(
    session: AsyncSession,
    *,
    chat_id: int,
    kind: NoticeKind,
    cycle_start: dt.datetime,
    sent_at: dt.datetime,
) -> None:
    session.add(CreditNotice(chat_id=chat_id, kind=kind, cycle_start=cycle_start, sent_at=sent_at))
