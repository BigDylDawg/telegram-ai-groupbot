"""Which changelog release went to which group (Phase 41, /announce)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import Announcement


async def announced(session: AsyncSession, version: str) -> set[int]:
    """The groups this version was already posted to."""
    result = await session.execute(
        select(Announcement.chat_id).where(Announcement.version == version)
    )
    return {int(chat) for chat in result.scalars().all()}


async def record(session: AsyncSession, chat_id: int, version: str) -> None:
    if await session.get(Announcement, (chat_id, version)) is None:
        session.add(Announcement(chat_id=chat_id, version=version))
