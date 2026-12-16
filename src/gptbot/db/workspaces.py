"""Which of Claude's sandboxes a chat's files are in, for a follow-up (Phase 43).

A sandbox lasts 30 days from its first use and cannot be deleted, so the only
way to let go of one is to forget its ID: /reset, /forgetme and /optout do, and
so does the hourly purge before the 30 days are up.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import CursorResult, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from gptbot.db.models import WorkspaceFile

# A day short of the API's 30, so a sandbox is never named after it expired.
LIFETIME = dt.timedelta(days=29)
# How long a person's own latest files are offered without replying to one.
RECENT = dt.timedelta(hours=24)


@dataclass(frozen=True)
class Found:
    """A sandbox to carry on in, and the files in it, newest first."""

    container_id: str
    names: tuple[str, ...]
    used_at: dt.datetime


async def find(
    session: AsyncSession,
    chat_id: int,
    user_id: int | None,
    *,
    now: dt.datetime,
    message_id: int | None = None,
) -> Found | None:
    """The sandbox of the file in `message_id`, or else of `user_id`'s files of the last day.

    By message for anyone in the chat: the file was posted there. Without one
    only the person's own, so nobody's turn opens on somebody else's files.
    """
    wanted = (
        select(WorkspaceFile.container_id, WorkspaceFile.used_at)
        .where(WorkspaceFile.chat_id == chat_id, WorkspaceFile.born_at > now - LIFETIME)
        .order_by(WorkspaceFile.used_at.desc(), WorkspaceFile.id.desc())
        .limit(1)
    )
    if message_id is not None:
        wanted = wanted.where(WorkspaceFile.telegram_message_id == message_id)
    elif user_id is not None:
        wanted = wanted.where(
            WorkspaceFile.user_id == user_id, WorkspaceFile.used_at > now - RECENT
        )
    else:
        return None
    row = (await session.execute(wanted)).one_or_none()
    if row is None:
        return None
    container_id, used_at = row
    names = (
        await session.execute(
            select(WorkspaceFile.name)
            .where(WorkspaceFile.chat_id == chat_id, WorkspaceFile.container_id == container_id)
            .order_by(WorkspaceFile.id.desc())
        )
    ).scalars()
    return Found(container_id=container_id, names=tuple(dict.fromkeys(names)), used_at=used_at)


async def record(
    session: AsyncSession,
    chat_id: int,
    user_id: int,
    container_id: str,
    files: Sequence[tuple[str, int | None]],
    *,
    now: dt.datetime,
) -> None:
    """Note `files`, as (name, message ID), in `container_id`, and that it was used now."""
    born = await _born(session, chat_id, container_id)
    await session.execute(
        update(WorkspaceFile)
        .where(
            WorkspaceFile.chat_id == chat_id,
            WorkspaceFile.user_id == user_id,
            WorkspaceFile.container_id == container_id,
        )
        .values(used_at=now)
    )
    session.add_all(
        WorkspaceFile(
            chat_id=chat_id,
            user_id=user_id,
            container_id=container_id,
            name=name[:255],
            telegram_message_id=message_id,
            born_at=born or now,
            used_at=now,
        )
        for name, message_id in files
    )


async def record_sender(
    session: AsyncSession,
    chat_id: int,
    user_id: int,
    container_id: str,
    files: Sequence[tuple[str, int | None]],
    *,
    now: dt.datetime,
) -> None:
    """Note `files` as `user_id`'s, who posted them, when someone else's reply opened them.

    For forget_person alone: their words are in that sandbox. Dated as long
    unused, so their own next message does not open on somebody else's work.
    """
    born = await _born(session, chat_id, container_id)
    session.add_all(
        WorkspaceFile(
            chat_id=chat_id,
            user_id=user_id,
            container_id=container_id,
            name=name[:255],
            telegram_message_id=message_id,
            born_at=born or now,
            used_at=now - RECENT,
        )
        for name, message_id in files
    )


async def forget(session: AsyncSession, chat_id: int, container_id: str) -> int:
    """Let go of one sandbox, as when nothing runs in it any more."""
    return await _delete(
        session,
        WorkspaceFile.chat_id == chat_id,
        WorkspaceFile.container_id == container_id,
    )


async def forget_person(session: AsyncSession, chat_id: int, user_id: int) -> int:
    """Let go of every sandbox holding a file of `user_id`'s in this chat, for everyone."""
    theirs = select(WorkspaceFile.container_id).where(
        WorkspaceFile.chat_id == chat_id, WorkspaceFile.user_id == user_id
    )
    return await _delete(
        session, WorkspaceFile.chat_id == chat_id, WorkspaceFile.container_id.in_(theirs)
    )


async def clear(session: AsyncSession, chat_id: int) -> int:
    """Let go of every sandbox of this chat, for /reset."""
    return await _delete(session, WorkspaceFile.chat_id == chat_id)


async def purge(session: AsyncSession, *, now: dt.datetime) -> int:
    """Let go of every sandbox past its life, in every chat."""
    return await _delete(session, WorkspaceFile.born_at <= now - LIFETIME)


async def _born(session: AsyncSession, chat_id: int, container_id: str) -> dt.datetime | None:
    """When this sandbox was first noted, which its 30 days count from."""
    return (
        await session.execute(
            select(func.min(WorkspaceFile.born_at)).where(
                WorkspaceFile.chat_id == chat_id, WorkspaceFile.container_id == container_id
            )
        )
    ).scalar_one_or_none()


async def _delete(session: AsyncSession, *where: Any) -> int:
    result = await session.execute(delete(WorkspaceFile).where(*where))
    return cast(CursorResult[Any], result).rowcount or 0
