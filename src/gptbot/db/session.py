"""Async engine and session factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from gptbot.db import archive, notes, recall
from gptbot.db.models import Base
from gptbot.log import get_logger

log = get_logger(__name__)


def pin_pragmas(dbapi_connection: Any, connection_record: object) -> None:
    """Zero deleted rows on disk rather than leave them readable in free pages.

    Already on in the shipping image, but only because Debian builds SQLite
    that way. Another base image could turn it off without anything saying so,
    and every promise that something is deleted (the purges, /forgetme, a
    dropped column) would quietly become a promise that it is hidden.
    Migrations use it too: a batch migration rebuilds a table and frees the
    old one's pages.
    """
    del connection_record
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA secure_delete = ON")
    cursor.close()


def create_engine(url: str) -> AsyncEngine:
    """An async engine with pin_pragmas on every SQLite connection it opens."""
    engine = create_async_engine(url, future=True)
    if engine.dialect.name == "sqlite":
        event.listen(engine.sync_engine, "connect", pin_pragmas)
    return engine


class Database:
    """Owns the engine, and hands out sessions."""

    def __init__(self, url: str) -> None:
        self._engine: AsyncEngine = create_engine(url)
        self._sessionmaker = async_sessionmaker(self._engine, expire_on_commit=False)

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """A session that commits on success and rolls back on failure."""
        async with self._sessionmaker() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def create_all(self) -> None:
        """Create tables directly, for tests and first boot.

        Production schema changes go through Alembic. This exists so a test can
        build a database in memory without running migrations. The recall
        index is not a mapped table, so its statements run here too.
        """
        async with self._engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            for statement in (*recall.SCHEMA, *notes.SCHEMA, *archive.SCHEMA):
                await connection.exec_driver_sql(statement)

    async def healthy(self) -> bool:
        """A real query, not a file check.

        A read-only volume or a corrupt database looks fine on disk and fails
        on first use, so the probe has to actually touch the database.
        """
        async with self._sessionmaker() as session:
            await session.execute(text("SELECT 1"))
        return True

    async def aclose(self) -> None:
        await self._engine.dispose()
        log.info("database_closed")
