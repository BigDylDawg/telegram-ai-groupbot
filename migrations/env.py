"""Alembic environment, wired for the async engine the app uses."""

from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import event
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from gptbot.db.models import Base
from gptbot.db.session import pin_pragmas

config = context.config

# Only when Alembic runs from the command line (`make migrate`). The bot runs
# migrations itself at startup with its logging already configured, and says
# so through configure_logger (db/migrate.py). fileConfig would replace the
# root handler and level with alembic.ini's and, by default, disable every
# logger that already existed: until 2026-09-22 that silenced
# python-telegram-bot's and httpx's warnings for the life of the process.
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def database_url() -> str:
    """The database the bot passed in, else DATABASE_URL; never alembic.ini's.

    alembic.ini leaves sqlalchemy.url empty, which keeps the deployed path and
    any credentials out of a committed file. The bot sets it to the URL
    Settings resolved (db/migrate.py), so migrations run against exactly the
    database the bot opens. Until 2026-09-22 this read the environment only,
    and Settings also reads .env and has a default, neither of which reaches
    os.environ, so a run relying on either failed at startup or could migrate
    a different file. `make migrate` runs in the container, where
    DATABASE_URL is set.
    """
    url = config.get_main_option("sqlalchemy.url") or os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set, so there is nothing to migrate")
    return url


def include_name(name: str | None, type_: str, parent_names: object) -> bool:
    """Leave the recall index out of autogenerate.

    messages_fts and the shadow tables FTS5 keeps beside it are built by
    migration 0017 in SQL, with no mapped model. Without this, `make revision`
    would compare them against the models, find them missing, and write a
    migration that drops them.
    """
    del parent_names
    # notes_fts (0023) is built the same way, for the daily notes, and
    # archive_fts (0035) for the messages a chat keeps for good.
    built = ("messages_fts", "notes_fts", "archive_fts")
    return not (type_ == "table" and name is not None and name.startswith(built))


def run_migrations_offline() -> None:
    context.configure(
        url=database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
        include_name=include_name,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # SQLite cannot ALTER most things in place, so Alembic rebuilds the
        # table instead. Without this, any future column change fails.
        render_as_batch=True,
        include_name=include_name,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = database_url()
    engine = async_engine_from_config(configuration, prefix="sqlalchemy.")
    # A batch migration rebuilds the table and frees the old one's pages, so
    # dropping a column only deletes its data if they are zeroed.
    if engine.dialect.name == "sqlite":
        event.listen(engine.sync_engine, "connect", pin_pragmas)

    async with engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
