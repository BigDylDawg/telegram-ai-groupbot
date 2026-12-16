"""Applying Alembic migrations at startup.

The bot ships as a single container, so waiting for a human to run
`make migrate` after every deploy would mean dropping messages in the gap.
Running `alembic upgrade head` on boot handles a fresh volume and an existing
one identically, and leaves the schema versioned either way.

This is why `Database.create_all` is reserved for tests. Using it in production
would build the schema without stamping alembic_version, and the next real
migration would then fail trying to create a table that already exists.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from alembic import command
from alembic.config import Config

from gptbot.log import get_logger

log = get_logger(__name__)


def migration_root() -> Path:
    """Where alembic.ini and migrations/ live.

    Resolved from the working directory, not from this module. In the runtime
    image the package is installed into the venv under site-packages, so a
    package-relative path would look for the migrations inside site-packages
    and never find them. The Dockerfile copies them next to WORKDIR instead.
    """
    candidates = [Path.cwd(), Path(__file__).resolve().parents[3]]
    for candidate in candidates:
        if (candidate / "alembic.ini").is_file() and (candidate / "migrations").is_dir():
            return candidate
    raise RuntimeError(
        f"could not find alembic.ini and migrations/ in any of: {[str(c) for c in candidates]}"
    )


def _config(database_url: str) -> Config:
    root = migration_root()
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root / "migrations"))
    config.set_main_option("sqlalchemy.url", database_url)
    # The bot has configured logging already; alembic.ini's must not replace
    # it or disable its loggers. See migrations/env.py.
    config.attributes["configure_logger"] = False
    return config


def _upgrade(database_url: str) -> None:
    command.upgrade(_config(database_url), "head")


async def upgrade_to_head(database_url: str) -> None:
    """Bring the schema to head.

    Run in a worker thread: Alembic is synchronous, and this project's env.py
    calls asyncio.run internally, which raises if there is already a loop
    running on the calling thread.
    """
    await asyncio.to_thread(_upgrade, database_url)
    log.info("migrations_applied")
