"""Usage kind

Revision ID: 0009
Revises: 0008
Create Date: 2026-09-15

What each usage row was: a reply, or the completion that read a /remind
request. The budget counts both because both were billed; /stats and "last
reply came from" count replies only.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The default backfills rather than guesses: every row written before this
    # was a reply, because the only other kind is a reminder being read and no
    # reminder had been set when this shipped.
    op.add_column(
        "usage", sa.Column("kind", sa.String(length=16), nullable=False, server_default="reply")
    )


def downgrade() -> None:
    # Batch mode, because dropping a column rebuilds the table on SQLite. The
    # older code counts every row as a reply again, which is what it did
    # before, so a reminder read shows up in /stats as a reply.
    with op.batch_alter_table("usage") as batch:
        batch.drop_column("kind")
