"""Chime

Revision ID: 0013
Revises: 0012
Create Date: 2026-09-23

/chime: a switch on chat_preferences for joining a monitored group's
conversation unasked. Off by default everywhere.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Batch mode, as in 0005 and 0012, so every other choice survives.
    with op.batch_alter_table("chat_preferences") as batch:
        batch.add_column(
            sa.Column("chime", sa.Boolean(), nullable=False, server_default=sa.false())
        )


def downgrade() -> None:
    # Chiming in stops everywhere, which the older code cannot do anyway.
    with op.batch_alter_table("chat_preferences") as batch:
        batch.drop_column("chime")
