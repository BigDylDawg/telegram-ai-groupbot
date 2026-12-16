"""Learn

Revision ID: 0014
Revises: 0013
Create Date: 2026-09-23

/learn: a switch on chat_preferences, and on memories whether a fact was
inferred from kept messages and when it expires. Every existing fact is one
somebody asked to keep, so none is inferred and none expires.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("chat_preferences") as batch:
        batch.add_column(
            sa.Column("learn", sa.Boolean(), nullable=False, server_default=sa.false())
        )
    with op.batch_alter_table("memories") as batch:
        batch.add_column(
            sa.Column("inferred", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch.add_column(sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    # Guesses the older code cannot tell from facts somebody asked to keep go
    # first, so nothing inferred survives as though it had been asked for.
    op.execute("DELETE FROM memories WHERE inferred")
    with op.batch_alter_table("memories") as batch:
        batch.drop_column("expires_at")
        batch.drop_column("inferred")
    with op.batch_alter_table("chat_preferences") as batch:
        batch.drop_column("learn")
