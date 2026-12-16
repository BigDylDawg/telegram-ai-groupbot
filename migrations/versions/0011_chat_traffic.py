"""Chat traffic

Revision ID: 0011
Revises: 0010
Create Date: 2026-09-22

Per chat, per UTC day, how many messages the bot saw and was not addressed in,
with their characters and lulls. Counts only: no text and no user ID.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "chat_traffic",
        sa.Column("chat_id", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("messages", sa.Integer(), nullable=False),
        sa.Column("characters", sa.Integer(), nullable=False),
        sa.Column("lulls", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("chat_id", "day"),
    )


def downgrade() -> None:
    # The counts are lost. Nothing else reads them.
    op.drop_table("chat_traffic")
