"""Memories

Revision ID: 0010
Revises: 0009
Create Date: 2026-09-22

Facts kept with /remember, per chat, as typed. They ride on every turn in
their chat until the author, the bot's owner or the group's owner deletes them.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "memories",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_memories_chat", "memories", ["chat_id", "user_id"])


def downgrade() -> None:
    # Kept facts are lost: the older code has nowhere to put them.
    op.drop_index("ix_memories_chat", table_name="memories")
    op.drop_table("memories")
