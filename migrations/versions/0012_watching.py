"""Watching

Revision ID: 0012
Revises: 0011
Create Date: 2026-09-22

/watch: a switch on chat_preferences, the chatter a watching group keeps as
context, and the people who opted out of it. Off by default everywhere.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Batch mode, as in 0005: SQLite rebuilds the table, so pins, search and
    # voices survive in both directions.
    with op.batch_alter_table("chat_preferences") as batch:
        batch.add_column(
            sa.Column("watch", sa.Boolean(), nullable=False, server_default=sa.false())
        )
    op.create_table(
        "chatter",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("speaker", sa.String(length=255), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("telegram_message_id", sa.BigInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_chatter_chat_recent", "chatter", ["chat_id", "id"])
    op.create_index("ix_chatter_message", "chatter", ["chat_id", "telegram_message_id"])
    op.create_index("ix_chatter_created", "chatter", ["created_at"])
    op.create_table(
        "chat_optouts",
        sa.Column("chat_id", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("user_id", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("chat_id", "user_id"),
    )


def downgrade() -> None:
    # Watching stops everywhere and what was kept is deleted, which is what
    # /watch off does anyway. Opt-outs are lost, which is harmless: nothing
    # records without watching.
    op.drop_table("chat_optouts")
    op.drop_index("ix_chatter_created", table_name="chatter")
    op.drop_index("ix_chatter_message", table_name="chatter")
    op.drop_index("ix_chatter_chat_recent", table_name="chatter")
    op.drop_table("chatter")
    with op.batch_alter_table("chat_preferences") as batch:
        batch.drop_column("watch")
