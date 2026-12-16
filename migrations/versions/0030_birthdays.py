"""Birthdays

Revision ID: 0030
Revises: 0029
Create Date: 2026-11-30

Phase 38 (PROJECT_PLAN.md 5.23): a member's birthday per chat, day and month
only, kept until deleted, and the year last greeted so a deploy never greets
twice.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0030"
down_revision: str | None = "0029"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "birthdays",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("month", sa.Integer(), nullable=False),
        sa.Column("day", sa.Integer(), nullable=False),
        sa.Column("set_by", sa.BigInteger(), nullable=True),
        sa.Column("greeted_year", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_birthdays_chat_user", "birthdays", ["chat_id", "user_id"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_birthdays_chat_user", table_name="birthdays")
    op.drop_table("birthdays")
