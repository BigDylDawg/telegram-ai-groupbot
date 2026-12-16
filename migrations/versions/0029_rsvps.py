"""RSVPs and their answers

Revision ID: 0029
Revises: 0028
Create Date: 2026-11-30

Phase 37 (PROJECT_PLAN.md 5.22): /rsvp posts a question with In, Maybe and
Out buttons, shows who answered what, and with a deadline closes and posts
the final count. Deleted by the hourly purge HISTORY_KEEP_DAYS after it was
made, answers with it.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0029"
down_revision: str | None = "0028"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "rsvps",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("created_by", sa.BigInteger(), nullable=True),
        sa.Column("telegram_message_id", sa.BigInteger(), nullable=True),
        sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rsvps_deadline", "rsvps", ["closed_at", "deadline_at"])
    op.create_table(
        "rsvp_answers",
        sa.Column("rsvp_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("user_id", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("choice", sa.String(length=8), nullable=False),
        sa.Column("answered_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("rsvp_id", "user_id"),
    )
    op.create_index("ix_rsvp_answers_chat_user", "rsvp_answers", ["chat_id", "user_id"])


def downgrade() -> None:
    op.drop_index("ix_rsvp_answers_chat_user", table_name="rsvp_answers")
    op.drop_table("rsvp_answers")
    op.drop_index("ix_rsvps_deadline", table_name="rsvps")
    op.drop_table("rsvps")
