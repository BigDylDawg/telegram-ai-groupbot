"""Quote book

Revision ID: 0025
Revises: 0024
Create Date: 2026-11-25

Phase 30. Lines saved with /quote, per chat, kept until someone deletes them:
outside HISTORY_KEEP_DAYS by the owner's choice, so the hourly purge and
/reset leave the table alone. /forgetme and /optout delete a speaker's.

Going down drops the table and every quote in it: the older code has nowhere
to put them.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0025"
down_revision: str | None = "0024"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "quotes",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("speaker_id", sa.BigInteger(), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=True),
        sa.Column("username", sa.String(length=64), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("saved_by", sa.BigInteger(), nullable=True),
        sa.Column("telegram_message_id", sa.BigInteger(), nullable=True),
        sa.Column("said_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("shown_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_quotes_chat_speaker", "quotes", ["chat_id", "speaker_id"])


def downgrade() -> None:
    op.drop_index("ix_quotes_chat_speaker", table_name="quotes")
    op.drop_table("quotes")
