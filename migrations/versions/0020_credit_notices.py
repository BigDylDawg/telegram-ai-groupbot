"""Credit notices

Revision ID: 0020
Revises: 0019
Create Date: 2026-10-26

Phase 19: a row per heads-up about the Claude credit sent to a chat, so the
job sends each once across deploys. Nothing else reads it, so going down loses
only the record of what was sent: the older code sends no notices at all.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0020"
down_revision: str | None = "0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "credit_notices",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("kind", sa.String(length=8), nullable=False),
        sa.Column("cycle_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_credit_notices_chat", "credit_notices", ["chat_id", "sent_at"])


def downgrade() -> None:
    op.drop_index("ix_credit_notices_chat", table_name="credit_notices")
    op.drop_table("credit_notices")
