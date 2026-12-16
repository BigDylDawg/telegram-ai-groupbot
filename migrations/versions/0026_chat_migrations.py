"""Chat migrations

Revision ID: 0026
Revises: 0025
Create Date: 2026-11-25

PROJECT_PLAN.md 5.19. A group upgraded to a supergroup gets a new chat ID.
Each move is recorded here, old ID to new, so the new ID stays allowed while
ALLOWED_CHAT_IDS still names the old one. The rows themselves are moved by
the bot when the migration update arrives, not by this migration.

Going down drops the record. The moved rows stay under the new ID, and the
older code then answers there only if the new ID is on ALLOWED_CHAT_IDS.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0026"
down_revision: str | None = "0025"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "chat_migrations",
        sa.Column("old_chat_id", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("new_chat_id", sa.BigInteger(), nullable=False),
        sa.Column("migrated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("old_chat_id"),
    )


def downgrade() -> None:
    op.drop_table("chat_migrations")
