"""Announcements

Revision ID: 0031
Revises: 0030
Create Date: 2026-11-30

Phase 41 (PROJECT_PLAN.md 5.26): which changelog release /announce posted to
which group, so a version is never posted to a group twice.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0031"
down_revision: str | None = "0030"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "announcements",
        sa.Column("chat_id", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("chat_id", "version"),
    )


def downgrade() -> None:
    op.drop_table("announcements")
