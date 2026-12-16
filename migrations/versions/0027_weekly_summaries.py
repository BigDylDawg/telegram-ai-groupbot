"""Weekly summaries

Revision ID: 0027
Revises: 0026
Create Date: 2026-11-25

PROJECT_PLAN.md 5.20, Phase 35. A row per week whose usage summary went to
the owner, keyed by that week's Monday in REMINDER_TIMEZONE, so a deploy
never sends a week twice.

Going down drops the record. The older code sends no summary, so nothing
reads it.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0027"
down_revision: str | None = "0026"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "weekly_summaries",
        sa.Column("week_start", sa.Date(), nullable=False),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("week_start"),
    )


def downgrade() -> None:
    op.drop_table("weekly_summaries")
