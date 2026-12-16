"""Usage cost

Revision ID: 0004
Revises: 0003
Create Date: 2026-09-02

Phase 8. What each reply actually cost, in USD, from usage.cost on the
response. Nullable because null means "not recorded", which is not the same
as a free model's genuine 0.0: rows written before this column existed have
an unknown cost, and SUM ignoring them is the wanted behaviour.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("usage", sa.Column("cost", sa.Float(), nullable=True))
    # Every reply so far is billed against a month that is already closed or
    # already partly unmeasured, so backfilling a zero would be inventing data.
    op.create_index("ix_usage_cost_recent", "usage", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_usage_cost_recent", table_name="usage")
    op.drop_column("usage", "cost")
