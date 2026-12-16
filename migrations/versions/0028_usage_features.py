"""What a reply used: web searches, a PDF, a link read

Revision ID: 0028
Revises: 0027
Create Date: 2026-11-30

The owner's weekly summary (Phase 35) could not count searches, PDF turns or
link turns: they were logged, and the log goes with the container on every
deploy. Each reply's usage row now says how many web searches its turn ran,
whether a PDF rode it, and whether Claude read the turn for a link. Existing
rows get null, meaning not recorded, never zero.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0028"
down_revision: str | None = "0027"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("usage") as batch:
        batch.add_column(sa.Column("web_searches", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("pdf", sa.Boolean(), nullable=True))
        batch.add_column(sa.Column("link_read", sa.Boolean(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("usage") as batch:
        batch.drop_column("link_read")
        batch.drop_column("pdf")
        batch.drop_column("web_searches")
