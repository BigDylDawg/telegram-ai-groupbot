"""Message model

Revision ID: 0007
Revises: 0006
Create Date: 2026-09-15

Which model wrote each bot reply, so /retry can ask a different one. Nullable:
a person's message has no model, and neither does any reply stored before now.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # A plain ADD COLUMN. Nullable with no default, which SQLite does in place,
    # so the conversation table is not rebuilt on the way up.
    op.add_column("messages", sa.Column("model", sa.String(length=128), nullable=True))


def downgrade() -> None:
    # Batch mode, because dropping a column rebuilds the table on SQLite. The
    # rows and the history index are carried across.
    with op.batch_alter_table("messages") as batch:
        batch.drop_column("model")
