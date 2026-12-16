"""Chat web search toggle

Revision ID: 0005
Revises: 0004
Create Date: 2026-09-15

Whether a chat lets the model search the web, set by /search. Defaults to on
in the database as well as in the model, so every row already here, each one a
chat that pinned a model, keeps searching exactly as it did before the upgrade.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Batch mode, because SQLite cannot add a NOT NULL column in place without
    # a default and cannot drop one at all on older builds. It rebuilds the
    # table and copies the rows, so pins survive in both directions.
    with op.batch_alter_table("chat_preferences") as batch:
        batch.add_column(
            sa.Column("web_search", sa.Boolean(), nullable=False, server_default=sa.true())
        )


def downgrade() -> None:
    # A chat that turned search off gets it back on the older code, which has
    # no way to say otherwise. Its pin is kept.
    with op.batch_alter_table("chat_preferences") as batch:
        batch.drop_column("web_search")
