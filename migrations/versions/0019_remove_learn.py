"""Remove learn

Revision ID: 0019
Revises: 0018
Create Date: 2026-10-06

/learn is gone, and with it every guess nobody kept. A guess somebody kept was
made an ordinary fact when they kept it, so it is no longer inferred and stays.
The reverse of 0014, which is also what this downgrades to.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Deleted before the column that marks them goes, so no guess survives as
    # though somebody had asked for it.
    op.execute("DELETE FROM memories WHERE inferred")
    with op.batch_alter_table("memories") as batch:
        batch.drop_column("expires_at")
        batch.drop_column("inferred")
    with op.batch_alter_table("chat_preferences") as batch:
        batch.drop_column("learn")


def downgrade() -> None:
    # Learning comes back off everywhere and with no guesses: they were deleted.
    with op.batch_alter_table("chat_preferences") as batch:
        batch.add_column(
            sa.Column("learn", sa.Boolean(), nullable=False, server_default=sa.false())
        )
    with op.batch_alter_table("memories") as batch:
        batch.add_column(
            sa.Column("inferred", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch.add_column(sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))
