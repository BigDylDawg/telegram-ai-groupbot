"""Usage without a user

Revision ID: 0015
Revises: 0014
Create Date: 2026-09-23

Drops usage.user_id. Nothing ever read it, and the table deliberately
outlives /reset and /forgetme, so the column was a permanent record of who
talked to the bot and when, kept for no purpose. Spend is counted per chat.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015"
down_revision: str | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("usage") as batch:
        batch.drop_column("user_id")


def downgrade() -> None:
    # The IDs are gone for good: the column comes back empty, which the older
    # code accepts because it was always nullable.
    with op.batch_alter_table("usage") as batch:
        batch.add_column(sa.Column("user_id", sa.BigInteger(), nullable=True))
