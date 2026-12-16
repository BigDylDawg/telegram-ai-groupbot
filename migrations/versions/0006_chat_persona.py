"""Chat persona

Revision ID: 0006
Revises: 0005
Create Date: 2026-09-15

The /persona voice each chat talks in, by key. Nullable, and null is the
default voice, so every existing row keeps talking the way it did.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Batch mode for symmetry with the downgrade, which SQLite needs it for.
    with op.batch_alter_table("chat_preferences") as batch:
        batch.add_column(sa.Column("persona", sa.String(length=32), nullable=True))


def downgrade() -> None:
    # Chats on a preset go back to the default voice; pins and search survive.
    with op.batch_alter_table("chat_preferences") as batch:
        batch.drop_column("persona")
