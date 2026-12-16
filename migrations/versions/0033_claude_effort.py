"""A Claude effort per chat

Revision ID: 0033
Revises: 0032
Create Date: 2026-12-15

How hard Claude thinks before it answers in a chat (/effort), or null for the
deployment's own setting, which is what every chat had before.

Going down drops the column, so every chat goes back to that setting. A chat
that had chosen nothing else keeps an empty row, which reads as no choice.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0033"
down_revision: str | None = "0032"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("chat_preferences") as batch:
        batch.add_column(sa.Column("claude_effort", sa.String(length=16), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("chat_preferences") as batch:
        batch.drop_column("claude_effort")
