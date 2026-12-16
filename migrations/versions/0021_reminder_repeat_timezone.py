"""Repeating reminders and a timezone per chat

Revision ID: 0021
Revises: 0020
Create Date: 2026-11-23

A reminder may repeat (every day, weekday, week or month), kept in the zone it
was set in and counted from its first time, and a chat may read clock times
in a zone of its own (/timezone). Every column is nullable and null means what
the older code did: a reminder that goes off once, and UTC.

Going down drops the columns, so a series still waiting becomes a reminder
that goes off once at its next time and is then deleted, and every chat goes
back to UTC. Nothing else is lost.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0021"
down_revision: str | None = "0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("reminders") as batch:
        batch.add_column(sa.Column("repeat", sa.String(length=16), nullable=True))
        batch.add_column(sa.Column("timezone", sa.String(length=64), nullable=True))
        batch.add_column(sa.Column("anchor_at", sa.DateTime(timezone=True), nullable=True))
    with op.batch_alter_table("chat_preferences") as batch:
        batch.add_column(sa.Column("timezone", sa.String(length=64), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("chat_preferences") as batch:
        batch.drop_column("timezone")
    with op.batch_alter_table("reminders") as batch:
        batch.drop_column("anchor_at")
        batch.drop_column("timezone")
        batch.drop_column("repeat")
