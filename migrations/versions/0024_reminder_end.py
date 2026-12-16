"""Reminders on chosen days, every few hours, and until an end

Revision ID: 0024
Revises: 0023
Create Date: 2026-11-25

Phase 24. A series may stop at an end (`ends_at`, UTC, nullable: null runs
until cancelled). The two new repeat forms, "days:03" and "every:120", need no
column: they live in `repeat`, which is already a string.

Going down drops `ends_at`, so a series with an end runs on until cancelled,
and clears `repeat` on rows in a new form, so each goes off once at its next
time and is deleted: what the older code would make of a form it does not
know, said here rather than left to it.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0024"
down_revision: str | None = "0023"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("reminders") as batch:
        batch.add_column(sa.Column("ends_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.execute(
        "UPDATE reminders SET repeat = NULL WHERE repeat LIKE 'days:%' OR repeat LIKE 'every:%'"
    )
    with op.batch_alter_table("reminders") as batch:
        batch.drop_column("ends_at")
