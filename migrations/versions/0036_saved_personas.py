"""Characters saved with /persona

Revision ID: 0036
Revises: 0035
Create Date: 2026-12-17

Phase 52 (PROJECT_PLAN.md 5.40): whole characters a chat saved from a file,
under a name, to switch between.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0036"
down_revision: str | None = "0035"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "saved_personas",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=True),
        sa.Column("name", sa.String(length=64), nullable=False),
        sa.Column("card", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sqlite_autoincrement=True,
    )
    op.create_index(op.f("ix_saved_personas_chat_id"), "saved_personas", ["chat_id"])


def downgrade() -> None:
    # The older code knows no "saved:" key. It would go back to the default on
    # read anyway; cleared here so nothing is left meaning something unknown.
    op.execute("UPDATE chat_preferences SET persona = NULL WHERE persona LIKE 'saved:%'")
    op.drop_index(op.f("ix_saved_personas_chat_id"), table_name="saved_personas")
    op.drop_table("saved_personas")
