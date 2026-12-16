"""Files in Claude's sandbox a follow-up may change

Revision ID: 0034
Revises: 0033
Create Date: 2026-12-16

Phase 43 (PROJECT_PLAN.md 5.29): where each file made in a sandbox, or sent to
one, is, so a later turn can name that sandbox again.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0034"
down_revision: str | None = "0033"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "workspace_files",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("container_id", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("telegram_message_id", sa.BigInteger(), nullable=True),
        sa.Column("born_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_workspace_files_chat_id"), "workspace_files", ["chat_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_workspace_files_chat_id"), table_name="workspace_files")
    op.drop_table("workspace_files")
