"""Custom persona

Revision ID: 0018
Revises: 0017
Create Date: 2026-09-23

A voice written by someone in the chat, `/persona custom <text>`, stored beside
the preset key. Kept when the chat switches to a preset, so the Custom button
can switch back without anyone retyping it.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0018"
down_revision: str | None = "0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("chat_preferences") as batch:
        batch.add_column(sa.Column("persona_text", sa.Text(), nullable=True))


def downgrade() -> None:
    # The older code knows no "custom" key. It would degrade one to the default
    # on read anyway; cleared here so nothing is left meaning something unknown.
    op.execute("UPDATE chat_preferences SET persona = NULL WHERE persona = 'custom'")
    with op.batch_alter_table("chat_preferences") as batch:
        batch.drop_column("persona_text")
