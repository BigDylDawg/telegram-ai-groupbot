"""Model prices

Revision ID: 0032
Revises: 0031
Create Date: 2026-12-02

The price watch's baseline: what the OpenRouter listing last said about each
model the bot can reach, and its latest change, so a reprice or a model
leaving the listing is noticed across deploys and shown in the owner's
weekly summary. No chat ID, so a supergroup move leaves it alone.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0032"
down_revision: str | None = "0031"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "model_prices",
        sa.Column("model", sa.String(length=200), nullable=False),
        sa.Column("prompt", sa.String(length=32), nullable=True),
        sa.Column("completion", sa.String(length=32), nullable=True),
        sa.Column("listed", sa.Boolean(), nullable=False),
        sa.Column("missed", sa.Integer(), nullable=False),
        sa.Column("checked_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("change", sa.String(length=16), nullable=True),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("was_prompt", sa.String(length=32), nullable=True),
        sa.Column("was_completion", sa.String(length=32), nullable=True),
        sa.PrimaryKeyConstraint("model"),
    )


def downgrade() -> None:
    op.drop_table("model_prices")
