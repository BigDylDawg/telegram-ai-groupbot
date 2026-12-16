"""Usage provider and cache writes

Revision ID: 0022
Revises: 0021
Create Date: 2026-11-24

Stores which provider served each completion and how many prompt tokens it
wrote to the cache. Both were logged and kept nowhere, and the container log
resets on each deploy, so whether a chat's replies stayed on the provider
holding its cache could not be checked a week later. Existing rows get null,
meaning not recorded.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0022"
down_revision: str | None = "0021"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("usage") as batch:
        batch.add_column(sa.Column("cache_write_tokens", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("provider", sa.String(length=64), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("usage") as batch:
        batch.drop_column("provider")
        batch.drop_column("cache_write_tokens")
