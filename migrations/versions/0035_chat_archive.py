"""A group's messages kept for good, with their search index

Revision ID: 0035
Revises: 0034
Create Date: 2026-12-17

Phase 51 (PROJECT_PLAN.md 5.39). Empty until ARCHIVE_CHAT_IDS names a chat.
archive_forgotten is written by /forgetme and /optout either way, so that an
export loaded later leaves those people out.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0035"
down_revision: str | None = "0034"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "archive",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("speaker", sa.String(length=255), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("telegram_message_id", sa.BigInteger(), nullable=True),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_archive_message", "archive", ["chat_id", "telegram_message_id"], unique=True
    )
    op.create_index("ix_archive_sent", "archive", ["chat_id", "sent_at"])
    op.create_index("ix_archive_person", "archive", ["chat_id", "user_id", "sent_at"])
    op.create_table(
        "archive_forgotten",
        sa.Column("chat_id", sa.BigInteger(), primary_key=True, autoincrement=False),
        sa.Column("user_id", sa.BigInteger(), primary_key=True, autoincrement=False),
        sa.Column("forgotten_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.execute(
        "CREATE VIRTUAL TABLE archive_fts USING fts5("
        "body, content='', contentless_delete=1, "
        "tokenize='porter unicode61 remove_diacritics 2')"
    )
    op.execute("INSERT INTO archive_fts(archive_fts, rank) VALUES ('secure-delete', 1)")
    op.execute(
        "CREATE TRIGGER archive_fts_insert AFTER INSERT ON archive BEGIN "
        "INSERT INTO archive_fts(rowid, body) VALUES (new.id, new.text); END"
    )
    op.execute(
        "CREATE TRIGGER archive_fts_delete AFTER DELETE ON archive BEGIN "
        "DELETE FROM archive_fts WHERE rowid = old.id; END"
    )
    op.execute(
        "CREATE TRIGGER archive_fts_update AFTER UPDATE OF text ON archive BEGIN "
        "DELETE FROM archive_fts WHERE rowid = old.id; "
        "INSERT INTO archive_fts(rowid, body) VALUES (new.id, new.text); END"
    )


def downgrade() -> None:
    for trigger in ("update", "delete", "insert"):
        op.execute(f"DROP TRIGGER IF EXISTS archive_fts_{trigger}")
    op.execute("DROP TABLE IF EXISTS archive_fts")
    op.drop_table("archive_forgotten")
    op.drop_index("ix_archive_person", table_name="archive")
    op.drop_index("ix_archive_sent", table_name="archive")
    op.drop_index("ix_archive_message", table_name="archive")
    op.drop_table("archive")
