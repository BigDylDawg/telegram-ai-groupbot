"""Daily notes

Revision ID: 0023
Revises: 0022
Create Date: 2026-11-24

Phase 23: a few lines a day on what each chat discussed, searched by recall.
See PROJECT_PLAN.md 5.14. A table, and a contentless FTS5 index over it with
two triggers, as 0017 built for messages. The SQL is written out here rather
than imported, so this migration keeps meaning what it meant when it ran;
db/notes.py holds the same statements for Database.create_all, and
test_migrate.py checks the two agree.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0023"
down_revision: str | None = "0022"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "daily_notes",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_daily_notes_chat_day", "daily_notes", ["chat_id", "day"], unique=True)
    op.execute(
        "CREATE VIRTUAL TABLE notes_fts USING fts5("
        "body, content='', contentless_delete=1, "
        "tokenize='porter unicode61 remove_diacritics 2')"
    )
    op.execute("INSERT INTO notes_fts(notes_fts, rank) VALUES ('secure-delete', 1)")
    op.execute(
        "CREATE TRIGGER notes_fts_insert AFTER INSERT ON daily_notes BEGIN "
        "INSERT INTO notes_fts(rowid, body) VALUES (new.id, new.text); END"
    )
    op.execute(
        "CREATE TRIGGER notes_fts_delete AFTER DELETE ON daily_notes BEGIN "
        "DELETE FROM notes_fts WHERE rowid = old.id; END"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS notes_fts_delete")
    op.execute("DROP TRIGGER IF EXISTS notes_fts_insert")
    op.execute("DROP TABLE IF EXISTS notes_fts")
    op.drop_index("ix_daily_notes_chat_day", table_name="daily_notes")
    op.drop_table("daily_notes")
