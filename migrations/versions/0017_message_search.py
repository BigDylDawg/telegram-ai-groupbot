"""Message search

Revision ID: 0017
Revises: 0016
Create Date: 2026-09-23

Phase 15: a full-text index over stored conversation, so a turn can recall
what was said before the history window. See PROJECT_PLAN.md 5.7.

Contentless (`content=''`), so the index holds no second copy of anyone's
words, and `contentless_delete=1` so a row can be removed by ID alone.
Triggers keep it in step with `messages`, so /reset, the retention purge and
/retry's rewrite make a message unfindable at once. Unfindable is not gone:
FTS5 keeps a deleted row's words in its segments until they merge, and
`secure-delete`, on here, did not change that when measured. So db/history.py
calls db/recall.py `scrub` after each of those. A user row is indexed without its
attribution prefix or the quote line before it: otherwise a question naming
someone would match every message they ever sent.

The SQL is written out here rather than imported, so this migration keeps
meaning what it meant when it ran. db/recall.py holds the same statements for
`Database.create_all`; test_migrate.py checks the two agree.

A batch migration on `messages` rebuilds the table and SQLite drops its
triggers with it. Any such migration must recreate the three below.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0017"
down_revision: str | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _body(row: str) -> str:
    """What is indexed for a row: a person's own words, or the bot's reply."""
    return f"""CASE
        WHEN {row}.role != 'user' OR {row}.speaker IS NULL THEN {row}.content
        WHEN substr({row}.content, 1, length({row}.speaker) + 2) = {row}.speaker || ': '
            THEN substr({row}.content, length({row}.speaker) + 3)
        WHEN instr({row}.content, char(10) || {row}.speaker || ': ') > 0
            THEN substr(
                {row}.content,
                instr({row}.content, char(10) || {row}.speaker || ': ')
                    + length({row}.speaker) + 3
            )
        ELSE {row}.content
    END"""


def upgrade() -> None:
    op.execute(
        "CREATE VIRTUAL TABLE messages_fts USING fts5("
        "body, content='', contentless_delete=1, "
        "tokenize='porter unicode61 remove_diacritics 2')"
    )
    op.execute("INSERT INTO messages_fts(messages_fts, rank) VALUES ('secure-delete', 1)")
    op.execute(
        "CREATE TRIGGER messages_fts_insert AFTER INSERT ON messages BEGIN "
        f"INSERT INTO messages_fts(rowid, body) VALUES (new.id, {_body('new')}); END"
    )
    op.execute(
        "CREATE TRIGGER messages_fts_delete AFTER DELETE ON messages BEGIN "
        "DELETE FROM messages_fts WHERE rowid = old.id; END"
    )
    op.execute(
        "CREATE TRIGGER messages_fts_update AFTER UPDATE OF content ON messages BEGIN "
        "DELETE FROM messages_fts WHERE rowid = old.id; "
        f"INSERT INTO messages_fts(rowid, body) VALUES (new.id, {_body('new')}); END"
    )
    op.execute(
        f"INSERT INTO messages_fts(rowid, body) SELECT id, {_body('messages')} FROM messages"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS messages_fts_update")
    op.execute("DROP TRIGGER IF EXISTS messages_fts_delete")
    op.execute("DROP TRIGGER IF EXISTS messages_fts_insert")
    op.execute("DROP TABLE IF EXISTS messages_fts")
