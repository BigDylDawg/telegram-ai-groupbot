"""Which voice gave each reply

Revision ID: 0037
Revises: 0036
Create Date: 2026-12-18

Phase 54 (PROJECT_PLAN.md 5.42): a reply given in one voice is not shown to the
next as something it said.

What was never recorded is filled in as nearly as it can be. In a chat on a
voice, replies since its row last changed are that voice's and the rest are
"earlier", which no voice is. The row also changes with any other choice, so
some of a voice's own replies can read as another's, and then a turn carries
twenty messages from before them until newer ones have taken their place. In
any other chat every reply is the default's.

Added without a batch, which would rebuild `messages` and drop the recall
triggers with the old table. Going down drops only the column.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0037"
down_revision: str | None = "0036"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("voice", sa.String(length=32), nullable=True))
    op.execute("UPDATE messages SET voice = 'default' WHERE role = 'assistant'")
    connection = op.get_bind()
    chosen = connection.execute(
        sa.text(
            "SELECT chat_id, persona, persona_text, updated_at FROM chat_preferences "
            "WHERE persona IS NOT NULL"
        )
    ).all()
    for chat_id, persona, written, since in chosen:
        voice = persona
        if persona == "custom":
            # As chat/persona.py voice_id names a written voice.
            voice = f"custom:{hashlib.sha256((written or '').encode()).hexdigest()[:8]}"
        connection.execute(
            sa.text(
                "UPDATE messages SET voice = CASE WHEN created_at > :since THEN :voice "
                "ELSE 'earlier' END WHERE chat_id = :chat_id AND role = 'assistant'"
            ),
            {"since": since, "voice": voice, "chat_id": chat_id},
        )


def downgrade() -> None:
    op.drop_column("messages", "voice")
