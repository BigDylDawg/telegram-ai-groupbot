"""Running the migrations the way the bot does at startup.

A real upgrade against a temporary SQLite file: what is under test is how the
bot hands Alembic its database and its logging, and a stub of Alembic would
test neither.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from gptbot.db.migrate import upgrade_to_head


def url_for(path: Path) -> str:
    return f"sqlite+aiosqlite:///{path}"


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    """Commit or roll back like sqlite3's own `with`, then close.

    sqlite3's `with` ends the transaction and leaves the connection open, which
    Python 3.13 and later report as a ResourceWarning when it is collected.
    """
    db = sqlite3.connect(path)
    try:
        with db:
            yield db
    finally:
        db.close()


def tables_in(path: Path) -> set[str]:
    with connect(path) as db:
        return {row[0] for row in db.execute("select name from sqlite_master where type='table'")}


async def test_it_migrates_the_database_it_is_given_without_database_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settings finds the URL in .env or its own default, and neither is os.environ.

    Until 2026-09-22 env.py read DATABASE_URL alone and raised without it, so
    the bot could not start anywhere the variable came from .env.
    """
    monkeypatch.delenv("DATABASE_URL", raising=False)
    target = tmp_path / "bot.db"

    await upgrade_to_head(url_for(target))

    assert {
        "alembic_version",
        "messages",
        "usage",
        "chat_preferences",
        "memories",
        "chat_traffic",
        "chatter",
        "chat_optouts",
    } <= tables_in(target)


async def test_the_database_given_wins_over_database_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Migrations run against exactly the database the bot is about to open."""
    elsewhere = tmp_path / "elsewhere.db"
    monkeypatch.setenv("DATABASE_URL", url_for(elsewhere))
    target = tmp_path / "bot.db"

    await upgrade_to_head(url_for(target))

    assert "alembic_version" in tables_in(target)
    assert not elsewhere.exists()


async def test_the_bots_logging_survives_a_migration(tmp_path: Path) -> None:
    """alembic.ini's logging config is for the command line, not the running bot.

    Until 2026-09-22 it replaced the root handler and level at startup and
    disabled every logger that already existed, which silenced
    python-telegram-bot's and httpx's warnings for the life of the process.
    """
    telegram = logging.getLogger("telegram.ext.Updater")
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level

    await upgrade_to_head(url_for(tmp_path / "bot.db"))

    assert not telegram.disabled
    assert root.handlers == handlers
    assert root.level == level


def columns_of(path: Path, table: str) -> set[str]:
    with connect(path) as db:
        return {row[1] for row in db.execute(f"pragma table_info({table})")}


def migrate(url: str, revision: str, *, down: bool = False) -> None:
    from alembic import command

    from gptbot.db.migrate import _config

    (command.downgrade if down else command.upgrade)(_config(url), revision)


async def test_usage_forgets_who_asked_and_keeps_what_it_cost(tmp_path: Path) -> None:
    """0015 drops usage.user_id, which nothing read and /forgetme could not reach.

    The spend has to survive it: the monthly budget is summed from these rows.
    """
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0014")
    with connect(target) as db:
        db.execute(
            "insert into usage (chat_id, user_id, model, prompt_tokens, completion_tokens,"
            " cost, kind, streamed, created_at)"
            " values (-100, 42, 'p/primary', 10, 5, 0.25, 'reply', 0, '2026-09-23 00:00:00')"
        )

    await upgrade_to_head(url)

    assert "user_id" not in columns_of(target, "usage")
    with connect(target) as db:
        assert list(db.execute("select chat_id, cost, kind from usage")) == [(-100, 0.25, "reply")]
        indexes = {row[1] for row in db.execute("pragma index_list(usage)")}
    assert {"ix_usage_chat_recent", "ix_usage_cost_recent"} <= indexes

    # Rolling back needs the column the older code writes, empty.
    await asyncio.to_thread(migrate, url, "0014", down=True)
    with connect(target) as db:
        assert list(db.execute("select user_id, cost from usage")) == [(None, 0.25)]


async def test_migrations_zero_what_they_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch migration frees the old table's pages; 0015 dropped user IDs that way."""
    from gptbot.db import session

    pinned: list[object] = []
    original = session.pin_pragmas

    def recording(dbapi_connection: object, connection_record: object) -> None:
        pinned.append(dbapi_connection)
        original(dbapi_connection, connection_record)

    # env.py imports the pin when Alembic runs it, so it picks this one up.
    monkeypatch.setattr(session, "pin_pragmas", recording)

    await upgrade_to_head(url_for(tmp_path / "bot.db"))

    assert pinned


async def test_rows_from_before_cache_reads_were_stored_read_as_unmeasured(
    tmp_path: Path,
) -> None:
    """0016 adds usage.cached_tokens null, never 0: a 0 would read as a cache miss."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0015")
    with connect(target) as db:
        db.execute(
            "insert into usage (chat_id, model, prompt_tokens, completion_tokens,"
            " cost, kind, streamed, created_at)"
            " values (-100, 'p/primary', 10, 5, 0.25, 'reply', 0, '2026-09-23 00:00:00')"
        )

    await upgrade_to_head(url)

    with connect(target) as db:
        assert list(db.execute("select cached_tokens, cost from usage")) == [(None, 0.25)]

    await asyncio.to_thread(migrate, url, "0015", down=True)
    assert "cached_tokens" not in columns_of(target, "usage")


RECALL_OBJECTS = {
    "messages_fts",
    "messages_fts_insert",
    "messages_fts_delete",
    "messages_fts_update",
}


def recall_schema(path: Path) -> dict[str, str]:
    """The recall index's own objects, whitespace normalised, by name."""
    with connect(path) as db:
        rows = list(db.execute("select name, sql from sqlite_master where sql is not null"))
    return {name: " ".join(sql.split()) for name, sql in rows if name in RECALL_OBJECTS}


async def test_existing_conversation_is_searchable_after_0017(tmp_path: Path) -> None:
    """Backfilled, without the attribution prefix, and kept in step from then on."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0016")
    speaker = "Sam (@sam, id 7, lang en, admin)"
    with connect(target) as db:
        db.execute(
            "insert into messages (id, chat_id, role, content, speaker, created_at)"
            " values (1, -100, 'user', ?, ?, '2026-08-25 12:00:00')",
            (f"{speaker}: the kite war", speaker),
        )

    await upgrade_to_head(url)

    with connect(target) as db:

        def hits(word: str) -> list[int]:
            return [r[0] for r in db.execute("select rowid from messages_fts(?)", (word,))]

        assert hits("kites") == [1]
        assert hits("admin") == []
        db.execute("delete from messages where id = 1")
        assert hits("kite") == []


async def test_the_recall_triggers_exist_at_head(tmp_path: Path) -> None:
    """A batch migration on `messages` drops them with the old table; this notices."""
    target = tmp_path / "bot.db"
    await upgrade_to_head(url_for(target))
    assert set(recall_schema(target)) == RECALL_OBJECTS


async def test_create_all_builds_the_index_the_migration_does(tmp_path: Path) -> None:
    """Tests run on create_all, production on migrations: they must not drift."""
    from gptbot.db.session import Database

    migrated, created = tmp_path / "migrated.db", tmp_path / "created.db"
    await upgrade_to_head(url_for(migrated))
    database = Database(url_for(created))
    await database.create_all()
    await database.aclose()

    assert recall_schema(migrated) == recall_schema(created)
    for path in (migrated, created):
        with connect(path) as db:
            assert ("secure-delete", 1) in list(db.execute("select k, v from messages_fts_config"))


async def test_0017_downgrades_cleanly(tmp_path: Path) -> None:
    target = tmp_path / "bot.db"
    url = url_for(target)
    await upgrade_to_head(url)
    await asyncio.to_thread(migrate, url, "0016", down=True)
    assert recall_schema(target) == {}
    assert not any(name.startswith("messages_fts") for name in tables_in(target))


async def test_the_models_and_the_migrations_agree(tmp_path: Path) -> None:
    """What `make revision` would write on a migrated database: nothing.

    Catches a model changed without a migration, and autogenerate offering to
    drop the recall index, which has no model (migrations/env.py include_name).
    """
    from alembic import command

    from gptbot.db.migrate import _config

    url = url_for(tmp_path / "bot.db")
    await upgrade_to_head(url)
    await asyncio.to_thread(command.check, _config(url))


async def test_0018_keeps_a_written_voice_and_downgrades_cleanly(tmp_path: Path) -> None:
    """Down again, a chat on its own voice goes back to the default, not to a key
    the older code does not know."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0018")
    assert "persona_text" in columns_of(target, "chat_preferences")
    with connect(target) as db:
        db.execute(
            "insert into chat_preferences (chat_id, persona, persona_text, web_search, watch,"
            " chime, learn, updated_at) values (7, 'custom', 'a pirate', 1, 0, 0, 0,"
            " '2026-09-23 00:00:00')"
        )

    await asyncio.to_thread(migrate, url, "0017", down=True)

    assert "persona_text" not in columns_of(target, "chat_preferences")
    with connect(target) as db:
        assert list(db.execute("select persona from chat_preferences")) == [(None,)]


async def test_0019_forgets_unkept_guesses_and_keeps_kept_ones(tmp_path: Path) -> None:
    """/learn went on 2026-10-06. A guess somebody kept was made an ordinary fact
    then, so it stays; one nobody kept goes, and so does the switch."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0018")
    with connect(target) as db:
        db.execute(
            "insert into memories (chat_id, user_id, name, text, inferred, expires_at,"
            " created_at) values"
            " (-100, 7, 'Sam', 'kept', 0, null, '2026-09-23 00:00:00'),"
            " (-100, 7, 'Sam', 'a guess', 1, '2026-12-01 00:00:00', '2026-09-23 00:00:00')"
        )
        db.execute(
            "insert into chat_preferences (chat_id, web_search, watch, chime, learn, updated_at)"
            " values (-100, 1, 1, 0, 1, '2026-09-23 00:00:00')"
        )

    await upgrade_to_head(url)

    assert {"inferred", "expires_at"}.isdisjoint(columns_of(target, "memories"))
    assert "learn" not in columns_of(target, "chat_preferences")
    with connect(target) as db:
        assert list(db.execute("select text from memories")) == [("kept",)]
        assert list(db.execute("select chat_id, watch from chat_preferences")) == [(-100, 1)]
        indexes = {row[1] for row in db.execute("pragma index_list(memories)")}
    assert "ix_memories_chat" in indexes

    # Down again, learning is off everywhere and nothing is a guess.
    await asyncio.to_thread(migrate, url, "0018", down=True)
    with connect(target) as db:
        assert list(db.execute("select text, inferred, expires_at from memories")) == [
            ("kept", 0, None)
        ]
        assert list(db.execute("select learn from chat_preferences")) == [(0,)]


async def test_0020_adds_credit_notices_and_downgrades_cleanly(tmp_path: Path) -> None:
    """Down again loses only the record of which heads-ups went out: the older
    code sends none."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await upgrade_to_head(url)
    assert {"chat_id", "kind", "cycle_start", "sent_at"} <= columns_of(target, "credit_notices")

    await asyncio.to_thread(migrate, url, "0019", down=True)
    assert "credit_notices" not in tables_in(target)


async def test_0021_keeps_waiting_reminders_and_downgrades_to_one_offs(tmp_path: Path) -> None:
    """Up, a reminder already waiting goes off once, as before. Down again, a
    series becomes a reminder that goes off once at its next time, and every
    chat goes back to UTC; nothing else is lost."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0020")
    with connect(target) as db:
        db.execute(
            "insert into reminders (chat_id, user_id, name, text, due_at,"
            " telegram_message_id, created_at) values"
            " (7, 7, 'Sam', 'call mum', '2026-12-01 09:00:00', 1, '2026-11-23 00:00:00')"
        )

    await upgrade_to_head(url)

    assert {"repeat", "timezone", "anchor_at"} <= columns_of(target, "reminders")
    assert "timezone" in columns_of(target, "chat_preferences")
    with connect(target) as db:
        assert list(db.execute("select text, repeat, timezone from reminders")) == [
            ("call mum", None, None)
        ]
        db.execute(
            "insert into reminders (chat_id, user_id, name, text, due_at, telegram_message_id,"
            " created_at, repeat, timezone, anchor_at) values (7, 7, 'Sam', 'stretch',"
            " '2026-11-24 15:00:00', 2, '2026-11-23 00:00:00', 'daily', 'America/Chicago',"
            " '2026-11-24 15:00:00')"
        )
        db.execute(
            "insert into chat_preferences (chat_id, web_search, watch, chime, timezone,"
            " updated_at) values (7, 1, 0, 0, 'America/Chicago', '2026-11-23 00:00:00')"
        )

    await asyncio.to_thread(migrate, url, "0020", down=True)

    assert {"repeat", "timezone", "anchor_at"}.isdisjoint(columns_of(target, "reminders"))
    assert "timezone" not in columns_of(target, "chat_preferences")
    with connect(target) as db:
        assert list(db.execute("select text from reminders order by id")) == [
            ("call mum",),
            ("stretch",),
        ]


async def test_0022_keeps_usage_rows_and_downgrades_cleanly(tmp_path: Path) -> None:
    """Up, an existing row reads as provider and cache writes not recorded, never
    as zero. Down again loses only those two figures."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0021")
    with connect(target) as db:
        db.execute(
            "insert into usage (chat_id, model, prompt_tokens, completion_tokens, cost,"
            " cached_tokens, kind, streamed, created_at) values"
            " (7, 'p/primary', 100, 10, 0.01, 0, 'reply', 1, '2026-11-24 00:00:00')"
        )

    await upgrade_to_head(url)
    assert {"provider", "cache_write_tokens"} <= columns_of(target, "usage")
    with connect(target) as db:
        row = db.execute("select provider, cache_write_tokens, cost from usage").fetchone()
    assert row == (None, None, 0.01)

    await asyncio.to_thread(migrate, url, "0021", down=True)
    assert not {"provider", "cache_write_tokens"} & columns_of(target, "usage")
    with connect(target) as db:
        assert db.execute("select count(*) from usage").fetchone() == (1,)


async def test_0023_adds_daily_notes_with_their_index_and_downgrades_cleanly(
    tmp_path: Path,
) -> None:
    target = tmp_path / "bot.db"
    url = url_for(target)
    await upgrade_to_head(url)
    assert {"chat_id", "day", "text", "created_at"} <= columns_of(target, "daily_notes")
    with connect(target) as db:
        db.execute(
            "insert into daily_notes (chat_id, day, text, created_at)"
            " values (7, '2026-11-23', '- the zygomorphic tournament', '2026-11-24')"
        )
        found = db.execute(
            "select rowid from notes_fts where notes_fts match 'zygomorphic'"
        ).fetchall()
    assert len(found) == 1

    await asyncio.to_thread(migrate, url, "0022", down=True)
    assert not {"daily_notes", "notes_fts"} & tables_in(target)


async def test_0024_adds_an_end_and_going_down_makes_new_forms_one_offs(tmp_path: Path) -> None:
    target = tmp_path / "bot.db"
    url = url_for(target)
    await upgrade_to_head(url)
    assert "ends_at" in columns_of(target, "reminders")
    with connect(target) as db:
        for repeat in ("daily", "days:03", "every:120", None):
            db.execute(
                "insert into reminders (chat_id, text, due_at, repeat, ends_at, created_at)"
                " values (7, 'x', '2026-11-26 15:00:00', ?, '2026-12-01 00:00:00',"
                " '2026-11-25 00:00:00')",
                (repeat,),
            )

    await asyncio.to_thread(migrate, url, "0023", down=True)
    assert "ends_at" not in columns_of(target, "reminders")
    with connect(target) as db:
        kept = [row[0] for row in db.execute("select repeat from reminders order by id")]
    assert kept == ["daily", None, None, None]


async def test_0025_adds_the_quote_book_and_downgrades_cleanly(tmp_path: Path) -> None:
    """Up keeps every earlier table's rows; down drops the book and nothing else."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0024")
    with connect(target) as db:
        db.execute(
            "insert into memories (chat_id, user_id, name, text, created_at)"
            " values (7, 9, 'Marlo', 'likes pizza', '2026-11-25 00:00:00')"
        )

    await upgrade_to_head(url)
    assert {
        "chat_id",
        "speaker_id",
        "name",
        "username",
        "text",
        "saved_by",
        "telegram_message_id",
        "said_at",
        "shown_at",
        "created_at",
    } <= columns_of(target, "quotes")
    with connect(target) as db:
        indexes = {row[1] for row in db.execute("pragma index_list(quotes)")}
        db.execute(
            "insert into quotes (chat_id, speaker_id, name, text, said_at, created_at)"
            " values (7, 9, 'Marlo', 'pineapple belongs', '2026-11-24 20:00:00',"
            " '2026-11-25 00:00:00')"
        )
    assert "ix_quotes_chat_speaker" in indexes

    await asyncio.to_thread(migrate, url, "0024", down=True)
    assert "quotes" not in tables_in(target)
    with connect(target) as db:
        assert db.execute("select text from memories").fetchall() == [("likes pizza",)]


async def test_0026_adds_the_record_of_chat_migrations_and_downgrades_cleanly(
    tmp_path: Path,
) -> None:
    """Up keeps every earlier table's rows; down drops the record and nothing else."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0025")
    with connect(target) as db:
        db.execute(
            "insert into memories (chat_id, user_id, name, text, created_at)"
            " values (-200, 9, 'Marlo', 'likes pizza', '2026-11-25 00:00:00')"
        )

    await upgrade_to_head(url)
    assert {"old_chat_id", "new_chat_id", "migrated_at"} == columns_of(target, "chat_migrations")
    with connect(target) as db:
        db.execute(
            "insert into chat_migrations (old_chat_id, new_chat_id, migrated_at)"
            " values (-100, -1009, '2026-11-25 00:00:00')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "insert into chat_migrations (old_chat_id, new_chat_id, migrated_at)"
                " values (-100, -1008, '2026-11-25 00:00:00')"
            )

    await asyncio.to_thread(migrate, url, "0025", down=True)
    assert "chat_migrations" not in tables_in(target)
    with connect(target) as db:
        assert db.execute("select text from memories").fetchall() == [("likes pizza",)]


async def test_0027_adds_the_record_of_weekly_summaries_and_downgrades_cleanly(
    tmp_path: Path,
) -> None:
    """Up keeps every earlier table's rows; a week is sent once; down drops the record only."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0026")
    with connect(target) as db:
        db.execute(
            "insert into chat_migrations (old_chat_id, new_chat_id, migrated_at)"
            " values (-100, -1009, '2026-11-25 00:00:00')"
        )

    await upgrade_to_head(url)
    assert {"week_start", "sent_at"} == columns_of(target, "weekly_summaries")
    with connect(target) as db:
        db.execute(
            "insert into weekly_summaries (week_start, sent_at)"
            " values ('2026-11-23', '2026-11-23 09:00:00')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "insert into weekly_summaries (week_start, sent_at)"
                " values ('2026-11-23', '2026-11-23 10:00:00')"
            )

    await asyncio.to_thread(migrate, url, "0026", down=True)
    assert "weekly_summaries" not in tables_in(target)
    with connect(target) as db:
        assert db.execute("select new_chat_id from chat_migrations").fetchall() == [(-1009,)]


async def test_0028_records_what_a_reply_used_and_downgrades_cleanly(tmp_path: Path) -> None:
    """Up, an existing row reads as not recorded, never as zero. Down loses only those."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    added = {"web_searches", "pdf", "link_read"}
    await asyncio.to_thread(migrate, url, "0027")
    with connect(target) as db:
        db.execute(
            "insert into usage (chat_id, model, prompt_tokens, completion_tokens, cost,"
            " cached_tokens, kind, streamed, created_at) values"
            " (7, 'p/primary', 100, 10, 0.01, 0, 'reply', 1, '2026-11-30 00:00:00')"
        )

    await upgrade_to_head(url)
    assert added <= columns_of(target, "usage")
    with connect(target) as db:
        row = db.execute("select web_searches, pdf, link_read, cost from usage").fetchone()
    assert row == (None, None, None, 0.01)

    await asyncio.to_thread(migrate, url, "0027", down=True)
    assert not added & columns_of(target, "usage")
    with connect(target) as db:
        assert db.execute("select count(*) from usage").fetchone() == (1,)


async def test_0029_adds_rsvps_and_their_answers_and_downgrades_cleanly(tmp_path: Path) -> None:
    """Up keeps earlier rows; an answer is one per person per RSVP; down drops only these."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0028")
    with connect(target) as db:
        db.execute(
            "insert into usage (chat_id, model, prompt_tokens, completion_tokens, kind,"
            " streamed, created_at) values (7, 'm', 1, 1, 'reply', 0, '2026-11-30 00:00:00')"
        )

    await upgrade_to_head(url)
    assert {"rsvps", "rsvp_answers"} <= tables_in(target)
    with connect(target) as db:
        db.execute(
            "insert into rsvps (chat_id, title, created_at) values (-1, 'Dinner',"
            " '2026-11-30 00:00:00')"
        )
        db.execute(
            "insert into rsvp_answers (rsvp_id, user_id, chat_id, name, choice, answered_at)"
            " values (1, 7, -1, 'Sam', 'in', '2026-11-30 00:00:00')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "insert into rsvp_answers (rsvp_id, user_id, chat_id, name, choice, answered_at)"
                " values (1, 7, -1, 'Sam', 'out', '2026-11-30 00:00:00')"
            )

    await asyncio.to_thread(migrate, url, "0028", down=True)
    assert not {"rsvps", "rsvp_answers"} & tables_in(target)
    with connect(target) as db:
        assert db.execute("select count(*) from usage").fetchone() == (1,)


async def test_0030_adds_birthdays_and_downgrades_cleanly(tmp_path: Path) -> None:
    """One birthday per person per chat; down drops only the table."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0029")
    with connect(target) as db:
        db.execute(
            "insert into rsvps (chat_id, title, created_at) values (-1, 'Dinner',"
            " '2026-11-30 00:00:00')"
        )

    await upgrade_to_head(url)
    assert "birthdays" in tables_in(target)
    with connect(target) as db:
        row = "insert into birthdays (chat_id, user_id, name, month, day, created_at) values"
        db.execute(row + " (-1, 7, 'Sam', 3, 14, '2026-11-30 00:00:00')")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(row + " (-1, 7, 'Sam', 4, 1, '2026-11-30 00:00:00')")

    await asyncio.to_thread(migrate, url, "0029", down=True)
    assert "birthdays" not in tables_in(target)
    with connect(target) as db:
        assert db.execute("select count(*) from rsvps").fetchone() == (1,)


async def test_0033_adds_an_effort_and_downgrades_cleanly(tmp_path: Path) -> None:
    """A chat that chose before it keeps its choices both ways; only the effort goes."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0032")
    with connect(target) as db:
        db.execute(
            "insert into chat_preferences (chat_id, model, web_search, watch, chime, updated_at)"
            " values (7, 'a/b', 1, 0, 0, '2026-12-15 00:00:00')"
        )

    await upgrade_to_head(url)
    with connect(target) as db:
        read = "select model, claude_effort from chat_preferences"
        assert db.execute(read).fetchall() == [("a/b", None)]
        db.execute("update chat_preferences set claude_effort = 'low'")

    await asyncio.to_thread(migrate, url, "0032", down=True)
    assert "claude_effort" not in columns_of(target, "chat_preferences")
    with connect(target) as db:
        assert db.execute("select model from chat_preferences").fetchall() == [("a/b",)]


async def test_0031_adds_announcements_and_downgrades_cleanly(tmp_path: Path) -> None:
    """One row per group per version; down drops only the table."""
    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0030")

    await upgrade_to_head(url)
    assert {"chat_id", "version", "sent_at"} == columns_of(target, "announcements")
    with connect(target) as db:
        row = "insert into announcements (chat_id, version, sent_at) values"
        db.execute(row + " (-1, '2026.12.1', '2026-11-30 00:00:00')")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(row + " (-1, '2026.12.1', '2026-11-30 01:00:00')")

    await asyncio.to_thread(migrate, url, "0030", down=True)
    assert "announcements" not in tables_in(target)


ARCHIVE_OBJECTS = {
    "archive_fts",
    "archive_fts_insert",
    "archive_fts_delete",
    "archive_fts_update",
}


async def test_0035_builds_the_archive_the_models_do_and_downgrades(tmp_path: Path) -> None:
    from gptbot.db.session import Database

    def schema(path: Path) -> dict[str, str]:
        with connect(path) as db:
            rows = list(db.execute("select name, sql from sqlite_master where sql is not null"))
        return {n: " ".join(sql.split()) for n, sql in rows if n in ARCHIVE_OBJECTS}

    migrated, created = tmp_path / "migrated.db", tmp_path / "created.db"
    await upgrade_to_head(url_for(migrated))
    database = Database(url_for(created))
    await database.create_all()
    await database.aclose()
    assert set(schema(migrated)) == ARCHIVE_OBJECTS
    assert schema(migrated) == schema(created)

    await asyncio.to_thread(migrate, url_for(migrated), "0034", down=True)
    assert not any(name.startswith("archive") for name in tables_in(migrated))


async def test_0036_builds_the_table_the_models_do_and_downgrades(tmp_path: Path) -> None:
    from gptbot.db.session import Database

    def schema(path: Path) -> dict[str, str]:
        with connect(path) as db:
            rows = list(db.execute("select name, sql from sqlite_master where sql is not null"))
        return {n: " ".join(sql.split()) for n, sql in rows if "saved_personas" in n}

    migrated, created = tmp_path / "migrated.db", tmp_path / "created.db"
    await upgrade_to_head(url_for(migrated))
    database = Database(url_for(created))
    await database.create_all()
    await database.aclose()
    assert set(schema(migrated)) == {"saved_personas", "ix_saved_personas_chat_id"}
    for path in (migrated, created):
        # An ID is never given out twice: an old button names one.
        assert "AUTOINCREMENT" in schema(path)["saved_personas"]

    # The older code knows no saved character, and keeps everything else chosen.
    with connect(migrated) as db:
        db.execute(
            "insert into chat_preferences (chat_id, persona, web_search, watch, chime, updated_at)"
            " values (1, 'saved:3', 1, 0, 0, '2026-12-17'), (2, 'roast', 1, 0, 0, '2026-12-17')"
        )
        db.commit()
    await asyncio.to_thread(migrate, url_for(migrated), "0035", down=True)
    assert "saved_personas" not in tables_in(migrated)
    with connect(migrated) as db:
        kept = list(db.execute("select chat_id, persona from chat_preferences order by chat_id"))
    assert kept == [(1, None), (2, "roast")]


async def test_0037_says_which_voice_gave_each_reply(tmp_path: Path) -> None:
    from gptbot.chat.persona import Custom, voice_id

    target = tmp_path / "bot.db"
    url = url_for(target)
    await asyncio.to_thread(migrate, url, "0036")
    with connect(target) as db:
        db.execute(
            "insert into chat_preferences"
            " (chat_id, persona, persona_text, web_search, watch, chime, updated_at)"
            " values (1, 'roast', null, 1, 0, 0, '2026-12-10 12:00:00.000000'),"
            " (2, null, null, 0, 0, 0, '2026-12-10 12:00:00.000000'),"
            " (3, 'custom', 'a pirate', 1, 0, 0, '2026-12-10 12:00:00.000000')"
        )
        for chat in (1, 2, 3, 4):
            db.execute(
                "insert into messages (chat_id, role, content, created_at) values"
                " (?, 'assistant', 'old kite', '2026-12-10 11:00:00.000000'),"
                " (?, 'user', 'hi', '2026-12-10 12:30:00.000000'),"
                " (?, 'assistant', 'new kite', '2026-12-10 12:30:05.000000')",
                (chat, chat, chat),
            )
        db.commit()

    await upgrade_to_head(url)
    pirate = voice_id(Custom("a pirate"))
    with connect(target) as db:
        rows = db.execute("select chat_id, voice from messages order by id")
        voices: dict[int, list[str | None]] = {}
        for chat, voice in rows:
            voices.setdefault(chat, []).append(voice)
    assert voices == {
        1: ["earlier", None, "roast"],
        2: ["default", None, "default"],
        3: ["earlier", None, pirate],
        4: ["default", None, "default"],
    }
    # Added without rebuilding the table, which would drop its triggers.
    assert set(recall_schema(target)) == RECALL_OBJECTS

    await asyncio.to_thread(migrate, url, "0036", down=True)
    assert "voice" not in columns_of(target, "messages")
    assert set(recall_schema(target)) == RECALL_OBJECTS
    with connect(target) as db:
        assert list(db.execute("select count(*) from messages")) == [(12,)]
