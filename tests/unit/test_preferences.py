"""The per-chat model pin and search setting. A real in-memory SQLite database, not a mock."""

from __future__ import annotations

from sqlalchemy import select

from gptbot.db import preferences
from gptbot.db.models import ChatPreference
from gptbot.db.session import Database


async def test_no_pin_means_auto(database: Database) -> None:
    async with database.session() as db:
        assert await preferences.get_pinned_model(db, 1) is None


async def test_a_pin_survives_the_session_that_set_it(database: Database) -> None:
    """The point of the table: a pin outlives the process that wrote it."""
    async with database.session() as db:
        await preferences.pin_model(db, 1, "f/two")

    async with database.session() as db:
        assert await preferences.get_pinned_model(db, 1) == "f/two"


async def test_repinning_replaces_rather_than_duplicates(database: Database) -> None:
    async with database.session() as db:
        await preferences.pin_model(db, 1, "f/two")
    async with database.session() as db:
        await preferences.pin_model(db, 1, "f/three")

    async with database.session() as db:
        assert await preferences.get_pinned_model(db, 1) == "f/three"


async def test_clearing_returns_to_auto(database: Database) -> None:
    async with database.session() as db:
        await preferences.pin_model(db, 1, "f/two")
    async with database.session() as db:
        assert await preferences.clear_pin(db, 1) is True

    async with database.session() as db:
        assert await preferences.get_pinned_model(db, 1) is None


async def test_clearing_nothing_says_so(database: Database) -> None:
    """The caller tells the user "already on auto" rather than "cleared"."""
    async with database.session() as db:
        assert await preferences.clear_pin(db, 1) is False


async def test_pins_are_per_chat(database: Database) -> None:
    """A group and a direct chat pin independently, like history and /stats."""
    async with database.session() as db:
        await preferences.pin_model(db, 1, "f/two")
        await preferences.pin_model(db, -100200300, "f/three")

    async with database.session() as db:
        assert await preferences.get_pinned_model(db, 1) == "f/two"
        assert await preferences.get_pinned_model(db, -100200300) == "f/three"
        assert await preferences.get_pinned_model(db, 999) is None


async def test_clearing_one_chat_leaves_the_others_pinned(database: Database) -> None:
    async with database.session() as db:
        await preferences.pin_model(db, 1, "f/two")
        await preferences.pin_model(db, 2, "f/three")
    async with database.session() as db:
        await preferences.clear_pin(db, 1)

    async with database.session() as db:
        assert await preferences.get_pinned_model(db, 1) is None
        assert await preferences.get_pinned_model(db, 2) == "f/three"


async def test_a_negative_group_id_round_trips(database: Database) -> None:
    """Group IDs are negative and 64-bit, which is why the column is BigInteger."""
    chat_id = -1002233445566
    async with database.session() as db:
        await preferences.pin_model(db, chat_id, "f/two")

    async with database.session() as db:
        assert await preferences.get_pinned_model(db, chat_id) == "f/two"


async def test_the_pin_is_stored_verbatim(database: Database) -> None:
    """Model IDs carry / . - and :, and none of them may be mangled."""
    async with database.session() as db:
        await preferences.pin_model(db, 1, "google/gemma-4-31b-it:free")

    async with database.session() as db:
        assert await preferences.get_pinned_model(db, 1) == "google/gemma-4-31b-it:free"


async def rows(database: Database) -> int:
    async with database.session() as db:
        return len((await db.execute(select(ChatPreference))).scalars().all())


class TestSearchSetting:
    async def test_a_chat_that_never_chose_searches(self, database: Database) -> None:
        async with database.session() as db:
            assert await preferences.search_enabled(db, 1) is True

    async def test_turning_it_off_survives_the_session(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_search(db, 1, False)

        async with database.session() as db:
            assert await preferences.search_enabled(db, 1) is False

    async def test_turning_it_off_does_not_pin_anything(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_search(db, 1, False)

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 1) is None

    async def test_turning_it_back_on_leaves_no_row(self, database: Database) -> None:
        """Back at the defaults is indistinguishable from never having chosen."""
        async with database.session() as db:
            await preferences.set_search(db, 1, False)
        async with database.session() as db:
            await preferences.set_search(db, 1, True)

        async with database.session() as db:
            assert await preferences.search_enabled(db, 1) is True
        assert await rows(database) == 0

    async def test_turning_on_what_is_already_on_writes_nothing(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_search(db, 1, True)
        assert await rows(database) == 0

    async def test_it_is_per_chat(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_search(db, -100200300, False)

        async with database.session() as db:
            assert await preferences.search_enabled(db, -100200300) is False
            assert await preferences.search_enabled(db, 1) is True


class TestPersona:
    async def test_a_chat_that_never_chose_has_the_default(self, database: Database) -> None:
        async with database.session() as db:
            assert await preferences.get_persona(db, 1) is None

    async def test_a_choice_survives_the_session(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_persona(db, 1, "roast")

        async with database.session() as db:
            assert await preferences.get_persona(db, 1) == "roast"

    async def test_back_to_default_leaves_no_row(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_persona(db, 1, "roast")
        async with database.session() as db:
            await preferences.set_persona(db, 1, None)

        assert await rows(database) == 0

    async def test_a_stale_key_degrades_on_read_and_is_cleared(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_persona(db, 1, "retired")

        async with database.session() as db:
            assert await preferences.effective_persona(db, 1, {"roast"}) is None
        async with database.session() as db:
            assert await preferences.get_persona(db, 1) is None

    async def test_clearing_a_stale_key_keeps_search_off(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_persona(db, 1, "retired")
            await preferences.set_search(db, 1, False)

        async with database.session() as db:
            await preferences.effective_persona(db, 1, {"roast"})

        async with database.session() as db:
            assert await preferences.search_enabled(db, 1) is False

    async def test_a_known_key_is_kept(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_persona(db, 1, "roast")

        async with database.session() as db:
            assert await preferences.effective_persona(db, 1, {"roast"}) == "roast"


class TestPinAndSearchShareARow:
    """One row carries both, so neither choice may erase the other.

    clear_pin used to delete the row outright, which was correct while the pin
    was all it held. With search on the same row, that would switch search back
    on whenever someone picked Auto, or whenever a pinned model left .env.
    """

    async def test_clearing_a_pin_keeps_search_off(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_search(db, 1, False)
            await preferences.pin_model(db, 1, "f/two")
        async with database.session() as db:
            assert await preferences.clear_pin(db, 1) is True

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 1) is None
            assert await preferences.search_enabled(db, 1) is False

    async def test_a_stale_pin_cleared_on_read_keeps_search_off(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 1, "withdrawn/model")
            await preferences.set_search(db, 1, False)

        async with database.session() as db:
            assert await preferences.effective_pin(db, 1, ["f/two"]) is None

        async with database.session() as db:
            assert await preferences.search_enabled(db, 1) is False

    async def test_pinning_keeps_search_off(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_search(db, 1, False)
        async with database.session() as db:
            await preferences.pin_model(db, 1, "f/two")

        async with database.session() as db:
            assert await preferences.search_enabled(db, 1) is False
            assert await preferences.get_pinned_model(db, 1) == "f/two"

    async def test_turning_search_on_keeps_the_pin(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 1, "f/two")
            await preferences.set_search(db, 1, False)
        async with database.session() as db:
            await preferences.set_search(db, 1, True)

        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 1) == "f/two"
        assert await rows(database) == 1

    async def test_clearing_a_pin_with_search_on_still_removes_the_row(
        self, database: Database
    ) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 1, "f/two")
        async with database.session() as db:
            await preferences.clear_pin(db, 1)
        assert await rows(database) == 0

    async def test_clearing_in_the_session_that_pinned_removes_the_row(
        self, database: Database
    ) -> None:
        """The unflushed row still holds None for its default, which means on."""
        async with database.session() as db:
            await preferences.pin_model(db, 1, "f/two")
            assert await preferences.clear_pin(db, 1) is True
        assert await rows(database) == 0

    async def test_clearing_a_pin_keeps_the_persona(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 1, "f/two")
            await preferences.set_persona(db, 1, "roast")
        async with database.session() as db:
            await preferences.clear_pin(db, 1)

        async with database.session() as db:
            assert await preferences.get_persona(db, 1) == "roast"

    async def test_turning_search_on_keeps_the_persona(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_persona(db, 1, "hype")
            await preferences.set_search(db, 1, False)
        async with database.session() as db:
            await preferences.set_search(db, 1, True)

        async with database.session() as db:
            assert await preferences.get_persona(db, 1) == "hype"
        assert await rows(database) == 1

    async def test_a_row_holding_only_search_off_has_no_pin_to_clear(
        self, database: Database
    ) -> None:
        """/model reports "already on auto" from this, so it must not claim a pin."""
        async with database.session() as db:
            await preferences.set_search(db, 1, False)
        async with database.session() as db:
            assert await preferences.clear_pin(db, 1) is False
        async with database.session() as db:
            assert await preferences.search_enabled(db, 1) is False


class TestWatchSharesTheRow:
    """Watching lives on the same row as the pin, search and the voice.

    Clearing any of them must not switch watching off, and turning watching off
    must not clear any of them: each would be a silent side effect of an
    unrelated choice, and one of them is a privacy switch.
    """

    async def test_a_chat_that_never_chose_is_not_watching(self, database: Database) -> None:
        async with database.session() as db:
            assert await preferences.watching(db, 7) is False

    async def test_turning_it_on_survives_the_session(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_watch(db, 7, True)
        async with database.session() as db:
            assert await preferences.watching(db, 7) is True

    async def test_turning_off_what_was_never_on_creates_no_row(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_watch(db, 7, False)
        assert await rows(database) == 0

    async def test_on_then_off_alone_leaves_no_row(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_watch(db, 7, True)
        async with database.session() as db:
            await preferences.set_watch(db, 7, False)
        assert await rows(database) == 0

    async def test_clearing_a_pin_keeps_watching(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, "a/b")
            await preferences.set_watch(db, 7, True)
        async with database.session() as db:
            await preferences.clear_pin(db, 7)
        async with database.session() as db:
            assert await preferences.watching(db, 7) is True

    async def test_clearing_a_pin_in_the_session_that_set_both_keeps_watching(
        self, database: Database
    ) -> None:
        """Unflushed, watch still holds True; the check must not read it as off."""
        async with database.session() as db:
            await preferences.pin_model(db, 7, "a/b")
            await preferences.set_watch(db, 7, True)
            await preferences.clear_pin(db, 7)
        async with database.session() as db:
            assert await preferences.watching(db, 7) is True

    async def test_a_stale_pin_or_voice_cleared_on_read_keeps_watching(
        self, database: Database
    ) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, "gone/model")
            await preferences.set_persona(db, 7, "retired")
            await preferences.set_watch(db, 7, True)
        async with database.session() as db:
            assert await preferences.effective_pin(db, 7, ["a/b"]) is None
            assert await preferences.effective_persona(db, 7, {"roast"}) is None
        async with database.session() as db:
            assert await preferences.watching(db, 7) is True

    async def test_turning_watching_off_keeps_every_other_choice(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.pin_model(db, 7, "a/b")
            await preferences.set_search(db, 7, False)
            await preferences.set_persona(db, 7, "roast")
            await preferences.set_watch(db, 7, True)
        async with database.session() as db:
            await preferences.set_watch(db, 7, False)
        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "a/b"
            assert await preferences.search_enabled(db, 7) is False
            assert await preferences.get_persona(db, 7) == "roast"
            assert await preferences.watching(db, 7) is False


class TestChimeSharesTheRow:
    async def test_off_unless_turned_on(self, database: Database) -> None:
        async with database.session() as db:
            assert await preferences.chiming(db, 7) is False

    async def test_on_then_off_alone_leaves_no_row(self, database: Database) -> None:
        async with database.session() as db:
            await preferences.set_chime(db, 7, True)
        async with database.session() as db:
            assert await preferences.chiming(db, 7) is True
            await preferences.set_chime(db, 7, False)
        assert await rows(database) == 0

    async def test_clearing_monitoring_keeps_the_row_while_chime_is_on(
        self, database: Database
    ) -> None:
        async with database.session() as db:
            await preferences.set_watch(db, 7, True)
            await preferences.set_chime(db, 7, True)
        async with database.session() as db:
            await preferences.set_watch(db, 7, False)
        async with database.session() as db:
            assert await preferences.chiming(db, 7) is True

    async def test_only_monitored_chats_are_chiming_chats(self, database: Database) -> None:
        """Chiming reads what monitoring kept; without it there is nothing to read."""
        async with database.session() as db:
            await preferences.set_watch(db, -100, True)
            await preferences.set_chime(db, -100, True)
            await preferences.set_chime(db, -200, True)
            await preferences.set_watch(db, -300, True)
        async with database.session() as db:
            assert await preferences.chiming_chats(db) == [-100]


async def test_a_turns_reads_of_the_row_are_one_query(database: Database) -> None:
    """A turn asks for the pin, the pin again, search, the voice and monitoring."""
    from sqlalchemy import event

    async with database.session() as db:
        await preferences.pin_model(db, 7, "p/primary")
        await preferences.set_search(db, 7, False)
    statements: list[str] = []

    def seen(conn: object, cursor: object, statement: str, *args: object) -> None:
        if "chat_preferences" in statement and statement.lstrip().upper().startswith("SELECT"):
            statements.append(statement)

    engine = database._engine.sync_engine  # noqa: SLF001
    event.listen(engine, "before_cursor_execute", seen)
    try:
        async with database.session() as db:
            assert await preferences.get_pinned_model(db, 7) == "p/primary"
            assert await preferences.effective_pin(db, 7, {"p/primary"}) == "p/primary"
            assert await preferences.search_enabled(db, 7) is False
            assert await preferences.get_persona(db, 7) is None
            assert await preferences.watching(db, 7) is False
    finally:
        event.remove(engine, "before_cursor_execute", seen)
    assert len(statements) == 1


async def test_a_chat_with_no_row_still_reads_the_defaults(database: Database) -> None:
    async with database.session() as db:
        assert await preferences.get_pinned_model(db, 9) is None
        assert await preferences.search_enabled(db, 9) is True
        assert await preferences.watching(db, 9) is False
        assert await preferences.chiming(db, 9) is False
        assert await preferences.get_timezone(db, 9) is None
