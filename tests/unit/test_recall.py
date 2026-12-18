"""Recall (Phase 15): searching stored conversation beyond the history window.

The search runs against a real SQLite database with the real FTS5 index and
triggers, because what is under test is mostly SQLite's behaviour: stemming,
what the triggers index, and whether a delete really leaves nothing behind.
"""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import text
from telegram import Chat, Message, Update, User

from gptbot.chat import recall as recollection
from gptbot.chat.session import compose, window_floor
from gptbot.db import history, recall
from gptbot.db.models import StoredMessage
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm.client import Completion

CHAT = -100
SAM = "Sam (@sam, id 7, lang en, admin)"


async def exchange(
    database: Database,
    asked: str,
    answered: str,
    *,
    chat_id: int = CHAT,
    speaker: str = SAM,
) -> tuple[int, int]:
    """A stored question and reply, the way a turn writes them: one session."""
    async with database.session() as db:
        question = await history.append(
            db, chat_id=chat_id, role="user", content=f"{speaker}: {asked}", speaker=speaker
        )
        reply = await history.append(db, chat_id=chat_id, role="assistant", content=answered)
    return question.id, reply.id


async def found(database: Database, words: list[str], **kw: Any) -> list[tuple[str, ...]]:
    async with database.session() as db:
        exchanges = await recall.search(db, kw.pop("chat_id", CHAT), words, **kw)
    return [tuple(recollection.own_words(row) for row in e.rows) for e in exchanges]


class TestTerms:
    def test_the_words_worth_searching_for(self) -> None:
        assert recollection.terms("@gptbot hey what do you remember about the kite war?") == [
            "kite",
            "war",
        ]

    def test_filler_short_words_digits_and_repeats_go(self) -> None:
        assert recollection.terms("Thanks! ok 2026 so the war, the WAR, again") == ["war"]

    def test_nothing_worth_searching_is_no_search(self) -> None:
        assert recollection.terms("thanks!") == []

    def test_letters_beyond_ascii_are_words(self) -> None:
        assert recollection.terms("the café in Zürich") == ["café", "zürich"]

    def test_underscores_split_as_the_index_splits_them(self) -> None:
        """A word the index never holds would match nothing and still count."""
        assert recollection.terms("the kite___war") == ["kite", "war"]

    def test_variants_of_one_word_are_one_word(self) -> None:
        """Stemmed alike in the index, "kite kites" would pass for two words."""
        assert recollection.terms("kites, the kite, started to start") == ["kites", "started"]

    def test_a_different_word_is_not_a_variant(self) -> None:
        assert recollection.terms("war ward") == ["war", "ward"]

    def test_at_most_eight(self) -> None:
        many = " ".join(f"word{letter}" for letter in "abcdefghijk")
        assert len(recollection.terms(many)) == recollection.MAX_TERMS


class TestMatchExpression:
    def test_one_word_is_that_word_quoted(self) -> None:
        assert recall.match_expression(["kite"]) == '"kite"'

    def test_several_need_any_two(self) -> None:
        """Quoted, NEAR and OR are words to FTS5, never operators."""
        assert recall.match_expression(["near", "or", "not"]) == (
            '("near" AND "or") OR ("near" AND "not") OR ("or" AND "not")'
        )

    def test_a_quote_cannot_end_the_string(self) -> None:
        assert recall.match_expression(['a"b']) == '"a""b"'


class TestSpeakerId:
    @pytest.mark.parametrize(
        ("speaker", "expected"),
        [
            ("Sam (@sam, id 7, lang en, admin)", 7),
            ("Sam (id 12)", 12),
            ("Sam (the kid 9) (id 3)", 3),
            ("Sam", None),
            (None, None),
        ],
    )
    def test_read_from_the_attribution(self, speaker: str | None, expected: int | None) -> None:
        assert recall.speaker_id(speaker) == expected


class TestOwnWords:
    def row(self, content: str, speaker: str | None = SAM, role: str = "user") -> StoredMessage:
        return StoredMessage(id=1, chat_id=CHAT, role=role, content=content, speaker=speaker)

    def test_the_prefix_goes(self) -> None:
        assert recollection.own_words(self.row(f"{SAM}: hello")) == "hello"

    def test_a_quote_line_goes_with_it(self) -> None:
        content = f'[Replying to you: "earlier"]\n{SAM}: hello'
        assert recollection.own_words(self.row(content)) == "hello"

    def test_a_reply_is_kept_whole(self) -> None:
        row = self.row(f"{SAM}: looks like a prefix", speaker=None, role="assistant")
        assert recollection.own_words(row) == f"{SAM}: looks like a prefix"


class TestBriefSpeaker:
    def test_role_language_and_premium_go(self) -> None:
        full = "Sam Smith (@sam, id 7, lang en, premium, administrator)"
        assert recollection.brief_speaker(full) == "Sam Smith (@sam, id 7)"

    def test_a_name_with_brackets_survives(self) -> None:
        assert recollection.brief_speaker("Sam (the man) (id 7, admin)") == "Sam (the man) (id 7)"

    def test_anything_unexpected_is_left_alone(self) -> None:
        assert recollection.brief_speaker("Sam") == "Sam"


class TestExcerpt:
    def test_a_short_message_is_whole(self) -> None:
        assert recollection.excerpt("the\nkite   war", ["kite"]) == "the kite war"

    def test_a_long_one_is_cut_around_the_match(self) -> None:
        body = "x " * 400 + "the kites went to war " + "y " * 400
        cut = recollection.excerpt(body, ["kite"], limit=100)
        assert "kites went to war" in cut
        assert cut.startswith(recollection.CUT) and cut.endswith(recollection.CUT)

    def test_no_match_starts_at_the_start(self) -> None:
        cut = recollection.excerpt("a " * 400, ["kite"], limit=50)
        assert not cut.startswith(recollection.CUT)


def made(row_id: int, content: str, role: str = "user") -> StoredMessage:
    return StoredMessage(
        id=row_id,
        chat_id=CHAT,
        role=role,
        content=f"{SAM}: {content}" if role == "user" else content,
        speaker=SAM if role == "user" else None,
        created_at=dt.datetime(2026, 8, 25, 12, tzinfo=dt.UTC),
    )


def pair(row_id: int, asked: str = "the kite war", answered: str = "it was fierce") -> Any:
    return recall.Exchange(rows=(made(row_id, asked), made(row_id + 1, answered, "assistant")))


class TestBlock:
    def test_best_first_in_oldest_first_out(self) -> None:
        note = recollection.block(
            recollection.Found(words=("kite",), exchanges=(pair(20, "second"), pair(10, "first"))),
            floor=None,
            cap=2000,
        )
        assert note.text is not None
        lines = note.text.splitlines()
        assert lines[0] == recollection.HEADER and lines[-1] == recollection.FOOTER
        # Numbered oldest first, every line of an exchange alike (Phase 26).
        assert lines[1] == "[E1] [25 Aug] Sam (@sam, id 7): first"
        assert lines[2] == "[E1] [25 Aug] You: it was fierce"
        assert lines[3].startswith("[E2] ") and "second" in lines[3]
        assert (note.sent, note.available) == (2, 2)
        assert [receipt.number for receipt in note.receipts] == [1, 2]

    def test_numbering_starts_where_it_is_told(self) -> None:
        """search_history continues after the turn's own numbers."""
        note = recollection.block(
            recollection.Found(words=("kite",), exchanges=(pair(10),)),
            floor=None,
            cap=2000,
            start=4,
        )
        assert note.text is not None
        assert note.text.splitlines()[1].startswith("[E4] ")
        assert [receipt.number for receipt in note.receipts] == [4]

    def test_nothing_the_window_already_carries(self) -> None:
        note = recollection.block(
            recollection.Found(words=("kite",), exchanges=(pair(10), pair(50))), floor=40, cap=2000
        )
        assert (note.sent, note.available) == (1, 1)

    def test_the_cap_holds_and_a_smaller_one_still_fits(self) -> None:
        big = pair(10, "kite " * 300)
        note = recollection.block(
            recollection.Found(words=("kite",), exchanges=(big, pair(30))), floor=None, cap=300
        )
        assert note.sent == 1 and note.tokens <= 300
        assert note.text is not None and "it was fierce" in note.text

    def test_nothing_fits_is_no_note(self) -> None:
        note = recollection.block(
            recollection.Found(words=("kite",), exchanges=(pair(10),)), floor=10, cap=2000
        )
        assert note.text is None


class TestSearch:
    async def test_stemmed_so_kites_finds_kite(self, database: Database) -> None:
        await exchange(database, "tell me about the kites", "they are at war")
        assert await found(database, ["kite"]) == [("tell me about the kites", "they are at war")]

    async def test_only_this_chat(self, database: Database) -> None:
        """A direct chat never surfaces in a group."""
        await exchange(database, "the kite war", "fierce", chat_id=7)
        assert await found(database, ["kite"]) == []

    async def test_two_words_must_both_match(self, database: Database) -> None:
        await exchange(database, "a kite sang", "lovely")
        await exchange(database, "the war ended", "good")
        await exchange(database, "the kite war", "fierce")
        assert await found(database, ["kite", "war"]) == [("the kite war", "fierce")]

    async def test_a_reply_that_matched_brings_its_question(self, database: Database) -> None:
        await exchange(database, "what happened?", "the kite war began")
        assert await found(database, ["kite"]) == [("what happened?", "the kite war began")]

    async def test_both_halves_matching_is_one_exchange(self, database: Database) -> None:
        await exchange(database, "the kite war?", "yes, the kite war")
        assert len(await found(database, ["kite"])) == 1

    async def test_before_leaves_out_the_question_being_retried(self, database: Database) -> None:
        asked, _ = await exchange(database, "the kite war", "fierce")
        assert await found(database, ["kite"], before=asked) == []

    async def test_the_attribution_is_not_searched(self, database: Database) -> None:
        """Otherwise asking about "admin" would match everything an admin said."""
        await exchange(database, "hello there", "hi")
        assert await found(database, ["admin"]) == []
        assert await found(database, ["sam"]) == []

    async def test_single_word_matches_cannot_crowd_out_two_word_ones(
        self, database: Database
    ) -> None:
        """The rule is in the query, so the candidate limit counts only rows that pass it."""
        await exchange(database, "the kite war", "fierce")
        for n in range(recall.CANDIDATES + 5):
            await exchange(database, f"a kite kite kite {n}", "ok")
        assert await found(database, ["kite", "war"]) == [("the kite war", "fierce")]

    async def test_nobody_opted_out_is_recalled(self, database: Database) -> None:
        """A chime copies someone who never addressed the bot into history; /optout
        does not reach it there, so recall must not bring it back."""
        from gptbot.db.models import ChatOptOut

        await exchange(database, "the kite war", "fierce", speaker="Pat (@pat, id 9)")
        await exchange(database, "the kite war again", "still", speaker=SAM)
        async with database.session() as db:
            db.add(ChatOptOut(chat_id=CHAT, user_id=9))
        assert await found(database, ["kite"]) == [("the kite war again", "still")]

    async def test_fts_syntax_is_just_words(self, database: Database) -> None:
        await exchange(database, "near or not", "fine")
        assert await found(database, ["NEAR", "OR"]) == [("near or not", "fine")]


class TestDeletingReachesTheIndex:
    """What the retention purge, /reset and /retry remove is gone from search too."""

    async def index_bytes(self, database: Database) -> bytes:
        async with database.session() as db:
            rows = await db.execute(text("SELECT block FROM messages_fts_data"))
            return b"".join(block for (block,) in rows if block)

    async def test_reset(self, database: Database) -> None:
        await exchange(database, "the zygomorphic war", "fierce")
        assert b"zygomorph" in await self.index_bytes(database)

        async with database.session() as db:
            await history.clear(db, CHAT)

        assert await found(database, ["zygomorphic"]) == []
        # secure-delete: not merely unreachable, gone from the index's data.
        assert b"zygomorph" not in await self.index_bytes(database)

    async def test_the_retention_purge(self, database: Database) -> None:
        await exchange(database, "the zygomorphic war", "fierce")
        async with database.session() as db:
            await history.purge(db, before=dt.datetime.now(tz=dt.UTC) + dt.timedelta(seconds=1))
        assert await found(database, ["zygomorphic"]) == []
        assert b"zygomorph" not in await self.index_bytes(database)

    async def test_a_retried_reply_is_searched_as_rewritten(self, database: Database) -> None:
        _, answer = await exchange(database, "who won", "the zygomorphic side")
        async with database.session() as db:
            await history.replace_reply(db, answer, "the other side", model="m", voice=None)
        assert await found(database, ["zygomorphic"]) == []
        assert b"zygomorph" not in await self.index_bytes(database)
        assert await found(database, ["other", "side"]) == [("who won", "the other side")]


class TestCompose:
    def history_of(self, count: int) -> list[StoredMessage]:
        return [
            made(i, "filler " * 40, "user" if i % 2 else "assistant") for i in range(1, count + 1)
        ]

    def test_the_history_cut_ignores_what_was_found(self) -> None:
        """The cut must hold still for the cache, whether or not anything is recalled."""
        past = self.history_of(200)
        kw: dict[str, Any] = {"token_budget": 8000, "recall_reserve": 2000}
        without = compose(past, "hi", **kw)
        with_find = compose(
            past,
            "hi",
            recalled=recollection.Found(words=("kite",), exchanges=(pair(1),)),
            **kw,
        )
        assert without.payload[1:-1] == with_find.payload[1:-1]

    def test_it_rides_before_chatter_and_the_message(self) -> None:
        past = self.history_of(200)
        composed = compose(
            past,
            "Sam: hi",
            token_budget=8000,
            today=dt.date(2026, 9, 23),
            chatter="[chatter]",
            chatter_reserve=100,
            recalled=recollection.Found(words=("kite",), exchanges=(pair(1),)),
            recall_reserve=2000,
        )
        lines = str(composed.payload[-1]["content"]).split("\n")
        assert lines[0].startswith("[Today is")
        assert lines[1] == recollection.HEADER
        assert lines[-2:] == ["[chatter]", "Sam: hi"]
        assert composed.recall.sent == 1

    def test_it_names_what_an_answer_after_a_search_may_leave_out(self) -> None:
        """Exactly the recall and chatter text, so the chain can take it out whole."""
        from gptbot.llm.search import without_parts

        composed = compose(
            self.history_of(200),
            "Sam: hi",
            token_budget=8000,
            today=dt.date(2026, 9, 23),
            memories="[Known about people here]\nSam likes kites",
            chatter="[chatter]",
            chatter_reserve=100,
            recalled=recollection.Found(words=("kite",), exchanges=(pair(1),)),
            recall_reserve=2000,
        )
        recalled, chatter = composed.background
        assert recalled.startswith(recollection.HEADER)
        assert chatter == "[chatter]"
        lean = str(without_parts(composed.payload, composed.background)[-1]["content"])
        assert lean.split("\n") == [
            "[Today is Wednesday 23 September 2026, UTC]",
            "[Known about people here]",
            "Sam likes kites",
            "Sam: hi",
        ]

    def test_nothing_found_or_kept_is_no_background(self) -> None:
        assert compose(self.history_of(4), "hi", token_budget=8000).background == ()

    def test_window_floor_is_where_compose_cuts(self) -> None:
        past = self.history_of(200)
        kw: dict[str, Any] = {"token_budget": 8000, "recall_reserve": 2000}
        floor = window_floor(past, "hi", **kw)
        payload = compose(past, "hi", **kw).payload
        first = next(row for row in past if row.id == floor)
        assert payload[1]["content"] == first.content
        assert len(payload) - 2 == len([row for row in past if row.id >= (floor or 0)])

    def test_no_reserve_is_no_recall(self) -> None:
        composed = compose(
            self.history_of(4),
            "hi",
            token_budget=8000,
            recalled=recollection.Found(words=("kite",), exchanges=(pair(1),)),
        )
        assert recollection.HEADER not in str(composed.payload[-1]["content"])


class RecordingChain:
    def __init__(self) -> None:
        self.payloads: list[list[dict[str, str]]] = []

    @property
    def chain(self) -> list[str]:
        return ["p/primary"]

    def without_walled(self) -> Any:
        return self

    def for_chat(self, chat_id: int) -> Any:
        return self

    def with_background(self, parts: tuple[str, ...]) -> Any:
        return self

    async def complete(self, messages: list[dict[str, str]]) -> Completion:
        self.payloads.append(messages)
        return Completion(
            text="an answer",
            model="p/primary",
            provider="Test",
            prompt_tokens=1,
            completion_tokens=1,
            reasoning_tokens=0,
            cached_tokens=0,
        )


def asking(question: str, message_id: int = 500) -> Update:
    msg = Message(
        message_id=message_id,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="Sam", is_bot=False),
        text=question,
        entities=(),
    )
    return Update(update_id=message_id, message=msg)


def context_for(chain: RecordingChain, database: Database, recall_tokens: int) -> MagicMock:
    context = MagicMock()
    context.bot.id = 42
    context.bot.username = "gptbot"
    context.bot.send_chat_action = AsyncMock()
    context.application.bot_data = {
        chat_handler.CHAIN_KEY: chain,
        chat_handler.DB_KEY: database,
        chat_handler.BUDGET_KEY: 8000,
        chat_handler.STREAM_KEY: False,
        chat_handler.RECALL_KEY: recall_tokens,
    }
    return context


class TestAFindReachesTheTurn:
    """Through `respond`, so the wiring is covered as well as the pieces."""

    @pytest.fixture
    def reply(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        mock = AsyncMock()
        monkeypatch.setattr(Message, "reply_text", mock)
        return mock

    async def seed(self, database: Database) -> None:
        # The kite war first, then enough since that it has left the window.
        await exchange(database, "the kite war has begun", "red against blue", chat_id=7)
        for n in range(80):
            await exchange(database, f"filler question {n} " * 8, "filler " * 30, chat_id=7)

    async def test_asked_about_it_the_bot_sees_it(
        self, database: Database, reply: AsyncMock
    ) -> None:
        await self.seed(database)
        chain = RecordingChain()

        await chat_handler.respond(
            asking("who won the kite war?"), context_for(chain, database, 2000)
        )

        sent = chain.payloads[-1]
        window = " ".join(str(m["content"]) for m in sent[1:-1])
        assert "red against blue" not in window
        assert recollection.HEADER in str(sent[-1]["content"])
        assert "red against blue" in str(sent[-1]["content"])

    async def test_a_topic_discussed_now_still_recalls_its_past(
        self, database: Database, reply: AsyncMock
    ) -> None:
        """Found by review: searched before the window was removed, today's rows
        filled every candidate and nothing older came back."""
        await self.seed(database)
        for n in range(recall.CANDIDATES + 5):
            await exchange(database, f"kite war {n}", "yes", chat_id=7)
        chain = RecordingChain()

        await chat_handler.respond(
            asking("who won the kite war?"), context_for(chain, database, 2000)
        )

        assert "red against blue" in str(chain.payloads[-1][-1]["content"])

    async def test_recall_off_recalls_nothing(self, database: Database, reply: AsyncMock) -> None:
        await self.seed(database)
        chain = RecordingChain()

        await chat_handler.respond(asking("who won the kite war?"), context_for(chain, database, 0))

        assert recollection.HEADER not in str(chain.payloads[-1][-1]["content"])
