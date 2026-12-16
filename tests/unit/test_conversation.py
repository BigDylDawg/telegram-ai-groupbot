"""Assembling a turn: history trimming, attribution, and quoted context."""

from __future__ import annotations

from gptbot.chat.persona import SYSTEM_PROMPT
from gptbot.chat.session import (
    MIN_HISTORY_MESSAGES,
    QuotedMessage,
    already_in_history,
    build,
    compose,
    render_user_content,
    window_floor,
)
from gptbot.chat.tokens import estimate_message_tokens
from gptbot.db.models import StoredMessage


def stored(role: str, content: str, row_id: int | None = None) -> StoredMessage:
    record = StoredMessage(chat_id=1, role=role, content=content)
    # Set explicitly rather than left to the database: a held window is found
    # again by row ID, so a history without them exercises a different path.
    record.id = row_id
    return record


def conversation(ids: range, *, chars: int = 240) -> list[StoredMessage]:
    """A persisted history, IDs contiguous the way one busy chat's are.

    The row ID is written into the content as well, so a test can say which
    message a trim landed on rather than only how many survived.
    """
    return [
        stored("assistant" if row_id % 2 else "user", f"m{row_id} " + "x" * chars, row_id)
        for row_id in ids
    ]


def anchor_id(payload: list[dict[str, object]]) -> int:
    """Row ID of the oldest history message that survived the trim."""
    return int(str(payload[1]["content"]).split()[0][1:])


class TestRenderUserContent:
    def test_plain_message_in_a_dm_is_unchanged(self) -> None:
        assert render_user_content("hello", None, None) == "hello"

    def test_group_message_is_attributed(self) -> None:
        """Without a name the model cannot tell who is speaking in a group."""
        assert render_user_content("hello", "Alice", None) == "Alice: hello"

    def test_quote_is_included_as_context(self) -> None:
        quote = QuotedMessage(text="the earth is round", author="Bob", from_bot=False)
        rendered = render_user_content("why?", "Alice", quote)
        assert 'Replying to Bob: "the earth is round"' in rendered
        assert rendered.endswith("Alice: why?")

    def test_quoting_the_bot_reads_as_you(self) -> None:
        quote = QuotedMessage(text="Paris", author="GPTBot", from_bot=True)
        assert 'Replying to you: "Paris"' in render_user_content("why?", None, quote)

    def test_quote_from_unknown_author_still_renders(self) -> None:
        quote = QuotedMessage(text="something", author=None, from_bot=False)
        assert "Replying to someone" in render_user_content("what?", None, quote)

    def test_a_partial_quote_says_it_is_a_part(self) -> None:
        quote = QuotedMessage(text="Berlin is not.", author="Bob", from_bot=False, partial=True)
        assert 'Replying to Bob, about this part: "Berlin is not."' in render_user_content(
            "sure?", None, quote
        )

    def test_empty_quote_is_omitted(self) -> None:
        quote = QuotedMessage(text="", author="Bob", from_bot=False)
        assert render_user_content("hi", None, quote) == "hi"


class TestAlreadyInHistory:
    def test_exact_match_is_found(self) -> None:
        assert already_in_history("hello there", [stored("assistant", "hello there")])

    def test_absent_text_is_not_found(self) -> None:
        assert not already_in_history("hello there", [stored("assistant", "something else")])

    def test_chunked_reply_is_recognised(self) -> None:
        """A long bot reply is sent in pieces, so a quote is a substring of it."""
        assert already_in_history(
            "the middle part", [stored("assistant", "start the middle part end")]
        )

    def test_whitespace_differences_do_not_defeat_it(self) -> None:
        assert already_in_history("hello   there", [stored("assistant", "hello there")])

    def test_empty_quote_counts_as_present(self) -> None:
        assert already_in_history("", [])


class TestBuild:
    def test_system_prompt_leads_and_current_message_trails(self) -> None:
        payload = build([], "what is x", token_budget=8000)
        assert payload[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert payload[-1] == {"role": "user", "content": "what is x"}

    def test_history_is_included_in_order(self) -> None:
        history = [stored("user", "first"), stored("assistant", "second")]
        payload = build(history, "third", token_budget=8000)
        assert [m["content"] for m in payload[1:]] == ["first", "second", "third"]

    def test_history_is_trimmed_oldest_first_when_over_budget(self) -> None:
        history = [stored("user", "x" * 4000) for _ in range(10)]
        payload = build(history, "now", token_budget=2000)
        # Some history dropped, but the newest survives and the turn is intact.
        assert len(payload) < 12
        assert payload[-1]["content"] == "now"

    def test_current_message_survives_an_impossible_budget(self) -> None:
        """The turn must be sent even if nothing else fits."""
        history = [stored("user", "x" * 10000) for _ in range(5)]
        payload = build(history, "the question", token_budget=10)
        assert payload[0]["role"] == "system"
        assert payload[-1]["content"] == "the question"

    def test_generous_budget_keeps_everything(self) -> None:
        history = [stored("user", f"m{i}") for i in range(20)]
        payload = build(history, "now", token_budget=100_000)
        assert len(payload) == 22

    def test_roles_are_preserved_through_assembly(self) -> None:
        history = [stored("user", "q"), stored("assistant", "a")]
        payload = build(history, "q2", token_budget=8000)
        assert [m["role"] for m in payload] == ["system", "user", "assistant", "user"]


def window_tokens(payload: list[dict[str, object]]) -> int:
    return sum(estimate_message_tokens(str(m["content"])) for m in payload[1:-1])


def room(budget: int) -> int:
    """What a budget leaves for history beside the system prompt and "now"."""
    return budget - estimate_message_tokens(SYSTEM_PROMPT) - estimate_message_tokens("now")


class TestHeldWindow:
    """The window starts where it last did for as long as it fits, then is cut to half.

    A window that slides by one message per turn shows the model a different
    prompt prefix every request, so nothing past the system prompt is ever a
    cache hit.
    """

    def test_the_window_holds_still_while_it_fills(self) -> None:
        history = conversation(range(1, 201))
        held: int | None = None
        starts = []
        for turn in range(60):
            composed = compose(history, "now", token_budget=12_000, held=held)
            held = composed.first_id
            starts.append(held)
            history.extend(conversation(range(201 + turn * 2, 203 + turn * 2)))

        # Sliding would move it on all 60 turns.
        assert len(set(starts)) <= 6
        assert sorted(starts) == starts

    def test_a_moved_window_keeps_about_half_the_budget(self) -> None:
        """The old cut could land almost at the end: 43 rows became 4."""
        history = conversation(range(1, 301))
        payload = compose(history, "now", token_budget=12_000, held=1).payload
        one = estimate_message_tokens(str(history[-1].content))
        assert room(12_000) // 2 - one <= window_tokens(payload) <= room(12_000) // 2

    def test_row_ids_shared_with_other_chats_change_nothing(self) -> None:
        """Gaps between a chat's IDs used to decide where the cut could fall."""
        dense = conversation(range(1, 201))
        sparse = conversation(range(1, 201))
        for index, row in enumerate(sparse):
            row.id = 1_000 + index * 37
        kept = [len(compose(rows, "now", token_budget=12_000).payload) for rows in (dense, sparse)]
        assert kept[0] == kept[1]

    def test_it_never_overflows_the_budget(self) -> None:
        history = conversation(range(1, 301))
        for budget in (6_000, 8_000, 16_000, 32_000):
            for held in (None, 1, 150, 290, 9_999):
                payload = compose(history, "now", token_budget=budget, held=held).payload
                cost = sum(estimate_message_tokens(str(m["content"])) for m in payload)
                assert cost <= budget, f"budget {budget} held {held} overflowed at {cost}"

    def test_a_history_that_fits_is_sent_whole_and_stays_whole(self) -> None:
        history = conversation(range(5, 15))
        first = compose(history, "now", token_budget=32_000)
        assert first.first_id == 5
        history.extend(conversation(range(15, 25)))
        assert compose(history, "now", token_budget=32_000, held=5).first_id == 5

    def test_the_floor_is_where_compose_starts(self) -> None:
        history = conversation(range(1, 301))
        for held in (None, 1, 150, 250, 299):
            assert (
                window_floor(history, "now", token_budget=12_000, held=held)
                == compose(history, "now", token_budget=12_000, held=held).first_id
            )

    def test_one_enormous_message_does_not_shorten_the_next_turn(self) -> None:
        history = conversation(range(1, 201))
        crowded = compose(history, "x" * 18_000, token_budget=12_000, held=1)
        after = compose(history, "now", token_budget=12_000, held=crowded.first_id)
        assert len(crowded.payload) < len(after.payload)
        assert window_tokens(after.payload) >= room(12_000) // 2 - 200

    def test_a_retry_that_drops_the_last_exchange_keeps_the_start(self) -> None:
        history = conversation(range(1, 201))
        held = compose(history, "now", token_budget=12_000).first_id
        assert compose(history[:-2], "now", token_budget=12_000, held=held).first_id == held

    def test_a_held_row_that_was_deleted_falls_to_the_next(self) -> None:
        """The purge and /reset delete rows out from under a held start."""
        history = conversation(range(100, 120))
        assert compose(history, "now", token_budget=32_000, held=40).first_id == 100
        assert compose([], "now", token_budget=32_000, held=40).first_id is None

    def test_the_conversational_thread_survives_any_budget(self) -> None:
        history = conversation(range(1, 11), chars=4000)
        for held in (None, 1, 10):
            kept = compose(history, "now", token_budget=2_000, held=held).payload[1:-1]
            assert len(kept) == MIN_HISTORY_MESSAGES

    def test_history_without_row_ids_still_trims(self) -> None:
        """A hand built history has no IDs, so nothing can be held."""
        history = [stored("user", "x" * 4000) for _ in range(10)]
        payload = compose(history, "now", token_budget=8000, held=3).payload
        assert MIN_HISTORY_MESSAGES <= len(payload) - 2 < 10


class TestHistoryCap:
    """CHIME_HISTORY_TOKENS: a chime carries less history than the budget allows."""

    def test_the_cap_bounds_the_window_below_the_budget(self) -> None:
        past = conversation(range(1, 201))
        full = compose(past, "now", token_budget=100_000)
        capped = compose(past, "now", token_budget=100_000, history_cap=2_000)

        kept = capped.payload[1:-1]
        assert len(kept) < len(full.payload) - 2
        assert sum(estimate_message_tokens(str(row["content"])) for row in kept) <= 2_000
        # Where compose starts is where window_floor says it will.
        assert window_floor(past, "now", token_budget=100_000, history_cap=2_000) == anchor_id(
            capped.payload
        )

    def test_a_cap_larger_than_the_budget_changes_nothing(self) -> None:
        past = conversation(range(1, 201))

        assert (
            compose(past, "now", token_budget=8_000, history_cap=1_000_000).payload
            == compose(past, "now", token_budget=8_000).payload
        )


def test_a_capped_window_gives_up_none_of_its_cap() -> None:
    """Neither held nor cut to half: a chime never reads the cache."""
    past = conversation(range(1, 201))
    capped = compose(past, "now", token_budget=100_000, history_cap=2_000).payload[1:-1]

    spent = sum(estimate_message_tokens(str(row["content"])) for row in capped)
    one_more = estimate_message_tokens(str(past[-len(capped) - 1].content))
    assert spent <= 2_000 < spent + one_more
