from __future__ import annotations

import pytest

from gptbot.llm.limits import MAX_TOKENS_FLOOR, MODELS_ARRAY_CAP, batch_models


def test_cap_matches_the_probed_api_limit() -> None:
    """Pinned by scripts/probe.py against the live API. Do not change on a hunch."""
    assert MODELS_ARRAY_CAP == 3


def test_floor_matches_the_documented_value() -> None:
    assert MAX_TOKENS_FLOOR == 600


def test_exact_multiple_produces_full_batches() -> None:
    assert batch_models(["a", "b", "c", "d", "e", "f"]) == [["a", "b", "c"], ["d", "e", "f"]]


def test_remainder_lands_in_a_short_final_batch() -> None:
    assert batch_models(["a", "b", "c", "d"]) == [["a", "b", "c"], ["d"]]


def test_chain_shorter_than_the_cap_is_one_batch() -> None:
    assert batch_models(["a", "b"]) == [["a", "b"]]


def test_empty_chain_produces_no_batches() -> None:
    assert batch_models([]) == []


def test_order_is_preserved_across_batches() -> None:
    chain = [f"m{i}" for i in range(10)]
    assert [m for batch in batch_models(chain) for m in batch] == chain


def test_a_claude_entry_is_always_a_batch_of_its_own() -> None:
    """The Claude API has no models array, and OpenRouter does not know the name."""
    chain = ["anthropic:claude-opus-5-5", "a", "b", "c", "d"]

    assert batch_models(chain) == [["anthropic:claude-opus-5-5"], ["a", "b", "c"], ["d"]]


def test_openrouter_entries_either_side_of_a_claude_one_batch_apart() -> None:
    chain = ["a", "anthropic:claude-haiku-5-5", "b"]

    assert batch_models(chain) == [["a"], ["anthropic:claude-haiku-5-5"], ["b"]]


def test_openrouters_own_anthropic_slugs_still_batch() -> None:
    """A slash, not a colon: these are OpenRouter models and share its array."""
    chain = ["anthropic/claude-opus-5.5", "a"]

    assert batch_models(chain) == [["anthropic/claude-opus-5.5", "a"]]


def test_zero_cap_is_rejected_rather_than_looping_forever() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        batch_models(["a"], cap=0)
