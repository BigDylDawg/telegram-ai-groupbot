from __future__ import annotations

import pytest

from gptbot.llm.budget import MAX_TOKENS_CEILING, clamp, widen
from gptbot.llm.limits import MAX_TOKENS_FLOOR


@pytest.mark.parametrize("value", [0, 1, MAX_TOKENS_FLOOR - 1])
def test_below_the_floor_is_raised_to_it(value: int) -> None:
    """Below the floor the model returns nothing at all, not a shorter answer."""
    assert clamp(value) == MAX_TOKENS_FLOOR


def test_above_the_ceiling_is_capped() -> None:
    assert clamp(MAX_TOKENS_CEILING * 10) == MAX_TOKENS_CEILING


def test_value_in_range_is_untouched() -> None:
    assert clamp(2048) == 2048


def test_widen_doubles_by_default() -> None:
    assert widen(1000) == 2000


def test_widen_never_exceeds_the_ceiling() -> None:
    assert widen(MAX_TOKENS_CEILING) == MAX_TOKENS_CEILING


def test_widen_at_the_ceiling_is_a_fixed_point() -> None:
    """The chain uses this to decide retrying is pointless, so it must not grow."""
    assert widen(widen(MAX_TOKENS_CEILING)) == MAX_TOKENS_CEILING


def test_widen_result_still_clears_the_floor() -> None:
    assert widen(1) >= MAX_TOKENS_FLOOR


def test_zero_factor_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        widen(1000, factor=0)
