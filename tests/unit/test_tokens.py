from __future__ import annotations

from gptbot.chat.tokens import (
    CHARS_PER_TOKEN,
    PER_MESSAGE_OVERHEAD,
    estimate_message_tokens,
    estimate_tokens,
)


def test_empty_text_costs_nothing() -> None:
    assert estimate_tokens("") == 0


def test_estimate_grows_with_length() -> None:
    assert estimate_tokens("x" * 100) > estimate_tokens("x" * 10)


def test_ratio_is_the_measured_value_not_the_folk_rule() -> None:
    """Measured at 2.41 to 2.78 chars/token. The familiar 4 undercounts by ~40%."""
    assert 2.0 <= CHARS_PER_TOKEN <= 3.0


def test_estimate_errs_high_rather_than_low() -> None:
    """Overestimating trims history early. Underestimating overflows the budget."""
    text = "x" * 1000
    generous_actual = len(text) / 2.78  # the loosest ratio measured
    assert estimate_tokens(text) > generous_actual


def test_message_estimate_includes_framing_overhead() -> None:
    assert estimate_message_tokens("hi") == estimate_tokens("hi") + PER_MESSAGE_OVERHEAD
