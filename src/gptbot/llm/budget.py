"""Output budget arithmetic.

The floor is the whole point of this module. Reasoning tokens are spent before
content, so a budget under the floor yields an empty answer rather than a short
one, and no amount of configuration discipline reliably prevents someone
setting it too low.
"""

from __future__ import annotations

from gptbot.llm.limits import MAX_TOKENS_FLOOR

# The API accepts far more than this, but a Telegram message caps at 4096
# characters, so a larger budget buys nothing but latency and pool pressure.
MAX_TOKENS_CEILING = 8192
# The same for LLM_CLAUDE_MAX_TOKENS, whose room goes to thinking and to code
# rather than to a longer message. Under what the SDK lets a buffered request
# ask for (about 21,000).
CLAUDE_MAX_TOKENS_CEILING = 16_384


def clamp(max_tokens: int, ceiling: int = MAX_TOKENS_CEILING) -> int:
    """Force a budget into the range that actually produces answers."""
    return max(MAX_TOKENS_FLOOR, min(max_tokens, ceiling))


def widen(max_tokens: int, factor: int = 2) -> int:
    """Grow a budget after an EmptyCompletion, staying inside the ceiling.

    Returns the ceiling once it is reached, so a caller that keeps widening
    terminates instead of growing without bound.
    """
    if factor < 1:
        raise ValueError(f"factor must be at least 1, got {factor}")
    return clamp(max_tokens * factor)
