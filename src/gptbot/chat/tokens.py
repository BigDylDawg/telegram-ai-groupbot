"""Token estimation.

No tiktoken. These models report tokenizer "Other", so tiktoken's counts would
be confidently wrong rather than approximately right. Instead the ratio below
was measured against real `usage` figures returned by the API.

Measured 2026-08-24 over four samples spanning prose, a question, and code:
2.41 to 2.78 characters per token, aggregating to 2.56. The value used is the
low end, because underestimating the character cost of a token means
overestimating the token count, which trims history slightly too eagerly. The
opposite error overflows the budget, which is far worse.

Note this is a long way from the familiar "4 characters per token" rule. Using
4 here would undercount tokens by roughly 40 percent: a prompt believed to be
2000 tokens would really be about 3200. Re-measure with scripts/probe.py if the
primary model changes.
"""

from __future__ import annotations

CHARS_PER_TOKEN = 2.4

# Every message carries a few tokens of role and delimiter framing on top of
# its text. Small, but it compounds across a long history.
PER_MESSAGE_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    """Approximate token count for a string. Deliberately errs high."""
    if not text:
        return 0
    return int(len(text) / CHARS_PER_TOKEN) + 1


def estimate_message_tokens(content: str) -> int:
    """Token cost of one chat message, framing included."""
    return estimate_tokens(content) + PER_MESSAGE_OVERHEAD
