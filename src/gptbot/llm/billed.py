"""What a request that gave no answer was billed.

A usage row is written from the answer a turn ends with, so until 2026-12-16 a
request that was billed and answered nothing was in no total: a budget spent
entirely on thinking, a reply a safety check declined part way, or the request
that asked for a search when the answer after it then failed. Seen twice in
the saved logs, each a Claude reply that thought through its whole budget.

The client puts what a failed request cost on the error it raises
(`LLMError.billed`), and the chain, which sees every attempt, reports it to a
sink, which db/failed_spend.py is.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from gptbot.llm.errors import LLMError
from gptbot.llm.stream import TokenUsage


@dataclass(frozen=True)
class Billed:
    """What one request without an answer was billed."""

    model: str
    tokens: TokenUsage
    provider: str | None = None


# Called with the chat the attempt was for, or None where the chain was not
# told: a job's view of it, such as a chime check, names no chat.
SpendSink = Callable[[int | None, Billed], None]


def with_bill[E: LLMError](exc: E, model: str, provider: str | None, usage: dict[str, Any]) -> E:
    """`exc` carrying what its request cost, when the response reported it."""
    tokens = TokenUsage.from_payload(usage)
    if tokens is not None:
        exc.billed = Billed(model, tokens, provider)
    return exc
