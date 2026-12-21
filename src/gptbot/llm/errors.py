"""Typed failures from the LLM layer.

Every one of these is recoverable in a different way, which is why they are
distinct types rather than one error with a string. Collapsing EmptyCompletion
into a generic failure in particular is how a null-content response reaches a
user as a blank message.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gptbot.llm.billed import Billed


class LLMError(Exception):
    """Base for everything this layer raises.

    `tried` names the providers OpenRouter already burned inside this one
    request, read from `error.metadata.previous_errors`. With a `models` array
    the server walks the batch itself, so without this a log can only say that
    a batch failed, never which entries it got through on the way. Empty
    whenever the server sent no metadata, which includes every success.
    """

    def __init__(self, message: str, *, tried: list[str] | None = None) -> None:
        super().__init__(message)
        self.tried: list[str] = tried or []
        # What the failed request cost, set by the client when the response
        # said: a budget spent on thinking is billed like an answer (llm/billed.py).
        self.billed: Billed | None = None


class LLMRateLimited(LLMError):
    """429. The pool is busy, and this is usually brief.

    `retry_after` carries the server's own hint when it sends one. Prefer it
    over any locally computed backoff: the server knows when it will be ready.

    `resets_in` is seconds until the limit that was hit clears, read from the
    `X-RateLimit-Reset` header. It is the only thing that separates a busy pool
    from an exhausted quota: OpenRouter returns the same 429 and the same
    "Rate limit exceeded" text for a per-minute limit and a per-day one, so the
    message cannot be matched on. None when the header is absent, which is the
    case for a provider-side limit rather than an OpenRouter one.
    """

    def __init__(
        self,
        message: str,
        retry_after: float | None = None,
        resets_in: float | None = None,
        *,
        tried: list[str] | None = None,
    ) -> None:
        super().__init__(message, tried=tried)
        self.retry_after = retry_after
        self.resets_in = resets_in


class EmptyCompletion(LLMError):
    """The model returned no content.

    Two different failures wear this type, and `finish_reason` is what tells
    them apart.

    `"length"` is the starved case: reasoning tokens are spent before content,
    so too small a budget produces `content: null` with the whole budget gone
    on thinking. A larger budget is the remedy.

    `"stop"` is a model that ended its turn having emitted only reasoning. It
    chose to stop, so a larger budget changes nothing: at twice the room it
    stops in the same place. Retrying that is only worth one attempt, on the
    chance the pool glitched, and never with a widened budget.

    Either way this is never an empty reply to render.
    """

    def __init__(
        self,
        message: str,
        finish_reason: str | None = None,
        *,
        tried: list[str] | None = None,
        reasoning_chars: int = 0,
        reasoning_tokens: int = 0,
    ) -> None:
        super().__init__(message, tried=tried)
        self.finish_reason = finish_reason
        # How much thinking the model emitted before stopping. Distinguishes a
        # provider returning nothing at all from a model that talked itself
        # out of answering.
        self.reasoning_chars = reasoning_chars
        # The same question in tokens, for Claude: its thinking text is never
        # returned (display omitted), so reasoning_chars reads 0 there even when
        # the whole budget went on thinking.
        self.reasoning_tokens = reasoning_tokens

    @property
    def starved(self) -> bool:
        """Whether a larger budget could have produced content."""
        return self.finish_reason == "length"


class LLMCutOff(LLMError):
    """The provider ended a generation in error after it had begun: `finish_reason: "error"`.

    Not an EmptyCompletion, which is a model that produced nothing: this one
    produced the start of something, and a provider failure ended it. Until
    2026-11-23 any text that arrived was taken as the whole answer. Observed
    in the ten days before: five gemini-4-carbon replies of 63 to 126
    characters with no usage block, three on requests offering search, and
    the two buffered ones each after an empty attempt that logged
    `finish_reason=error`. The five's own finish_reason was never logged, so
    that it was "error" is inferred. Once text is on screen this is final and
    the handler marks the reply cut short; before that the chain treats it as
    any failed attempt. `chars` is how much text arrived, for the log.

    A Claude answer that never matched the schema it was held to is one too.
    """

    def __init__(self, message: str, *, chars: int = 0, tried: list[str] | None = None) -> None:
        super().__init__(message, tried=tried)
        self.chars = chars


class LLMBadRequest(LLMError):
    """400. The request itself is wrong, so retrying it changes nothing."""


class LLMUnavailable(LLMError):
    """Every model in the chain failed. The user gets an apology, not a retry."""


class LLMQuotaExhausted(LLMError):
    """A 429 that will not clear soon, so waiting is the only option.

    Raised by the chain rather than the client: the client reports what the
    server said, and whether a reset is too far away to sit through is a policy
    decision. Distinct from LLMUnavailable because the answer differs. An
    exhausted quota has a known reset, so the user can be told when to come
    back instead of being told to try again shortly and hitting the same wall.
    """

    def __init__(
        self,
        message: str,
        resets_in: float | None = None,
        *,
        tried: list[str] | None = None,
    ) -> None:
        super().__init__(message, tried=tried)
        self.resets_in = resets_in


class LLMOutOfFunds(LLMQuotaExhausted):
    """Nothing in the chain can be paid for: every entry is behind a wall for it.

    Waiting a few seconds does not help, and `resets_in` is only when the bot
    asks again, not when there is money, so neither belongs in the answer.
    `credit` is whether Claude's credit is part of it, which has a renewal date
    to name; money at OpenRouter comes back when someone adds it.
    """

    def __init__(
        self,
        message: str,
        resets_in: float | None = None,
        *,
        credit: bool = False,
        tried: list[str] | None = None,
    ) -> None:
        super().__init__(message, resets_in, tried=tried)
        self.credit = credit


class LLMRefused(LLMError):
    """Claude declined: HTTP 200 with `stop_reason: "refusal"`.

    Never an EmptyCompletion. A refusal is a safety classifier's decision, so
    the retry-once that answers a pool glitch would pay for the same decline
    twice. Every request already asked the server to re-run a decline on
    another Claude model (`fallbacks`), so this means that refused too, and
    the chain hands the turn on. `category` is Anthropic's label, and may be
    None.
    """

    def __init__(
        self, message: str, category: str | None = None, *, tried: list[str] | None = None
    ) -> None:
        super().__init__(message, tried=tried)
        self.category = category


class LLMCreditExhausted(LLMError):
    """The Claude API refuses until the credit refreshes or a limit resets.

    Several responses mean this: a 400 saying the credit balance is too low, a
    400 for a spend limit the owner set, a 429 for the tier's monthly spend
    cap, and a 402. None of them clears on a retry, so the chain walls Claude
    off and hands the turn on. `until` is the time the message named, when it
    named one; otherwise the chain decides from the credit's reset day.
    """

    def __init__(
        self,
        message: str,
        until: dt.datetime | None = None,
        *,
        tried: list[str] | None = None,
    ) -> None:
        super().__init__(message, tried=tried)
        self.until = until


# The limit_source OpenRouter gives a 402 that clears by itself: running and
# just finished requests fill the account's in-flight budget.
IN_FLIGHT_BUDGET = "openrouter_in_flight_budget"


class LLMPaymentRequired(LLMError):
    """OpenRouter's 402: the account or its key cannot pay for this request.

    Never LLMCreditExhausted, which is the Claude API's and stands Claude's
    wall. OpenRouter weighs the prompt and `max_tokens` against the balance
    before anything runs, so this arrives at once, bills nothing, and says
    nothing about the tools or the model. `limit_source` is
    `error.metadata.limit_source` as sent, None when absent: the docs (read
    2026-12-15) name `openrouter_credits`, `openrouter_key_limit` and
    IN_FLIGHT_BUDGET. A negative balance refuses free models too.
    """

    def __init__(
        self,
        message: str,
        limit_source: str | None = None,
        retry_after: float | None = None,
        *,
        tried: list[str] | None = None,
    ) -> None:
        super().__init__(message, tried=tried)
        self.limit_source = limit_source
        self.retry_after = retry_after

    @property
    def transient(self) -> bool:
        """Whether it clears by itself. By the docs only such a 402 carries Retry-After."""
        return self.limit_source == IN_FLIGHT_BUDGET or self.retry_after is not None


class CatalogueUnavailable(LLMError):
    """The model catalogue could not be read.

    Never fatal. The configured chain is what answers messages; the catalogue
    only decides what /modellist may offer, so a caller degrades the menu
    rather than the bot.
    """


class LLMFileTooBig(LLMError):
    """A file code execution wrote that Telegram would not take, so it was not downloaded."""

    def __init__(self, name: str, size: int, limit: int) -> None:
        super().__init__(f"file is {size} bytes, over {limit}")
        self.name = name
        self.size = size
