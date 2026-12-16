"""Which API a chain entry belongs to.

Every entry is an OpenRouter model ID unless it carries `CLAUDE_PREFIX`, which
routes it to the Claude API directly (PROJECT_PLAN.md 5.8). The prefix is a
colon on purpose: OpenRouter lists Anthropic's models itself as
`anthropic/claude-...`, with a slash, and those stay OpenRouter models.
"""

from __future__ import annotations

CLAUDE_PREFIX = "anthropic:"


def is_claude(model: str) -> bool:
    """Whether `model` is called through the Claude API rather than OpenRouter."""
    return model.startswith(CLAUDE_PREFIX)


def claude_model_id(model: str) -> str:
    """The ID the Claude API knows `model` by: the entry without its prefix."""
    return model.removeprefix(CLAUDE_PREFIX)


def claude_entry(model_id: str) -> str:
    """A Claude API model ID as the chain names it, so it can be matched back."""
    return model_id if is_claude(model_id) else f"{CLAUDE_PREFIX}{model_id}"
