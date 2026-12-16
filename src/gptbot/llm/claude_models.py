"""The Claude models this key can call, and what each one takes (Phase 42).

Read from the Models API, which costs nothing, by an hourly job and never on a
turn. So a model Anthropic adds can be chosen without a change here, a retired
one stops being offered, and what a request may carry comes from the API
rather than from a list kept in this file.

What differs between them, checked on 2026-12-15 by counting tokens (free)
for a request carrying this bot's tools on all fourteen the key listed: the
two 4.6 models refuse effort "xhigh", and Haiku 4.5 refuses any effort and the
newer web tools. Opus 4.6 to 4.8 and Sonnet 4.6 think only when asked to.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from anthropic.types.beta import BetaModelInfo

from gptbot.llm.providers import claude_entry, claude_model_id

# Every effort level the API has, lowest first.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
# Those a chat may choose. The two above high are left to the configuration:
# thinking is paid out of the reply's own room, and at high it has already
# spent all 2,000 tokens of one and left no answer (2026-12-01).
CHAT_EFFORTS = ("low", "medium", "high")


@dataclass(frozen=True)
class ClaudeModel:
    """One model as the Models API describes it."""

    # As the chain names it, prefix included, so it can be pinned as it is.
    entry: str
    # "Claude Opus 5.5", the API's own name for it.
    name: str
    # The levels it accepts, empty for a model that refuses the parameter.
    efforts: tuple[str, ...]
    # Whether it takes `thinking: adaptive`.
    adaptive: bool
    # Whether it can run code: the web tools that filter pages with code of
    # their own need it, and so does the code execution tool.
    dynamic_tools: bool
    images: bool
    # Whether a declined request has another Claude model to fall back to.
    falls_back: bool

    @property
    def short_name(self) -> str:
        """The name without the family, for a button: "Opus 5.5"."""
        return self.name.removeprefix("Claude ")

    def effort(self, wanted: str) -> str | None:
        """The level to send for `wanted`: itself, or the nearest one below that is taken.

        None for a model that takes no effort at all, which is sent none.
        """
        if not self.efforts or wanted not in EFFORT_LEVELS:
            return wanted if self.efforts else None
        at_most = EFFORT_LEVELS[: EFFORT_LEVELS.index(wanted) + 1]
        taken = [level for level in at_most if level in self.efforts]
        return taken[-1] if taken else self.efforts[0]


def from_listing(models: Iterable[BetaModelInfo]) -> dict[str, ClaudeModel]:
    """The listing by chain entry, in the API's order, which is newest first.

    A retired model is left out, since a request naming it fails, and so is
    one described without capabilities, since nothing says what it takes.
    """
    found: dict[str, ClaudeModel] = {}
    for model in models:
        can = model.capabilities
        if can is None or model.lifecycle == "retired":
            continue
        levels = {
            "low": can.effort.low,
            "medium": can.effort.medium,
            "high": can.effort.high,
            "xhigh": can.effort.xhigh,
            "max": can.effort.max,
        }
        taken = tuple(
            level
            for level in EFFORT_LEVELS
            if (said := levels[level]) is not None and said.supported
        )
        entry = claude_entry(model.id)
        found[entry] = ClaudeModel(
            entry=entry,
            name=model.display_name,
            efforts=taken if can.effort.supported else (),
            adaptive=can.thinking.types.adaptive.supported,
            dynamic_tools=can.code_execution.supported,
            images=can.image_input.supported,
            falls_back=bool(model.allowed_fallback_models),
        )
    return found


def named(models: Iterable[ClaudeModel], typed: str) -> ClaudeModel | None:
    """The model whose whole name or ID `typed` is: "opus 5", "Claude Haiku 5.5"."""
    wanted = _plain(typed)
    return next((model for model in models if wanted and wanted in _names(model)), None)


def matching(models: Iterable[ClaudeModel], typed: str) -> list[ClaudeModel]:
    """Every model with `typed` somewhere in its name or ID, newest first."""
    wanted = _plain(typed)
    return [model for model in models if wanted and any(wanted in n for n in _names(model))]


def _plain(text: str) -> str:
    return "-".join(claude_model_id(text.strip().casefold()).replace(".", "-").split())


def _names(model: ClaudeModel) -> tuple[str, str, str]:
    return _plain(model.entry), _plain(model.name), _plain(model.short_name)
