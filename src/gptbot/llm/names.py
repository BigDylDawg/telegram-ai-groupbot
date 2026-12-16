"""A model asked for by name at the start of a message (Phase 29).

"opus, settle this" is answered by the reachable model called opus, for that
turn only. The names come from the model IDs themselves, never from a list
written here: `claude-opus-5-5` answers to `opus`, `claude` and its whole
name, `google/gemini-4-carbon` to `carbon`, `gemini` and `gemini-4-carbon`.
So a change to the chain changes the names with it, and nothing here can
name a model the configuration does not.

Only the comma or colon form at the very start of a message counts (after the
bot's own @mention, which is how a group addresses it), so a model's name
said in passing never moves a turn. A word that is not a reachable model's
name is ordinary text and is left alone: nothing is guessed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from gptbot.llm.providers import claude_model_id

# Words in model IDs that mark a variant, a tier or a router rather than say
# which model it is, or that people here would open a message with anyway.
# "gpt" and "bot" because this bot is GPTBot: "gpt, what's the time" is the
# bot being addressed, not a request for some model with gpt in its ID.
GENERIC = frozenset(
    {
        "air",
        "alpha",
        "auto",
        "base",
        "beta",
        "bot",
        "chat",
        "code",
        "coder",
        "dev",
        "exp",
        "experimental",
        "fast",
        "free",
        "gpt",
        "instruct",
        "large",
        "latest",
        "lite",
        "max",
        "medium",
        "mini",
        "nano",
        "next",
        "note",
        "online",
        "plus",
        "preview",
        "pro",
        "small",
        "thinking",
        "turbo",
        "ultra",
        "vision",
    }
)

# Shorter than this is a version mark or an abbreviation ("it", "v2"), not a name.
MIN_NAME = 3

# The opening of a message, past the bot's own @mention: one word (hyphens and
# dots allowed inside it), then a comma or a colon, then something to answer.
_OPENING = re.compile(r"\s*([^\W\d_][\w.\-]*?)\s*[,:]\s*\S", re.UNICODE)


def names_for(model: str) -> frozenset[str]:
    """What `model` may be called: its name without vendor or variant, and its words.

    Lower case. Only words of letters alone count, at least MIN_NAME long and
    not GENERIC; the whole name counts when it is not GENERIC itself.
    """
    base = claude_model_id(model).rsplit("/", 1)[-1].split(":", 1)[0].casefold()
    names: set[str] = set()
    if len(base) >= MIN_NAME and base not in GENERIC:
        names.add(base)
    for word in re.split(r"[-._\s]+", base):
        if len(word) >= MIN_NAME and word.isalpha() and word not in GENERIC:
            names.add(word)
    return frozenset(names)


def short_names(models: Iterable[str]) -> dict[str, str]:
    """Each name to the one model it means. A name two models share means neither."""
    owners: dict[str, set[str]] = {}
    for model in dict.fromkeys(models):
        for name in names_for(model):
            owners.setdefault(name, set()).add(model)
    return {name: next(iter(found)) for name, found in owners.items() if len(found) == 1}


def opening_name(text: str, bot_username: str | None = None) -> str | None:
    """The word a message opens with, when it is followed by a comma or a colon.

    Lower case, or None for a message that does not open that way. A leading
    @mention of the bot is skipped, with any comma or colon after it, so
    "@gptbot opus, settle this" reads like "opus, settle this". Nothing here
    knows which words are names: see `named_model`.
    """
    rest = text.lstrip()
    if bot_username:
        handle = f"@{bot_username}"
        if rest[: len(handle)].casefold() == handle.casefold():
            after = rest[len(handle) :]
            if after[:1].isalnum() or after[:1] == "_":
                # A longer handle that merely starts with the bot's.
                return None
            rest = after.lstrip(" \t\n,:")
    match = _OPENING.match(rest)
    return match.group(1).casefold() if match is not None else None


def named_model(text: str, reachable: Iterable[str], bot_username: str | None = None) -> str | None:
    """The reachable model this message opens by naming, or None."""
    name = opening_name(text, bot_username)
    if name is None:
        return None
    return short_names(reachable).get(name)
