"""read_changelog: the model asks what changed in the bot, and is handed the changelog.

Phase 36, the owner's choice on 2026-11-30. A function rather than text in the
system prompt: the changelog would ride every turn, go cold with every
release, and put command names in front of the model on turns about nothing
of the kind, which is how it came to advertise /remember until 2026-09-23.
Offered, it is read only when someone asks what is new, or since when the bot
can do something.

Knowingly a third exception to "the model is never told how anything is
stored" (the owner's choice, after being told the rule): the changelog itself
names commands, /remember and /forgetme among them. This module's own
description and note name none.

The text is the handler's (chat/changelog.py::model_text), handed to the chain
as a `ChangelogReader`; this module only describes the function, reads a call
and words the note.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from gptbot.llm.search import ToolCall

CHANGELOG_TOOL_NAME = "read_changelog"

# Byte-stable: it rides at the front of every request offering it, after
# search_history and before set_reminder, so rewording it misses the cache once.
# One optional parameter rather than none: an object schema with no properties
# is not something every provider has been seen to take.
CHANGELOG_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": CHANGELOG_TOOL_NAME,
        "description": (
            "Read the list of changes made to you, this bot: new features and fixes, newest "
            "first, each release named by the date it shipped. Use only when someone asks what "
            "is new or has changed about you, or since when you can do something. Not for "
            "anything else."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": (
                        "What they asked about in a few words, such as a feature. Empty for "
                        "everything recent."
                    ),
                }
            },
        },
    },
}

MAX_TOPIC_CHARS = 200

# The changelog for one topic: its newest releases, and older lines matching
# the topic. Never raises. A plain function, since the file is read once.
ChangelogReader = Callable[[str], str]


def changelog_topic(calls: Sequence[ToolCall]) -> str | None:
    """The first read_changelog call's topic, "" when it gave none, or None with no call.

    Unlike a search, a call with nothing usable in it is still answered: the
    newest releases are what "what's new?" wants anyway.
    """
    call = next((c for c in calls if c.name == CHANGELOG_TOOL_NAME), None)
    if call is None:
        return None
    try:
        parsed = json.loads(call.arguments) if call.arguments else {}
    except ValueError:
        return ""
    raw = parsed.get("topic") if isinstance(parsed, dict) else None
    return " ".join(raw.split())[:MAX_TOPIC_CHARS] if isinstance(raw, str) else ""


def read_block(text: str) -> str:
    """The note the answer is asked with: how to use the changes, then the changes."""
    return (
        "[What changed in you, the bot, newest first. Answer the message from this in your "
        "own words, only as much as was asked, and do not ask to read it again. A command "
        "it names is real, and worth naming where it answers the question.]\n"
        f"{text}"
    )


def unread_block() -> str:
    """The note when the changelog could not be read, which the answer says plainly."""
    return (
        "[What changed in you could not be read just now. Say you cannot check, rather "
        "than guessing what is new.]"
    )
