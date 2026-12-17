"""search_history: the model asks to search the chat's older messages, and the bot does.

Phase 22, PROJECT_PLAN.md 5.13, the owner's choice on 2026-11-24. Recall on
every turn searches the question's own words, so "that thing last month" found
nothing. Offered beside web_search and generate_image, the model writes the
query and the period itself. Probed the same day on gemini-4-carbon
(scripts/probe.py::check_history_tool), two runs each: it called this only
for "what did we decide about the kite war last month?", with
from_date 2026-10-01 and to_date 2026-10-31, and never on banter, a news
question (web_search) or a question the history it was sent already answered.

This is the one place the model is told that anything is kept, knowingly
breaking the 2026-09-23 rule by the owner's choice. The description names no
command.

The search itself is the bot's (handlers/chat.py), handed to the chain as a
`HistorySearch`; this module only describes the function and reads a call.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from gptbot.chat.defuse import defuse
from gptbot.llm.search import ToolCall

HISTORY_TOOL_NAME = "search_history"

# Byte-stable: it rides at the front of every request offering it, after
# web_search and generate_image, so rewording it misses the cache once.
HISTORY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": HISTORY_TOOL_NAME,
        "description": (
            "Search earlier messages in this chat, older than the conversation you can see. "
            "Use only when someone refers to something said before that you do not have, or asks "
            "what a person is like or has said. Returns matching messages with their dates."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Words likely to appear in those messages: a topic, or a name that was "
                        "mentioned. Empty for everything a person said."
                    ),
                },
                "person": {
                    "type": "string",
                    "description": (
                        "Optional: only messages this person wrote, by name, @handle or ID. Use it "
                        "when asked about a person."
                    ),
                },
                "from_date": {
                    "type": "string",
                    "description": "Optional earliest date, YYYY-MM-DD.",
                },
                "to_date": {"type": "string", "description": "Optional latest date, YYYY-MM-DD."},
            },
            "required": ["query"],
        },
    },
}

MAX_QUERY_CHARS = 200
MAX_PERSON_CHARS = 80


@dataclass(frozen=True)
class HistoryRequest:
    """What the model asked to search for: words, a period, or both."""

    query: str
    since: dt.date | None = None
    until: dt.date | None = None
    # Whose messages, as the model named them: a name, an @handle or an ID.
    person: str | None = None

    def described(self) -> str:
        """The request in words, for the note the answer is asked with."""
        period = ""
        if self.since and self.until:
            period = f" from {self.since:%d %b %Y} to {self.until:%d %b %Y}"
        elif self.since:
            period = f" since {self.since:%d %b %Y}"
        elif self.until:
            period = f" up to {self.until:%d %b %Y}"
        about = f'"{self.query}"' if self.query else "messages"
        return f"{about}{f' from {self.person}' if self.person else ''}{period}"


# Runs the search for one request: the found block, or None when nothing
# matched. Never raises; built per turn by the handler, which knows the chat
# and where its window starts.
HistorySearch = Callable[[HistoryRequest], Awaitable[str | None]]


def _date(value: object) -> dt.date | None:
    if not isinstance(value, str):
        return None
    try:
        return dt.date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def history_request(calls: Sequence[ToolCall]) -> HistoryRequest | None:
    """The first search_history call's request, or None if there is none usable.

    Arguments that do not parse leave nothing to search: unlike web_search, the
    user's turn is never the fallback, since what they said is already in the
    window and searching it again would find the conversation itself.
    """
    call = next((c for c in calls if c.name == HISTORY_TOOL_NAME), None)
    if call is None:
        return None
    try:
        parsed = json.loads(call.arguments) if call.arguments else {}
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    raw = parsed.get("query")
    query = " ".join(raw.split())[:MAX_QUERY_CHARS] if isinstance(raw, str) else ""
    since, until = _date(parsed.get("from_date")), _date(parsed.get("to_date"))
    if since and until and since > until:
        since, until = until, since
    named = parsed.get("person")
    person = " ".join(str(named).split())[:MAX_PERSON_CHARS] if isinstance(named, str | int) else ""
    if not query and not person and since is None and until is None:
        return None
    # Written by the model from what people said, and read back on a bracketed
    # note, so it may not carry one of its own.
    return HistoryRequest(query=query, since=since, until=until, person=defuse(person) or None)


# The same function where a Claude entry can also search what the chat keeps for
# good (Phase 51). Its counts come from code, so it is told to ask for them
# rather than work them out from what it reads. Anyone else is offered the one
# above, whose bytes never change with this.
HISTORY_TOOL_WHOLE: dict[str, Any] = {
    "type": "function",
    "function": HISTORY_TOOL["function"]
    | {
        "description": (
            "Search this chat's earlier messages, as far back as they go, for what came before "
            "the conversation you can see. Use it when someone refers to something said before "
            "that you do not have, asks what a person is like or has said, wants a look back at "
            "a month or a year, or asks for a number: who says a word most, how often, who "
            "talks most, the longest someone went quiet. The results come with exact counts by "
            "person and by year, so take numbers from there and never from earlier replies or "
            "your own reading. They also give the first and last time of all, so for when someone "
            "or something first came up, search once with no dates. Give dates only when "
            "someone names a time. To count a word or a phrase, search for just that. For a look "
            "back, leave query empty and give the dates. For everything everyone wrote, set "
            "from_date to 2010-01-01. Returns messages with their dates."
        )
    },
}


def found_block(request: HistoryRequest, found: str) -> str:
    """The note the answer is asked with: what was searched, then the find."""
    return (
        f"[You searched earlier messages in this chat for {request.described()}. Answer the "
        "message from these and the conversation, and do not ask to search again.]\n"
        f"{found}"
    )


# The find, when only a search Claude alone may see the results of had one.
NOTHING_NEWER = "(Nothing more recent matched.)"


def nothing_block(request: HistoryRequest) -> str:
    return (
        f"[You searched earlier messages in this chat for {request.described()} and nothing "
        "matched. Say you do not have it rather than guessing.]"
    )
