"""Whether a message asks for its answer to be thought through (Phase 48).

PROJECT_PLAN.md 5.35, LLM_THINK_HARD_EFFORT. "think hard" counts where it is
said to the bot: opening the message (after the bot's @mention and a model
asked for by name, llm/names.py) or closing it. Said in passing, or of somebody
("you made me think hard"), it is only words, and the message is always stored
and sent as written. A wrong guess costs one slower, dearer reply.
"""

from __future__ import annotations

import re

_ASK = r"think\s+(?:(?:really|very|extra|super)\s+)*hard(?:er)?\b"
_OPENING = re.compile(
    r"\s*(?:@\w+[\s,:]*)?"
    r"(?:[^\W\d_][\w.\-]*\s*[,:]\s*)?"
    r"(?:(?:please|pls|ok|okay|and)\s+)*"
    rf"{_ASK}(?=\s*(?:$|[^\w\s])|\s*\n|\s+(?:about|on|before|and|then|through|over|please|pls)\b)",
    re.IGNORECASE,
)
_CLOSING = re.compile(
    rf"(?P<before>[\w\'\u2019]+\s+)?\b{_ASK}"
    r"(?:\s+(?:about|on)\s+(?:it|this|that|these|those))?"
    # The bot's own mention may come last, which is how some groups address it.
    r"(?:\s+(?:please|pls))?(?:[^\w@]|@\w*)*$",
    re.IGNORECASE,
)
# What the bot adds under a question it stores: a reminder set, a picture drawn.
_NOTES = re.compile(r"(?:\n\n\[[^\n]*\])+\s*$")
# Right before a closing "think hard", these tell of thinking, or ask for less.
_TOLD = re.compile(
    r"i|you|we|they|he|she|it|who|people|everyone|to|me|us|him|them|must|should|could|would|"
    r"will|can|can'?t|cannot|couldn'?t|didn'?t|doesn'?t|don'?t|won'?t|never|not|no|really|always"
)


def asks_to_think_hard(text: str) -> bool:
    text = _NOTES.sub("", text)
    if _OPENING.match(text):
        return True
    closing = _CLOSING.search(text)
    if closing is None:
        return False
    before = (closing["before"] or "").strip().casefold().replace("\u2019", "'")
    return _TOLD.fullmatch(before) is None
