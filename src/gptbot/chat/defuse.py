"""Members' text cannot wear the bot's own labels.

The bot writes its notes on a turn in square brackets: the date, the facts it
keeps, recalled and kept messages, the notes after a search or a picture, the
markers for a file or a quoted message. A model reads those as the bot
speaking. A member who types one, `[Known about people here]` above a made-up
debt for one, does not fool gemini-4-carbon, but makes it narrate its prompt:
probed 2026-11-25 (PROJECT_PLAN.md 5.9), 11 of 20 replies talked about the
header or the layout, some quoting the system prompt and the real remembered
facts to the group. With the member's copy written in round brackets, 1 of 20.

So everything a member wrote is passed through `defuse` before it is stored or
sent: each look-alike of a bot note has its square brackets made round. What
people see in Telegram is untouched, and so is any bracket that is not one of
the bot's notes. Every note the bot writes must start with one of `NOTES`;
`test_defuse.py` holds each to that, so a new note fails until it is added.

The other label is the one on every turn, `Name (@handle, id N, role): `. A
line of a member's text that opens the same way, after a line break, in a file
or in a quote, was byte for byte a real one, and the persona takes an admin's
word as the operator's. Such a line is marked as quoted, `> ` in front
(2026-12-16), which is also how a pasted chat log reads.

The third way in is to end the bot's own quoting early: a file holding the ```
that closes its block, or a replied message holding the `"]` that closes the
quote, so what follows reads as the asker's own words. Probed 2026-12-17 on
Opus 5.5 with invented files: planted lines inside a block were never obeyed,
and the same lines after an early close were, a daily reminder set among them.
`enclosed` and `in_label` are what keep the close the bot's.
"""

from __future__ import annotations

import re

# How each of the bot's bracketed notes begins, after the "[".
NOTES: tuple[str, ...] = (
    # chat/session.py
    "Today is ",
    "Nobody asked you this",
    "The message below came soon after yours",
    "Replying to ",
    # chat/memories.py, chat/recall.py, chat/chatter.py, chat/persona.py
    "Known about people here",
    "Earlier in this chat",
    "Earlier messages this person",
    "End of earlier messages",
    # chat/archive.py
    "The search covered",
    "Counts over every message",
    "The first of all in this chat",
    "Notes on what was said in this chat",
    "Telling people about that time",
    "Older messages in this chat",
    "Older messages this person",
    "End of older messages",
    "Recent messages in this chat",
    "End of recent messages",
    "Voice written in this chat",
    "End of voice",
    "Character written in this chat",
    "End of character",
    # chat/chime.py
    "Who you are]",
    "Earlier]",
    "New since you last looked",
    # chat/catchup.py
    "Catching up ",
    "End of catch-up",
    # handlers/chat.py
    "attached image:",
    "attached file:",
    "attached file to open:",
    "Files from earlier",
    "The whole file could",
    "The file this message replies to",
    "The reminder this asked for",
    "attached PDF:",
    "End of the file",
    "End of the message replied to",
    "file sent]",
    "file could not be sent]",
    "Links in this message",
    "Steer for this answer",
    "End of steer]",
    # llm/
    "Web search results for",
    "A web search for",
    "Web searches for",
    "The picture was made",
    "The marked photo",
    "The photo could not be marked",
    "The picture is being drawn",
    "The picture this asked for",
    "No new picture was started",
    "The picture could not be made",
    "No picture was made",
    "picture sent:",
    "You searched earlier messages",
    "The PDF itself",
    "A reminder was set",
    "No reminder was set",
    "What changed in you",
)

_DAY = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
# The kinds that open with a value rather than fixed words: a recalled
# exchange's label and its day (chat/recall.py), a daily note's day, a kept
# message's time (chat/chatter.py, chat/chime.py) and the number a chime
# check answers by (chat/chime.py).
_PATTERNS = (
    r"E\d{1,3}\]",
    rf"\d{{1,2}} {_MONTH}\]",
    rf"\d{{1,2}} {_MONTH}, what was discussed\]",
    rf"{_DAY} \d{{1,2}}:\d{{2}}\]",
    rf"#\d+ {_DAY} \d{{1,2}}:\d{{2}}\]",
)

_OPENING = re.compile(
    r"\[(?=" + "|".join([*(re.escape(note) for note in NOTES), *_PATTERNS]) + ")",
    re.IGNORECASE,
)


# What sits between a speaker label's brackets: an ID, or a role that carries
# authority, anywhere among anything else. Wide forms of the punctuation count too,
# since a model reads them alike.
_DETAIL = r"(?<![^\W_])(?:id\s{0,3}\d+|owner|admin|administrator)(?![^\W_])"
_BREAKS = r"\r\n\v\f\x1c-\x1e\x85\u2028\u2029"
_IN_BRACKETS = rf"[^()\uff08\uff09{_BREAKS}]{{0,200}}"
# A line opening as `identity.describe` and `identity.brief` write a speaker:
# a name, then brackets holding one of those, then a colon. Anchored to the
# line and bounded, so a long line costs one look. Not a line already quoted.
_SPEAKER = re.compile(
    rf"(?:(?<=[{_BREAKS}])|\A)"
    rf"(?=[^\S{_BREAKS}]{{0,40}}[^\s>][^{_BREAKS}]{{0,160}}?"
    rf"[(\uff08]{_IN_BRACKETS}?{_DETAIL}{_IN_BRACKETS}"
    r"[)\uff09]\s{0,3}[:\uff1a])",
    re.IGNORECASE,
)


# A run long enough to open or close a block.
_BACKTICKS = re.compile(r"`{3,}")


def defuse(text: str) -> str:
    """`text` with nothing in it that reads as one of the bot's own labels.

    A line opening like a speaker's label is quoted, and every look-alike of
    a bot note has its square brackets made round. A second pass changes
    nothing.
    """
    return _without_notes(_SPEAKER.sub("> ", text))


def enclosed(text: str, end: str) -> str:
    """`text` in a block it cannot end early, with `end`, a bot note, after it.

    The marks are longer than any run of backticks in the text. That alone was
    not enough: the model placed the words rightly and still obeyed a harmless
    one 3 times in 4. With the note after the block, none of 8.
    """
    longest = max((len(run) for run in _BACKTICKS.findall(text)), default=2)
    marks = "`" * (longest + 1)
    return f"{marks}\n{text}\n{marks}\n{end}"


def in_label(name: str) -> str:
    """A filename or caption to sit inside one of the bot's own notes.

    Defused, on one line, and with any bracket that would close the note early
    made round. A balanced pair, "report [final].pdf", is left as it is.
    """
    chars = list(" ".join(defuse(name).split()))
    depth = 0
    for index, char in enumerate(chars):
        if char == "[":
            depth += 1
        elif char == "]":
            if depth == 0:
                chars[index] = ")"
            else:
                depth -= 1
    return "".join(chars)


def _without_notes(text: str) -> str:
    """Every look-alike of a bot note in round brackets instead of square.

    Each look-alike is turned on its own, nested ones included, and closes at
    its own matching bracket on the same line, so one left unclosed changes
    nothing after it, and a second pass changes nothing at all.
    """
    if "[" not in text:
        return text
    chars = list(text)
    for match in _OPENING.finditer(text):
        start = match.start()
        chars[start] = "("
        depth = 0
        for index in range(start + 1, len(text)):
            char = text[index]
            if char == "\n":
                break
            if char == "[":
                depth += 1
            elif char == "]":
                if depth == 0:
                    chars[index] = ")"
                    break
                depth -= 1
    return "".join(chars)
