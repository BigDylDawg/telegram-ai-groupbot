"""Daily notes: what the model is asked, and what of its answer is kept (Phase 23).

Topics, never people. `/learn` was removed on 2026-10-06 for inferring things
about members, and these notes are not facts anyone asked to keep, so the
prompt asks for what was discussed and nothing about anyone, and the
transcript it reads names nobody either: each speaker is "Person 1",
"Person 2" in order of first appearance, the bot is "Bot". Names inside what
people said stay, which is why /forgetme and /optout delete a day's note
whoever spoke in it (db/notes.py), rather than trusting this prompt.

Pure: building the request and reading the answer. The job is
handlers/notes.py; storage is db/notes.py.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

from gptbot.chat.recall import own_words
from gptbot.chat.tokens import estimate_tokens
from gptbot.db.models import StoredMessage
from gptbot.db.recall import speaker_id

# Each message's share of the transcript, and the whole transcript's: a busy
# day is cut from its start, so the latest talk survives.
LINE_CHARS = 400
TRANSCRIPT_TOKENS = 8000

MAX_LINES = 8
MAX_LINE_CHARS = 200

# The note's output budget, whichever chain writes it: up to eight lines of 200
# characters is about 650 tokens, and the rest is room for reasoning. The
# chime check's own budget (CHECK_MAX_TOKENS) was sized for a few tokens of
# JSON, and the configured primary's is a whole reply's.
MAX_TOKENS = 2000

PROMPT = (
    "You write a short private note of what a group chat discussed on one day, so the "
    "topics can be found again later. You are given the day's messages; speakers are "
    "labelled Person 1, Person 2 and so on, and Bot is the assistant.\n\n"
    "Write three to eight lines, each starting with '- ', each one topic: what was "
    "discussed, decided, planned or recommended, with the specific words someone would "
    "search for later (names of games, places, products, events). Never name or describe "
    "any person, never say who said what, and never record anything personal about "
    "anyone: health, relationships, money, feelings, or where they are. Skip small talk. "
    "If nothing worth noting was discussed, reply with only: NONE"
)


@dataclass(frozen=True)
class Request:
    """The note's request, and how much of the day it covers."""

    messages: list[dict[str, str]]
    lines: int


def transcript(rows: Sequence[StoredMessage], *, left_out: set[int]) -> list[str]:
    """The day as anonymous lines, oldest first, without anyone in `left_out`."""
    labels: dict[int | None, str] = {}
    lines: list[str] = []
    # The bot's answer to someone left out goes with their message: it can
    # carry what they asked, as db/recall.search drops the whole exchange.
    answering_left_out = False
    for row in rows:
        if row.role == "assistant":
            if answering_left_out:
                answering_left_out = False
                continue
            who = "Bot"
        else:
            person = speaker_id(row.speaker)
            answering_left_out = person in left_out
            if answering_left_out:
                continue
            who = labels.setdefault(person, f"Person {len(labels) + 1}")
        text = " ".join(own_words(row).split())
        if text:
            lines.append(f"{who}: {text[:LINE_CHARS]}")
    return lines


def request_for(day: dt.date, lines: list[str]) -> Request:
    """The note's request, cut from the start of the day to fit."""
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        cost = estimate_tokens(line) + 1
        if used + cost > TRANSCRIPT_TOKENS:
            break
        kept.append(line)
        used += cost
    kept.reverse()
    body = f"Messages from {day:%A %d %B %Y}:\n\n" + "\n".join(kept)
    return Request(
        messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": body}],
        lines=len(kept),
    )


def read_note(answer: str, *, cut_short: bool = False) -> str | None:
    """The lines worth keeping from the model's answer, or None for nothing.

    Only '- ' lines, at most MAX_LINES, each clipped. NONE, or an answer with
    no such lines, keeps nothing. `cut_short` is an answer the model stopped
    for length: its last line is dropped unless a newline ended it, since a
    topic cut off mid-line would be kept, and searched, as if whole.
    """
    if answer.strip().upper().startswith("NONE"):
        return None
    if cut_short and not answer.endswith("\n"):
        answer = answer.rpartition("\n")[0]
    kept = [
        "- " + " ".join(line.strip()[2:].split())[:MAX_LINE_CHARS]
        for line in answer.splitlines()
        if line.strip().startswith("- ") and line.strip()[2:].strip()
    ]
    return "\n".join(kept[:MAX_LINES]) or None
