"""Receipts for recalled conversation: the marks a reply makes, and the links they become.

Phase 26, PROJECT_PLAN.md 5.17. Recall labels the exchanges it sends
(`chat/recall.block`) `[E1]`, `[E2]`, and asks the model to put a label after
a sentence that uses one. Those marks are the bot's, never the reply's: each
known `[En]` is taken out, outside code, before anything is shown or stored,
and the exchanges it named become a footer of links to the messages
themselves, in a supergroup, where a member can open one. A bare `[1]` is
never touched: web results are numbered that way, and the answer after a
search, which never sees the recall block, cites them so.

Pure, like chat/recall.py: no database, no network.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable
from dataclasses import dataclass

# "[E2]" or "[E2, E3]", with the spaces or tabs before it, which go with it.
_MARK = re.compile(r"[ \t]*\[([Ee]\d{1,3}(?:\s*,\s*[Ee]\d{1,3})*)\]")
# What may still become a mark at the end of a stream: hold it back.
_OPEN_MARK = re.compile(r"[ \t]*(?:\[(?:[Ee][\dEe,\s]*)?)?$")
# Longer than any mark the registry could know, so never held past this.
_MAX_HELD = 24
FENCE = "```"


@dataclass(frozen=True)
class Receipt:
    """One numbered exchange: the day it began, and its user message's Telegram ID."""

    number: int
    day: dt.date
    # None when the exchange has no user message with an ID: marked, never linked.
    message_id: int | None


def link_base(chat_id: int, chat_type: str) -> str | None:
    """Where a message in this chat can be linked, or None where it cannot.

    `t.me/c/<id>/<message>` opens a message for a member of a supergroup,
    whose ID is -100 then that number. A basic group or a direct chat has no
    message links.
    """
    text = str(chat_id)
    if chat_type != "supergroup" or not text.startswith("-100"):
        return None
    return f"https://t.me/c/{text.removeprefix('-100')}"


def in_code(before: str) -> bool:
    """Whether the text after `before` sits inside a code fence or inline code."""
    if before.count(FENCE) % 2:
        return True
    line = before.rsplit("\n", 1)[-1].replace(FENCE, "")
    return line.count("`") % 2 == 1


class Receipts:
    """This turn's numbered exchanges, and which of them the reply used."""

    def __init__(self, base: str | None = None) -> None:
        self._base = base
        self._known: dict[int, Receipt] = {}
        self._used: list[int] = []

    def add(self, receipts: Iterable[Receipt]) -> None:
        for receipt in receipts:
            self._known[receipt.number] = receipt

    @property
    def next_number(self) -> int:
        """Where the next block starts numbering, so a turn never repeats one."""
        return max(self._known, default=0) + 1

    @property
    def used(self) -> tuple[Receipt, ...]:
        return tuple(self._known[number] for number in self._used)

    def resolve(self, text: str, *, context: str = "") -> str:
        """`text` with every known mark taken out, outside code. `context` is what came before."""
        if not self._known:
            return text

        def replace(match: re.Match[str]) -> str:
            numbers = [int(part) for part in re.findall(r"\d+", match.group(1))]
            if not all(number in self._known for number in numbers):
                return match.group(0)
            if in_code(context + text[: match.start()]):
                return match.group(0)
            for number in numbers:
                if number not in self._used:
                    self._used.append(number)
            return ""

        return _MARK.sub(replace, text)

    def filter(self) -> MarkFilter:
        return MarkFilter(self)

    def footer(self) -> str:
        """ "Earlier: 3 Oct, 17 Oct", each a link, in source markdown. Never stored.

        Empty where the chat has no message links, or nothing used has an ID.
        """
        if self._base is None:
            return ""
        links: dict[str, str] = {}
        for receipt in self.used:
            if receipt.message_id is None:
                continue
            url = f"{self._base}/{receipt.message_id}"
            if url in links.values():
                continue
            label = f"{receipt.day.day} {receipt.day:%b}"
            if dt.datetime.now(tz=dt.UTC).date() - receipt.day > dt.timedelta(days=300):
                # From a chat's archive (Phase 51), which goes back years.
                label += f" {receipt.day.year}"
            while label in links:
                label += "."
            links[label] = url
        if not links:
            return ""
        return "\n\nEarlier: " + ", ".join(f"[{label}]({url})" for label, url in links.items())


class MarkFilter:
    """Marks out of a stream as it arrives, holding back a "[" until it is known.

    A mark can be split across fragments ("Lodge [" then "2]."), so the tail
    that could still become one waits for the next fragment, never longer
    than `_MAX_HELD` characters.
    """

    def __init__(self, receipts: Receipts) -> None:
        self._receipts = receipts
        self._held = ""
        self._seen = ""

    def feed(self, fragment: str) -> str:
        text = self._held + fragment
        tail = _OPEN_MARK.search(text)
        cut = tail.start() if tail is not None else len(text)
        if len(text) - cut > _MAX_HELD:
            cut = len(text)
        ready, self._held = text[:cut], text[cut:]
        return self._emit(ready)

    def flush(self) -> str:
        ready, self._held = self._held, ""
        return self._emit(ready)

    def _emit(self, ready: str) -> str:
        if not ready:
            return ""
        cleaned = self._receipts.resolve(ready, context=self._seen)
        self._seen += ready
        return cleaned
