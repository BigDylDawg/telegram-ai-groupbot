"""Sources as small links beside the claims they support (Phase 50).

PROJECT_PLAN.md 5.37, SOURCES_BESIDE. Claude says which page each passage of a
searched reply came from, and says it before the passage's words, so the link
can go in as the reply streams. Links are the bot's own: they are shown, never
stored, and built only from what the search tool returned.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from gptbot.core.formatting import Source, footer_links

# A passage drawn from more pages than this names the first; the rest stay in
# the footer.
MAX_PER_PASSAGE = 2
# How much uncited text is held to see whether the next passage has the same
# source, in which case one link after both is enough.
MAX_HELD = 160
_TAIL = re.compile(r"[\s.,;:!?]*\Z")
_FENCE = "```"


class SourceLinks:
    """Puts each passage's source after it, in a reply arriving in fragments.

    `feed` returns the text to show now, in order, each piece with whether it
    is a link of the bot's. Passages in a row with the same source get one
    link, after the last, unless a line ends between them. A link goes before
    the closing punctuation, as a person would write it.
    """

    def __init__(self) -> None:
        self._links: tuple[tuple[str, str], ...] = ()
        self._held = ""
        self._seen = ""
        self.shown: set[str] = set()

    def feed(self, text: str, sources: Sequence[Source] = ()) -> list[tuple[str, bool]]:
        links = tuple(footer_links(sources).items())[:MAX_PER_PASSAGE]
        if not links:
            if not self._links:
                return self._own(text)
            self._held += text
            if "\n" in self._held or len(self._held) > MAX_HELD:
                return self.flush()
            return []
        out: list[tuple[str, bool]] = []
        if self._links and links != self._links:
            out += self.flush()
        text, self._held = self._held + text, ""
        self._links = links
        tail = _TAIL.search(text)
        cut = tail.start() if tail is not None else len(text)
        out += self._own(text[:cut])
        self._held = text[cut:]
        if "\n" in self._held:
            out += self.flush()
        return out

    def flush(self) -> list[tuple[str, bool]]:
        """The link that was waiting, if any, and the text held behind it."""
        links, self._links = self._links, ()
        held, self._held = self._held, ""
        out: list[tuple[str, bool]] = []
        if links and not self._in_code():
            self.shown.update(url for _, url in links)
            beside = ", ".join(f"[{label}]({url})" for label, url in links)
            out.append((f" ({beside})", True))
        return out + self._own(held)

    def _own(self, text: str) -> list[tuple[str, bool]]:
        self._seen += text
        return [(text, False)] if text else []

    def _in_code(self) -> bool:
        """Where a link would be shown as its own source."""
        line = self._seen.rpartition("\n")[2]
        return self._seen.count(_FENCE) % 2 == 1 or line.count("`") % 2 == 1


def without_links(text: str, links: Sequence[tuple[int, int]]) -> str:
    """`text` with the spans in `links` taken out: the reply as the model wrote it."""
    kept, at = [], 0
    for start, end in links:
        if start >= len(text):
            break
        kept.append(text[at:start])
        at = end
    return "".join([*kept, text[at:]])
