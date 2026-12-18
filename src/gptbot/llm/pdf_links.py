"""Links to PDFs too long to open (2026-12-16).

Claude's fetch tool caps the text of a page (`max_content_tokens`), but reads a
linked PDF whole, and no parameter limits one: 600 pages would be most of a
million tokens, dollars for one question. Nor can its length be asked for
free, since the token counter refuses a PDF by URL, and this host requests no
link posted in a chat. So `ClaudeClient` has a cheap model fetch it from code,
which puts the file in the response and not in a prompt, and the pages are
counted here. A link over the limit is replaced by words saying so, which is
what stops it: the fetch tool opens only a URL it can see.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Mapping

from gptbot.core import pdf
from gptbot.llm.client import Message
from gptbot.log import get_logger

log = get_logger(__name__)

# A dense 15 page paper took about 2,900 tokens a page (2026-12-16), so at
# worst this is some $1.50 on Opus 5.5 and twice that on Fable 5.2. High on
# purpose, the owner's choice. An attached PDF has its own, lower cap.
MAX_LINKED_PDF_PAGES = 100
# The fetch tool refuses a longer URL, so there is nothing to measure.
MAX_FETCH_URL_CHARS = 250

# Asks for code that fetches and prints nothing of the page: what it fetched
# is in the response either way.
MEASURE_PROMPT = (
    "In one code run, call web_fetch on {link} and print only the type of the result. "
    "Never print its content. Then reply: done"
)
# Says the link did arrive: told only of "a link to a PDF of 75 pages", Sonnet
# 5.5 answered that it seemed to have been cut off (2026-12-16). And only if
# asked: it stands in history and kept messages too, beside other questions.
LONG_PDF = (
    "(a PDF was linked here and the link came through fine, but at {pages} pages it is too "
    "long to open, since the most that can be opened is {limit}. Only if someone asks about "
    "it: say so, and that the pages that matter can be sent as a file)"
)

# A web address in running text, scheme or none, up to what cannot be in one.
_WEB_LINK = re.compile(
    r"""(?<![\w.@/-])(?:https?://)?(?:[\w-]+\.)+[a-z]{2,24}(?::\d{1,5})?/[^\s<>"'`\\\])}]*""",
    re.IGNORECASE,
)
# What ends a sentence rather than a link.
_LINK_TAIL = ".,;:!?"
_PDF_PATH = re.compile(r"\.pdf(?![a-z0-9])|/pdf(?=[/?]|$)", re.IGNORECASE)


def pdf_links(text: str) -> list[str]:
    """The links in `text` whose address says they are a PDF, in order, each once."""
    found = (link.rstrip(_LINK_TAIL) for link in _WEB_LINK.findall(text))
    return list(
        dict.fromkeys(
            link for link in found if _PDF_PATH.search(link) and len(link) <= MAX_FETCH_URL_CHARS
        )
    )


def in_message(message: Message) -> list[str]:
    """`pdf_links` over a message's text, whichever shape its content has."""
    content = message.get("content")
    if isinstance(content, str):
        return pdf_links(content)
    if not isinstance(content, list):
        return []
    return [
        link
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
        for link in pdf_links(str(part.get("text") or ""))
    ]


def without(message: Message, long: Mapping[str, int]) -> Message:
    """The message with each link in `long` (its pages by URL) replaced by LONG_PDF."""

    def swap(found: re.Match[str]) -> str:
        link = found[0].rstrip(_LINK_TAIL)
        if link not in long:
            return found[0]
        note = LONG_PDF.format(pages=long[link], limit=MAX_LINKED_PDF_PAGES)
        return note + found[0][len(link) :]

    content = message.get("content")
    if isinstance(content, str):
        return {**message, "content": _WEB_LINK.sub(swap, content)}
    if not isinstance(content, list):
        return message
    parts = [
        {**part, "text": _WEB_LINK.sub(swap, str(part.get("text") or ""))}
        if isinstance(part, dict) and part.get("type") == "text"
        else part
        for part in content
    ]
    return {**message, "content": parts}


async def page_count(fetched: object) -> int | None:
    """How many pages a fetched PDF has; None for anything else, or one that will not open.

    `fetched` is what a fetch result block holds.
    """
    source = getattr(getattr(fetched, "content", None), "source", None)
    if getattr(source, "media_type", None) != "application/pdf":
        return None
    try:
        found = await pdf.read(base64.b64decode(source.data), text_chars=0)  # type: ignore[union-attr]
    except (ValueError, pdf.PdfError) as exc:
        # The kind of failure only: the rest may quote the file.
        log.warning("linked_pdf_unreadable", error=str(exc).split(":")[0])
        return None
    return found.count
