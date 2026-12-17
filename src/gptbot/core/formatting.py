"""Sizing model output into messages Telegram will accept.

Splitting happens on the *source* text, before Markdown is converted to HTML.
Splitting the HTML instead would cut between an opening and closing tag and
produce two invalid messages, which Telegram rejects outright. Convert each
chunk separately and every chunk is balanced by construction.

See `core/markdown.py` for the conversion itself.
"""

from __future__ import annotations

import datetime as dt
import html
import re
from collections.abc import Callable, Collection, Iterable
from typing import Protocol
from urllib.parse import urlparse

from gptbot.llm.providers import claude_model_id

# Telegram's hard limit is 4096 characters per message. The margin leaves room
# for a continuation marker without a last-moment overflow.
TELEGRAM_MAX_MESSAGE = 4096
CHUNK_LIMIT = 3900

# escape() is the only unbounded-ratio transform `to_html` applies: a run of
# '&' turns into '&amp;', 5 source characters' worth for one. Every other
# rule (tags, fences) adds a roughly constant amount per match, not a
# multiplicative one. So below `limit // MAX_RENDER_EXPANSION` source
# characters, the rendered form cannot possibly reach `limit`, which is what
# lets a caller skip rendering while text is still far below the cap. This is
# an upper bound on growth only: rendering can also *shrink* text (a heading
# like "###### Title #####" is 18 source characters and becomes the 13
# character "<b>Title</b>"), so nothing here may assume rendering never
# shrinks below the source length. Verified 2026-09-22.
MAX_RENDER_EXPANSION = 5

# A searched answer can cite a dozen pages. Past a handful the footer crowds
# the answer it annotates, so only the first few distinct sources are shown.
MAX_SOURCES = 5
MAX_SOURCE_LABEL = 40


class Source(Protocol):
    """A page an answer drew on. Structural, so core imports nothing from llm."""

    @property
    def url(self) -> str: ...

    @property
    def title(self) -> str | None: ...


def source_label(source: Source) -> str:
    """A short name for a source, fit to be the text of a link.

    Gemini's grounding returns every page as a redirect through Google, with
    the site's own domain as the title, so a domain-shaped title wins: the
    URL's host would name Google on every source. Anything else, such as a
    full page title from another provider, gives way to the URL's host.
    """
    title = (source.title or "").strip()
    if title and " " not in title and "." in title and len(title) <= MAX_SOURCE_LABEL:
        label = title
    else:
        label = urlparse(source.url).hostname or ""
    label = label.removeprefix("www.")
    # The label sits inside [text](url), whose brackets have to stay balanced.
    return re.sub(r"[\[\]()]", "", label) or "source"


def sources_footer(sources: Iterable[Source], beside: Collection[str] = ()) -> str:
    """The sources line under a searched answer, in source-markdown form.

    Like model_tag it is appended before the split and converted with the
    rest, and like model_tag it is never stored: it is the bot's annotation,
    not something the model said. One link per distinct label, in the order
    the citations arrived. `beside` are the URLs already linked in the answer
    (core/beside.py), which are not listed again.
    """
    links = {label: url for label, url in footer_links(sources).items() if url not in beside}
    if not links:
        return ""
    return "\n\nSources: " + ", ".join(f"[{label}]({url})" for label, url in links.items())


def main_source(sources: Iterable[Source]) -> str | None:
    """The URL of the first link `sources_footer` shows, if a preview can be made of it.

    Phase 40e: a searched answer previews its main source, small. The first
    link the footer shows, exactly as it shows it, so the card and the
    footer's first link are the same page. None when there is no footer, or
    when that first link is not an http(s) URL with a host: nothing could be
    previewed, and falling to the second link would preview a page that is
    not the main one.
    """
    links = footer_links(sources)
    if not links:
        return None
    url = next(iter(links.values()))
    try:
        parsed = urlparse(url)
        host = parsed.hostname
    except ValueError:
        # A malformed bracketed host, say. The footer still shows it as text.
        return None
    if parsed.scheme not in ("http", "https") or not host:
        return None
    return url


def footer_links(sources: Iterable[Source]) -> dict[str, str]:
    """The footer's links, label to URL, in the order they are shown."""
    links: dict[str, str] = {}
    for source in sources:
        if any(char.isspace() for char in source.url):
            continue
        label = source_label(source)
        if label in links:
            continue
        # A literal parenthesis would end the markdown link early, and a dollar
        # sign could open a formula (chat/maths.py).
        links[label] = source.url.replace("(", "%28").replace(")", "%29").replace("$", "%24")
        if len(links) == MAX_SOURCES:
            break
    return links


def escape(text: str) -> str:
    """Escape text for Telegram's HTML parse mode.

    quote=False on purpose: Telegram's HTML subset does not require escaped
    quotes in text nodes, and escaping them makes ordinary prose unreadable.
    """
    return html.escape(text, quote=False)


# What Telegram accepts as a tg-time format (Bot API 9.5, "Date-time entity
# formatting"). Empty shows the visible text as written and offers the reader
# the moment in their own zone on a tap; any other value has the client draw
# the moment itself, in the reader's zone, in place of the text, which stays
# as the fallback for a client that cannot.
_TIME_FORMAT = re.compile(r"r|w?[dD]?[tT]?")
TIME_AS_WRITTEN = ""
# Weekday, long date, short time: the nearest to `chat/reminders.when`'s own.
TIME_LOCAL = "wDt"


def time_tag(at: dt.datetime, text: str, fmt: str = TIME_AS_WRITTEN) -> str:
    """`text` as HTML, marked as the moment `at` so each reader can see it in their own zone.

    For a time the bot writes itself, in a message already sent as HTML, and
    never inside model output (`to_html` would escape the tag). `text` is
    escaped here, so a caller passes it raw.

    Never raises: it runs inside the reminder and RSVP jobs, where an
    exception would stop the whole pass. A naive `at` is read as UTC, since
    every stored time is (SQLite hands them back naive, and `timestamp()`
    would otherwise read one in the host's zone), and a format outside the
    allowed grammar falls back to the text as written.
    """
    if at.tzinfo is None or at.utcoffset() is None:
        at = at.replace(tzinfo=dt.UTC)
    if _TIME_FORMAT.fullmatch(fmt) is None:
        fmt = TIME_AS_WRITTEN
    unix = int(at.timestamp())
    shape = f' format="{fmt}"' if fmt else ""
    return f'<tg-time unix="{unix}"{shape}>{escape(text)}</tg-time>'


def model_tag(model: str) -> str:
    """The footer naming what actually answered, in source-markdown form.

    Source, not HTML, because it is appended before the split and converted
    with everything else. Inline code because a model id is full of characters
    the emphasis rules would otherwise pick at, and no id contains a backtick.

    A Claude entry is shown by its model ID alone, without the `anthropic:`
    that routes it (the owner's choice, 2026-10-26): the prefix says which API
    was called, which nobody in a chat needs. OpenRouter IDs are shown whole.
    """
    return f"\n\nvia `{claude_model_id(model)}`"


def split_message(text: str, limit: int = CHUNK_LIMIT) -> list[str]:
    """Split text into sendable chunks, preferring natural boundaries.

    Paragraph breaks first, then line breaks, then sentence ends, then a hard
    cut. A hard cut is always available as a last resort, so this terminates
    on any input, including one long unbroken string.
    """
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    if not text:
        return []

    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        window = remaining[:limit]
        split_at = _best_split(window)
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()

    if remaining:
        chunks.append(remaining)
    return chunks


def _best_split(window: str) -> int:
    """The nicest place to break `window`, as an index.

    Only accepts a boundary past the halfway mark: breaking a 3900 character
    chunk at character 40 because that is where the first paragraph ended
    produces a stream of tiny messages.
    """
    limit = _fence_safe_limit(window)
    minimum = limit // 2

    for separator in ("\n\n", "\n", ". ", " "):
        found = window.rfind(separator, 0, limit)
        if found > minimum:
            return found + len(separator)
    return limit


def _fence_safe_limit(window: str) -> int:
    """How far into `window` we may cut without landing inside a code fence.

    An odd number of ``` markers means the window ends inside an open block.
    Cutting there would split the fence across two messages, and neither half
    would render as code. Backing up to just before the opening fence keeps the
    whole block together in the next chunk.
    """
    positions = [m.start() for m in re.finditer(r"```", window)]
    if len(positions) % 2 == 0:
        return len(window)

    opening = positions[-1]
    # Only back up if doing so still leaves a usable chunk. A fence starting at
    # the very beginning is longer than one message, and must be cut anyway.
    return opening if opening > len(window) // 4 else len(window)


def split_for_render(
    text: str,
    render: Callable[[str], str],
    limit: int = TELEGRAM_MAX_MESSAGE,
) -> list[tuple[str, str]]:
    """Split `text` so every chunk's *rendered* form fits `limit`.

    `split_message` only bounds the source length, and conversion can grow
    text past that: escaping alone can turn one '&' into '&amp;', a 5x
    blowup. Measured 2026-09-22: a 3900 character source chunk heavy in
    '<', '&', '>' rendered to 5625 characters, over Telegram's 4096 cap
    (`TELEGRAM_MAX_MESSAGE`), and a fenced block with the same characters
    rendered to 5886. This module does not import `markdown.py` (the
    dependency runs the other way), so the caller passes its own `to_html`
    in as `render`.

    Renders candidate chunks to verify them, so it costs more than
    `split_message`. Call it once per final answer; `core/streaming.py`
    guards its own, much more frequent, calls with a cheap length precheck
    first.

    Returns (source, rendered) pairs rather than just the rendered text, so
    a caller that needs to fall back to plain text on a rejected send still
    has the un-rendered source for that chunk at hand.
    """
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    if not text:
        return []

    chunks: list[tuple[str, str]] = []
    remaining = text
    while remaining:
        cut = _render_safe_cut(remaining, render, limit)
        if cut >= len(remaining):
            source_chunk, remaining = remaining, ""
        else:
            source_chunk = remaining[:cut].rstrip()
            remaining = remaining[cut:].lstrip()
        chunks.append((source_chunk, render(source_chunk)))
    return chunks


def _render_safe_cut(remaining: str, render: Callable[[str], str], limit: int) -> int:
    """Where to cut `remaining` so its rendered form fits `limit`.

    A proportional guess from the source length is not reliable (escaping
    can grow one character 5x), so this binary searches the largest prefix
    whose rendered form fits, then backs off to the nearest natural
    boundary within that budget using the same rule `_best_split` applies,
    re-checking because a boundary is not guaranteed to render no longer
    than the raw prefix it was cut from.
    """
    if len(render(remaining)) <= limit:
        return len(remaining)

    lo, hi = 1, len(remaining)
    fits = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if len(render(remaining[:mid])) <= limit:
            fits = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if fits == 0:
        # Not even one character's rendered form fits: `limit` is smaller
        # than escape() can ever produce (5 characters, for '&'). Forward
        # progress matters more than honouring a limit this degenerate.
        return 1

    window = remaining[:fits]
    boundary = _best_split(window)
    candidate = remaining[:boundary]
    if boundary > 0 and len(render(candidate)) <= limit:
        return boundary
    return fits
