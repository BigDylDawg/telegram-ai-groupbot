"""Markdown from a model into the HTML subset Telegram accepts.

Telegram rejects a message whose HTML does not parse, with a 400 and nothing
delivered, so this has one absolute requirement: whatever comes in, valid HTML
comes out. Model output is untrusted text and routinely contains unbalanced
markers, stray angle brackets, and code fences that never close.

Two rules make that achievable:

1. Escape first, then insert tags. Everything is escaped up front, so any
   angle bracket in the source can only ever appear as text.
2. Only ever emit balanced pairs. Every construct is matched by a regex that
   requires both delimiters, so an unclosed marker is simply left as literal
   text rather than opening a tag that never closes.

Streaming makes the second rule load bearing. A partial answer is rendered
repeatedly as it grows, and half of it is always mid-construct.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable

from gptbot.core.formatting import TELEGRAM_MAX_MESSAGE, escape

# Telegram's HTML subset: b, i, u, s, code, pre, a, blockquote, tg-spoiler.
# Anything else is rejected, so headings become bold rather than <h1>.

_FENCE = re.compile(r"```([\w+-]*)\n?(.*?)```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`\n]+?)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_BOLD_ALT = re.compile(r"__(.+?)__", re.DOTALL)
# Italic must not eat the middle of a bold run, so it requires a non-asterisk
# on each side of the delimiters.
_ITALIC = re.compile(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)")
_ITALIC_ALT = re.compile(r"(?<![\w_])_(?!\s)([^_\n]+?)(?<!\s)_(?![\w_])")
_STRIKE = re.compile(r"~~(.+?)~~", re.DOTALL)
_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_BULLET = re.compile(r"^(\s*)[-*+]\s+", re.MULTILINE)
_BLOCKQUOTE = re.compile(r"^\s{0,3}>\s?(.*)$", re.MULTILINE)

# Placeholder for extracted code, so its contents are never treated as markup.
# Uses characters that cannot survive escaping, so model output cannot forge one.
_SLOT = "\x00SLOT{}\x00"
_SLOT_RE = re.compile(r"\x00SLOT(\d+)\x00")

# Recognises only the plain, attribute-free tags a guarded substitution below
# can ever see in `working` at the point it runs: escaping has already turned
# every source '<' and '>' into an entity, code and links are lifted into
# opaque slots before any of these rules run, so the only literal '<...>' left
# is a tag one of *these* rules inserted earlier in the same pass.
_TAG_RE = re.compile(r"</?([a-z]+)>")


def _tags_balanced(text: str) -> bool:
    """Whether the tags in `text` are all properly nested, in isolation.

    A span that is balanced on its own has no net effect on whatever tag is
    open around it: the nesting depth entering the span equals the depth
    leaving it. That is exactly what makes it safe to wrap: swapping a
    net-neutral span for another net-neutral span (open tag, the same
    content, close tag) cannot change whether anything *outside* the span is
    balanced, so wrapping only an already-balanced capture can never produce
    a tag that opens in one construct and closes in another.
    """
    stack: list[str] = []
    for match in _TAG_RE.finditer(text):
        tag = match.group(1)
        if match.group(0)[1] == "/":
            if not stack or stack[-1] != tag:
                return False
            stack.pop()
        else:
            stack.append(tag)
    return not stack


def _wrap(open_tag: str, close_tag: str) -> Callable[[re.Match[str]], str]:
    """Build a `re.sub` replacement that wraps a match only when it is safe.

    Applying the emphasis rules one after another over text that may already
    contain tags is how a later rule opens inside an earlier tag and closes
    outside it. Measured 2026-09-22: `to_html("**a *b** c*")` returned
    `<b>a <i>b</b> c</i>`, which Telegram rejects outright ("can't parse
    entities"). Refusing to wrap a capture whose own tags do not balance
    leaves the delimiters as literal text instead, the same as any other
    unclosed marker.
    """

    def replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        if not _tags_balanced(inner):
            return match.group(0)
        return f"{open_tag}{inner}{close_tag}"

    return replace


def to_html(text: str) -> str:
    """Convert Markdown-ish model output into Telegram-safe HTML.

    Never raises, and never returns unbalanced markup.
    """
    if not text:
        return ""
    working, slots = _convert(text)
    return _restore(working, slots)


def _restore(working: str, slots: list[str]) -> str:
    """Put the lifted code and links back where their placeholders stand."""
    return _SLOT_RE.sub(lambda m: slots[int(m.group(1))], working)


def _convert(text: str) -> tuple[str, list[str]]:
    """Every rule applied, with code and links still lifted out as slots.

    Split from `to_html` so a fold (`fold_html`) can look for its boundary
    in prose alone: a blank line inside a code block is in a slot here, so it
    can never be mistaken for a paragraph break.
    """
    slots: list[str] = []

    def stash(html: str) -> str:
        slots.append(html)
        return _SLOT.format(len(slots) - 1)

    # Code first: nothing inside a code block is markup, so it is lifted out
    # before any other rule can see it.
    def fence(match: re.Match[str]) -> str:
        language, body = match.group(1), match.group(2)
        body = body.rstrip("\n")
        if language:
            return stash(
                f'<pre><code class="language-{escape(language)}">{escape(body)}</code></pre>'
            )
        return stash(f"<pre>{escape(body)}</pre>")

    working = _FENCE.sub(fence, text)
    working = _INLINE_CODE.sub(lambda m: stash(f"<code>{escape(m.group(1))}</code>"), working)

    # Everything remaining is prose, so escape it before inserting any tag.
    working = escape(working)

    # Links carry an attribute, so they go in before the inline emphasis rules.
    working = _LINK.sub(
        lambda m: stash(f'<a href="{escape_attr(m.group(2))}">{m.group(1)}</a>'), working
    )

    working = _HEADING.sub(_wrap("<b>", "</b>"), working)
    working = _BOLD.sub(_wrap("<b>", "</b>"), working)
    working = _BOLD_ALT.sub(_wrap("<b>", "</b>"), working)
    working = _STRIKE.sub(_wrap("<s>", "</s>"), working)
    working = _ITALIC.sub(_wrap("<i>", "</i>"), working)
    working = _ITALIC_ALT.sub(_wrap("<i>", "</i>"), working)
    # Dead in practice, confirmed 2026-09-22: escape() above has already
    # turned every source '>' into '&gt;', so no literal '>' survives for
    # this pattern to match. Left in place (guarded like the rest) rather
    # than removed, since fixing that is out of scope here.
    working = _BLOCKQUOTE.sub(_wrap("<blockquote>", "</blockquote>"), working)
    working = _BULLET.sub(r"\1• ", working)
    return working, slots


# Folding a long group answer (Phase 27): the opening stays in view and the
# rest, with the sources under it, goes into a quote Telegram shows collapsed
# to about three lines until tapped. Measured in characters a reader sees,
# tags and hrefs left out, so a link-heavy answer is not folded for its URLs.
# Below FOLD_MIN_REPLY an answer is short enough to read whole, and a tail
# under FOLD_MIN_TAIL is barely longer than the collapsed quote that shows it.
FOLD_MIN_REPLY = 1000
FOLD_MIN_TAIL = 400
FOLD_OPEN = "<blockquote expandable>"
FOLD_CLOSE = "</blockquote>"

# A paragraph break in converted prose, the only place a fold may start.
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n\s*")
# Any tag in restored HTML. Escaping leaves no literal '<' in text, so every
# match is markup rather than something the model wrote.
_ANY_TAG = re.compile(r"<[^>]*>")


def _visible(html_text: str) -> int:
    """How many characters a reader sees of `html_text`: no tags, entities as one."""
    return len(html.unescape(_ANY_TAG.sub("", html_text)))


def fold_html(
    answer: str,
    footer: str = "",
    tag: str = "",
    *,
    min_reply: int = FOLD_MIN_REPLY,
    min_tail: int = FOLD_MIN_TAIL,
    limit: int = TELEGRAM_MAX_MESSAGE,
) -> str | None:
    """`answer` as one message with its tail folded, or None where it must not fold.

    `footer` (the sources and recall lines) folds with the tail, since on its
    own it is one line and a collapsed quote shows three; `tag` (the model
    tag) stays outside, under the quote. All three are source markdown.

    The fold is chosen in the converted prose before code and links are put
    back, never in finished HTML: a blank line inside a code block is in a
    slot there, and a cut between two tags of a pair shows as tags that do
    not balance on one side. It takes the first paragraph break where both
    sides balance on their own, the tail holds no code block and is at least
    `min_tail` characters, and None when there is none, when the answer is
    under `min_reply`, when the folded message or the whole source (the
    plain-text fallback) would pass `limit`, or when the answer already
    holds a quote, which Telegram does not nest.
    """
    if not answer:
        return None
    source = answer + footer + tag
    if len(source) > limit:
        return None
    working, slots = _convert(answer)
    if "<blockquote" in working or _visible(_restore(working, slots)) <= min_reply:
        return None

    for brk in _PARAGRAPH_BREAK.finditer(working):
        head, tail = working[: brk.start()].rstrip(), working[brk.end() :].rstrip()
        if not head or not _tags_balanced(head) or not _tags_balanced(tail):
            continue
        if any(slots[int(m.group(1))].startswith("<pre") for m in _SLOT_RE.finditer(tail)):
            continue
        tail_html = _restore(tail, slots)
        if _visible(tail_html) < min_tail:
            # Every later break leaves a shorter tail still.
            return None
        under = f"\n{to_html(tag.strip())}" if tag.strip() else ""
        folded = f"{_restore(head, slots)}\n{FOLD_OPEN}{tail_html}{to_html(footer)}{FOLD_CLOSE}"
        folded += under
        return folded if len(folded) <= limit else None
    return None


def escape_attr(url: str) -> str:
    """Escape a URL for use in an href, quotes included.

    The URL arrives already escaped, because links are matched after the prose
    pass, so it is unescaped first. Escaping it twice turned every & into
    &amp;amp; and broke any link with a query string, which a search citation
    often has.
    """
    return html.escape(html.unescape(url), quote=True)
