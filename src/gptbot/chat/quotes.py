"""The quote book, as people see it: what can be saved, what a search finds, how one reads.

Phase 30, PROJECT_PLAN.md 5.18. Pure: the rows are db/quotes.py and the
command is handlers/quotes.py. No model is asked anything and nothing here
reaches one, so saving and posting cost nothing.

A saved line is a member's words kept indefinitely, so the edges are refused
in so many words rather than guessed at: a message with no person behind it
(a channel post, an anonymous admin), another bot or this one, a forward
(whose author is not the person who posted it), someone opted out, a line
already in the book, and anything too long to read as a quote.
"""

from __future__ import annotations

import datetime as dt
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from telegram import Message

from gptbot.chat.defuse import defuse
from gptbot.chat.recall import _same_word, terms
from gptbot.core.formatting import escape
from gptbot.db.models import Quote
from gptbot.db.reminders import utc

# A quote is a line, not a message: past this, highlight the part you mean.
MAX_QUOTE_CHARS = 600
# Search reads the whole book in Python, so the book has a ceiling. Hundreds
# is what a busy group might save in a year.
MAX_QUOTES_PER_CHAT = 1000
# A random pick avoids this many of the most recently posted, fewer in a
# book too small to leave anything else.
RECENT = 5

_WORD = re.compile(r"[^\W_]+")
_HANDLE = re.compile(r"@(\w+)")
# An @handle inside a quoted line. Telegram turns one into a mention that
# notifies its owner, every time the quote is drawn, so a word joiner goes
# after the @ when it is shown. Only when shown: the stored text is untouched.
_MENTION = re.compile(r"@(?=\w)")
_UNLINKED = "@\u2060"

Chooser = Callable[[Sequence[Quote]], Quote]


def _choose(candidates: Sequence[Quote]) -> Quote:
    # Which quote to post, not anything secret.
    return random.choice(candidates)  # noqa: S311


@dataclass(frozen=True)
class Candidate:
    """A line someone asked to save, before it is checked against the book."""

    speaker_id: int
    name: str | None
    username: str | None
    text: str
    telegram_message_id: int
    said_at: dt.datetime
    partial: bool


@dataclass(frozen=True)
class Refused:
    """Why a line was not saved: `reason` for the log, `say` for the chat."""

    reason: str
    say: str


def target(message: Message) -> Message | None:
    """The message a /quote points at, or None when it points at nothing.

    In a forum topic every message replies to the topic's opening service
    message, which is not something anyone meant to quote.
    """
    replied = message.reply_to_message
    if replied is None or replied.forum_topic_created is not None:
        return None
    return replied


def _normal(text: str) -> str:
    return " ".join(text.split()).casefold()


def extract(command: Message, quoted: Message) -> Candidate | Refused:
    """The line `command` asks to save from `quoted`, or why it cannot be.

    When the person highlighted part of the message, Telegram sends that span
    as `quote`, and the span is what they meant, as in handlers/chat.py's
    `extract_quote`. Both the text and the name are a member's, so both are
    defused before they go anywhere.
    """
    author = quoted.from_user
    if author is None or quoted.sender_chat is not None:
        return Refused("no person", NO_PERSON)
    if author.is_bot:
        return Refused("a bot", A_BOT)
    if quoted.forward_origin is not None or quoted.is_automatic_forward:
        return Refused("forwarded", FORWARDED)
    whole = (quoted.text or quoted.caption or "").strip()
    if not whole:
        return Refused("no text", NO_TEXT)
    span = command.quote.text.strip() if command.quote is not None else ""
    partial = bool(span) and span != whole
    text = span if partial else whole
    if len(text) > MAX_QUOTE_CHARS:
        return Refused("too long", TOO_LONG.format(limit=MAX_QUOTE_CHARS))
    return Candidate(
        speaker_id=author.id,
        name=defuse(author.full_name) if author.full_name else None,
        username=author.username,
        text=defuse(text),
        telegram_message_id=quoted.message_id,
        said_at=quoted.date,
        partial=partial,
    )


def refusal(book: Sequence[Quote], new: Candidate) -> Refused | None:
    """Why `new` cannot join `book`, the chat's whole book, or None when it can."""
    said = _normal(new.text)
    if any(q.speaker_id == new.speaker_id and _normal(q.text) == said for q in book):
        return Refused("duplicate", ALREADY)
    if len(book) >= MAX_QUOTES_PER_CHAT:
        return Refused("book full", FULL.format(limit=MAX_QUOTES_PER_CHAT))
    return None


@dataclass(frozen=True)
class Query:
    """What `/quote <words>` asked for: people by @name, and words."""

    handles: tuple[str, ...]
    words: tuple[str, ...]

    @property
    def empty(self) -> bool:
        return not self.handles and not self.words


def parse_query(text: str) -> Query:
    """The handles and the words of a search.

    Words are recall's search terms, so "the" and "remember" do not count,
    unless those are all there is: `/quote lol` still looks for "lol".
    """
    handles = tuple(h.casefold() for h in _HANDLE.findall(text))
    rest = _HANDLE.sub(" ", text)
    words = terms(rest) or _WORD.findall(rest.lower())
    return Query(handles=handles, words=tuple(words))


def _by(quote: Quote, handles: Sequence[str]) -> bool:
    if quote.username is not None and quote.username.casefold() in handles:
        return True
    # Someone with no username is still found by a word of their name.
    return any(word.casefold() in handles for word in _WORD.findall(quote.name or ""))


def search(book: Sequence[Quote], query: Query) -> list[Quote]:
    """The quotes that best match `query`: by any of its people, with the most of its words.

    Ranked rather than all-or-nothing, so "pizza night" finds the line about
    pizza when no line has both. Empty when nothing matches at all.
    """
    found = [q for q in book if _by(q, query.handles)] if query.handles else list(book)
    if not query.words:
        return found

    def score(quote: Quote) -> int:
        said = _WORD.findall(quote.text.lower())
        return sum(any(_same_word(word, term) for word in said) for term in query.words)

    scored = [(score(q), q) for q in found]
    best = max((s for s, _ in scored), default=0)
    return [q for s, q in scored if s == best] if best else []


def pick(candidates: Sequence[Quote], choose: Chooser | None = None) -> Quote:
    """One of `candidates`, avoiding the few most recently posted where it can."""
    shown = sorted(
        (q for q in candidates if q.shown_at is not None),
        key=lambda q: utc(q.shown_at) if q.shown_at is not None else dt.datetime.min,
        reverse=True,
    )
    avoid = {q.id for q in shown[: min(RECENT, len(candidates) - 1)]}
    return (choose or _choose)([q for q in candidates if q.id not in avoid])


def _day(when: dt.datetime) -> str:
    day = utc(when)
    return f"{day.day} {day:%b %Y}"


def render(quote: Quote | Candidate, *, lead: str = "", matches: int = 1) -> tuple[str, str]:
    """The quote as HTML, and as plain text should Telegram refuse the HTML.

    The speaker is named and never @handled: a printed @handle notifies its
    owner, and a random quote would ping the same person every time. A handle
    inside the line itself is shown unlinked, for the same reason.
    """
    name = _MENTION.sub(_UNLINKED, quote.name or "someone")
    text = _MENTION.sub(_UNLINKED, quote.text)
    tail = MATCHES.format(count=matches) if matches > 1 else ""
    html = f"<blockquote>{escape(text)}</blockquote>\n{escape(name)}, {_day(quote.said_at)}"
    plain = f'"{text}"\n{name}, {_day(quote.said_at)}'
    if lead:
        html, plain = f"{escape(lead)}\n{html}", f"{lead}\n{plain}"
    if tail:
        html, plain = f"{html}\n\n{escape(tail)}", f"{plain}\n\n{tail}"
    return html, plain


SAVED = "Saved to the quote book:"
EMPTY = "The quote book here is empty. Reply to a message with /quote to save it."
NOT_FOUND = "No quote here matches that."
MATCHES = "One of {count} that match."
NO_PERSON = "That message is not from a person, so I cannot say whose words they are."
A_BOT = "Only people go in the quote book."
FORWARDED = (
    "That is a forward, so the words are not the sender's. Quote the original where it was said."
)
NO_TEXT = "That message has no text to quote."
TOO_LONG = "That is too long for a quote. Highlight the part you mean, {limit} characters at most."
OPTED_OUT = "I do not keep quotes of that person here."
ALREADY = "That is already in the quote book."
FULL = "The quote book here is full at {limit}. Delete one first."
NOT_ALLOWLISTED = "I keep a quote book only in a group allowlisted as a whole."
GONE = "That quote has already been deleted."
DELETED = "Deleted from the quote book."
NOT_YOURS = (
    "Only whoever saved this, whoever said it, the bot's owner or the group's owner can delete it."
)
