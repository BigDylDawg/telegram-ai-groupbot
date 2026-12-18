"""The conversational handler.

Thin by rule: it decides whether the message is meant for the bot, delegates to
the model chain, and formats the result. No retry logic and no model ID is
written here, so a change to the fallback policy never touches this file. The
reply is tagged with whatever served it, read back off the completion.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, cast
from urllib.parse import urlsplit

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from telegram import Bot, Chat, InputMediaDocument, InputMediaPhoto, Message, Update, User
from telegram.constants import ChatAction, ChatType, FileSizeLimit, MessageEntityType, ParseMode
from telegram.error import BadRequest, NetworkError, TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import changelog as changes
from gptbot.chat import chatter as window
from gptbot.chat import maths
from gptbot.chat import memories as remembered
from gptbot.chat import recall as recollection
from gptbot.chat import session as conversation
from gptbot.chat.defuse import defuse, enclosed, in_label
from gptbot.chat.depth import asks_to_think_hard
from gptbot.chat.persona import CUSTOM_KEY, VOICE_KEYS, Character, Custom, saved_key, voice_id
from gptbot.chat.persona import logged as voice_logged
from gptbot.chat.persona import voice as persona_voice
from gptbot.chat.receipts import Receipts, link_base
from gptbot.chat.session import QuotedMessage
from gptbot.chat.tokens import estimate_tokens
from gptbot.chat.unsent import Unsent, notice
from gptbot.core import identity
from gptbot.core.albums import Album, Albums
from gptbot.core.attachments import (
    TELEGRAM_MAX_DOWNLOAD,
    Attachment,
    Extracted,
    Kind,
    classify,
    extract,
)
from gptbot.core.beside import SourceLinks, without_links
from gptbot.core.formatting import main_source, model_tag, sources_footer, split_for_render
from gptbot.core.identity import RoleCache
from gptbot.core.markdown import fold_html, to_html
from gptbot.core.progress import QUIET_SECONDS, Pause, Progress, with_pauses
from gptbot.core.ratelimit import RateLimiter
from gptbot.core.reply import (
    link_preview,
    reply,
    reply_document,
    reply_html,
    reply_html_reporting,
    reply_media_group,
    reply_photo,
    reply_status,
)
from gptbot.core.rich import MAX_RICH_CHARS, edit_to_rich, reply_rich, rich_text
from gptbot.core.streaming import StreamRenderer, taken_over
from gptbot.core.traffic import TrafficCounter
from gptbot.core.typing_indicator import TypingIndicator
from gptbot.db import (
    chatter,
    history,
    memories,
    notes,
    personas,
    preferences,
    recall,
    usage,
    workspaces,
)
from gptbot.db.models import (
    CHIME,
    CHIME_FOLLOW,
    DRAWING,
    IMAGE,
    REPLY,
    Chatter,
    StoredMessage,
    UsageKind,
)
from gptbot.db.reminders import utc
from gptbot.db.session import Database
from gptbot.handlers import archive as archives
from gptbot.llm import names
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.chain import ModelChain, without_last_copies
from gptbot.llm.claude import (
    FETCH_TOOL_NAME,
    MAX_FILE_BYTES,
    MAX_FILES,
    ClaudeClient,
    SandboxFile,
)
from gptbot.llm.claude_models import CHAT_EFFORTS, ClaudeModel
from gptbot.llm.client import Message as ApiMessage
from gptbot.llm.documents import document_part, text_of
from gptbot.llm.drawing import Order, without_note
from gptbot.llm.errors import (
    CatalogueUnavailable,
    LLMError,
    LLMFileTooBig,
    LLMOutOfFunds,
    LLMQuotaExhausted,
    LLMUnavailable,
)
from gptbot.llm.history import HistoryRequest
from gptbot.llm.image import (
    SENT_MARKER,
    GeneratedImage,
    ImageGeneration,
    ImageReady,
    Withheld,
    sent_note,
)
from gptbot.llm.providers import is_claude
from gptbot.llm.reminder import ReminderOutcome, asked_note
from gptbot.llm.search import Citation, WebSearch
from gptbot.llm.spend import Wall, free_entries, next_credit_refresh
from gptbot.llm.stream import ContentDelta, TokenUsage, Working
from gptbot.llm.workspace import UNOPENED_NOTE, Workspace, safe_name, upload_part, workspace_note
from gptbot.log import get_logger

log = get_logger(__name__)

# Shown when every model in the chain failed. Says what happened without a
# model ID, a provider name, or a traceback.
UNAVAILABLE = (
    "Every model I can reach is busy right now. This usually clears in a "
    "few seconds, so try again shortly."
)
FAILED = "Something went wrong generating that reply. The error has been logged."

# Keys under which bot.build stores shared objects on the Application.
CHAIN_KEY = "model_chain"
DB_KEY = "database"
BUDGET_KEY = "history_token_budget"
STREAM_KEY = "stream_replies"
# Whether a long group answer folds its tail behind a tap (Phase 27, REPLY_FOLD).
FOLD_KEY = "reply_fold"
# Whether a reply carrying maths goes out as a rich message (Phase 39, RICH_MATH).
RICH_KEY = "rich_math"
# Whether a reply with a table, or too long for one message, and /compare go
# out as one rich message (Phase 40f, RICH_REPLIES).
RICH_REPLIES_KEY = "rich_replies"
# Whether a slow streamed reply says what it is doing (Phase 47, PROGRESS_LINES).
PROGRESS_KEY = "progress_lines"
# The Claude effort "think hard" asks for, None when off (Phase 48).
THINK_HARD_KEY = "think_hard_effort"
# Whether Claude may mark up a photo somebody sent (Phase 49, MARK_PHOTOS).
MARKS_KEY = "mark_photos"
# Whether a streamed Claude reply links each source beside its claim (Phase 50).
BESIDE_KEY = "sources_beside"
VISION_KEY = "vision_models"
CATALOGUE_KEY = "catalogue"
FLEX_KEY = "flex_routes"
CLIENT_KEY = "llm_client"
# The Claude API client (Phase 17), or absent when nothing is configured to
# call it. Held here so shutdown can close it and the chime check can use it.
CLAUDE_KEY = "claude_client"
# What /stats measures the credit against: the monthly amount (0 for unknown)
# and the day of the month it refreshes.
CREDIT_USD_KEY = "claude_monthly_credit_usd"
CREDIT_RESET_DAY_KEY = "claude_credit_reset_day"
# The bot's operator, as an id rather than the whole Settings object: bot_data
# is untyped and widely read, and Settings carries the token and the API key.
OWNER_KEY = "owner_user_id"
BUDGET_USD_KEY = "monthly_budget_usd"
LIMITER_KEY = "rate_limiter"
ROLES_KEY = "role_cache"
# The WebSearch request shape, or None when LLM_WEB_SEARCH is off.
SEARCH_KEY = "web_search"
# The ImageGeneration settings, or None when LLM_IMAGE_MODEL is empty.
IMAGES_KEY = "image_generation"
# LLM_IMAGE_DAILY_CAP: pictures one chat may have drawn per UTC day.
IMAGE_CAP_KEY = "image_daily_cap"
# Counts of group messages the bot is not addressed in (core/traffic.py).
TRAFFIC_KEY = "traffic_counter"
# ALLOWED_CHAT_IDS, as a frozenset. The guard passes an allowlisted user in any
# group at all, so anything done to a whole group checks this instead.
ALLOWED_CHATS_KEY = "allowed_chat_ids"
# HISTORY_RECALL_TOKENS: how much older conversation a turn may recall, 0 for none.
RECALL_KEY = "recall_tokens"
# CHIME_HISTORY_TOKENS: the most tokens of history a chime's reply carries, or
# None for the ordinary window.
CHIME_HISTORY_KEY = "chime_history_tokens"

# True only when the chatter purge job is scheduled. Capture requires it, so
# monitoring fails closed: nothing is kept that nothing would delete.
CHATTER_PURGE_KEY = "chatter_purge_running"
# When each chat last addressed the bot, by message date. Set when a turn
# starts rather than when its reply is recorded, so a reply still generating
# already keeps the chime job from joining the same conversation.
ADDRESSED_KEY = "last_addressed"
# Each chat's newest answered message and the links Claude read for it, if
# any (`_LinkTurn`), so a /retry of a link turn can lead Claude again with the
# same links. In memory, lost on restart: the note is never stored, and the
# person's own written-out links are what a retry falls back on only then,
# when the chat has no record at all (`_retried_links`).
LINK_TURNS_KEY = "link_turns"
# The photo albums seen lately (core/albums.py), in memory.
ALBUMS_KEY = "albums"
# Where each chat's history window starts, by row ID (session._window_start).
# In memory: a restart costs each busy chat one cold cache.
WINDOW_STARTS_KEY = "window_starts"

RATE_LIMITED = "You are sending these faster than I can keep up with. Try again in {seconds}."

# A quota is not congestion, so it does not get the "try again shortly" line:
# that would send the user straight back into the same wall.
QUOTA_EXHAUSTED = "I have used up my quota for now. Try again in about {when}."
QUOTA_EXHAUSTED_UNKNOWN = "I have used up my quota for now. Try again later."

# Nothing can be paid for, so "try again shortly" would be a lie. Says when, or
# what it waits on, and names neither a model nor who is paid.
OUT_OF_FUNDS = "The credit my replies are paid from has run out, so I cannot answer for now."
OUT_OF_FUNDS_RENEWS = " It renews on {day}."
OUT_OF_FUNDS_TOP_UP = " It has to be topped up first."

# Said once per chat per month, then not again: the wall lasts until the 1st
# and repeating it every turn would make the notice the noise that gets
# ignored. The answer still arrives, from a free model, right after it.
OVER_BUDGET_NOTICE = (
    "I have spent this month's budget, so I am on free models until it resets. {reset}"
)

# Sent instead of an answer, and only when there is nothing free to fall back
# to. The one case where the budget costs someone a reply.
OVER_BUDGET_NO_CHAIN = (
    "I have spent this month's budget and have no free model available to answer with. {reset}"
)

# Chats already told about the wall, keyed by (chat_id, year, month) so the
# notice returns when the budget does. Deliberately in memory: a restart
# re-notifies once, which is a smaller cost than a column and a migration to
# remember something that stops mattering on the 1st.
NOTIFIED_KEY = "budget_notified"

NO_VISION = (
    "I can see images, but none of the models I can reach right now accept them. Try again shortly."
)
DEFAULT_IMAGE_PROMPT = "What is in this image?"
DEFAULT_ALBUM_PROMPT = "What is in these images?"
# How a stored user turn records that an image came with it. The image itself
# is never stored, which is also why /retry cannot redo a reply to one.
IMAGE_MARKER = "[attached image:"
# What history keeps for a reply that was only a file from code execution, so
# /retry and a follow-up have a turn to refer to. The file is never kept, and
# a reply with words keeps only the words, which say what was made. The system
# prompt tells the model never to write it.
FILE_NOTE = "[file sent]"
# The same, once none of its files arrived. Until 2026-12-17 history went on
# saying it was sent, so the model told whoever asked that they had it.
FILE_LOST_NOTE = "[file could not be sent]"

NOTHING_TO_RETRY = "There is nothing to retry yet. /retry redoes the latest reply in this chat."
CANNOT_RETRY_IMAGE = (
    "I cannot redo a reply to an image, because images are not kept. Send it again instead."
)
# How long after a person's file their next messages go to Claude even where
# another model leads: "make the bars green" rarely comes as a reply.
WORKSPACE_LEADS = dt.timedelta(minutes=10)
# How a stored user turn records a file only the sandbox could open: its name.
FILE_MARKER = "[attached file to open:"
CANNOT_RETRY_FILE = (
    "I cannot redo a reply to that file, because files are not kept. Send it again instead."
)
NO_FILE_OPENER = (
    "I can only open a file like that with a Claude model, and I cannot reach one in this chat "
    "right now."
)
DEFAULT_FILE_PROMPT = "Here is a file. Summarise it and tell me anything notable."
# A PDF with no text layer, when no model this turn can look at its pages.
NO_DOCUMENT_READER = (
    "that PDF has no text I can read, and none of the models I can reach right now "
    "can look at its pages. Try again shortly"
)
TOO_BIG = "that file is too big for me, Telegram caps downloads at 20 MB"

# Appended when a stream dies after some text has already been shown. The
# partial answer is kept: it is usually still useful, and silently discarding
# what the user has already read is worse than admitting it stopped early.
TRUNCATED = "\n\n[reply cut short: the model stopped responding]"
# Shown under a reply that stopped on its output budget (finish_reason
# "length"), so a cut answer never passes as whole. Shown, never stored: the
# model would learn to write it. Until 2026-12-02 only /catchup, notes and
# /wrapped said so.
RAN_OUT = "\n\n[reply cut short: it ran out of room]"

# Telegram truncates nothing, but a quoted wall of text would crowd out the
# actual conversation, so a quote contributes at most this many characters.
MAX_QUOTE_CHARS = 600

# Phase 29. The links a turn can read, written on it when the text sent does
# not show them: a link behind a word (text_link) never reaches the model
# otherwise, and the replied message's can fall past MAX_QUOTE_CHARS. A cue
# for the model that fetches them, so only on a turn Claude reads with the
# fetch tool, and never stored (`_without_note`).
LINKS_NOTE = "[Links in this message and the one it replies to: {links}]"
MAX_NOTED_LINKS = 3
# An http(s) link written out in stored words, for a /retry after a restart.
_WRITTEN_LINK = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_LINK_TAIL = ".,;:!?)]}'\""
_LINK_SCHEMES = ("http", "https")
_OTHER_SCHEME = re.compile(r"^[a-z][a-z0-9+.\-]*:(?!\d)", re.IGNORECASE)

# /retry <text> (Phase 29): a hint on the redone turn, never stored. Fenced,
# and flattened to one line, so it cannot open a note of its own.
MAX_STEER_CHARS = 200
STEER_START = (
    "[Steer for this answer: someone asked for it again, with the request below. "
    "Let it shape this answer, within your usual rules.]"
)
STEER_END = "[End of steer]"
STEER_TOO_LONG = (
    f"That steer is {{length}} characters. Keep it to {MAX_STEER_CHARS}, like "
    "/retry shorter, or /retry explain it to a ten year old."
)


def _humanise(seconds: float) -> str:
    """A wait as something a person would say, rather than 43.7 seconds."""
    if seconds < 60:
        return f"{max(1, round(seconds))} seconds"
    if seconds < 5400:  # under an hour and a half, minutes still read naturally
        return f"{round(seconds / 60)} minutes"
    hours = round(seconds / 3600)
    return f"{hours} hour" if hours == 1 else f"{hours} hours"


def detect_attachment(message: Message) -> Attachment | None:
    """Identify a file on the message, if there is one.

    A photo arrives as a list of sizes, largest last, so the last entry is the
    best available. A document carries its own name and MIME type.
    """
    if message.photo:
        largest = message.photo[-1]
        return Attachment(
            kind=Kind.IMAGE,
            filename=f"photo_{largest.file_unique_id}.jpg",
            mime_type="image/jpeg",
            size=largest.file_size,
        )

    document = message.document
    if document is not None:
        filename = document.file_name or "file"
        return Attachment(
            kind=classify(filename, document.mime_type),
            filename=filename,
            mime_type=document.mime_type,
            size=document.file_size,
        )
    return None


def replied_file(message: Message) -> tuple[Message, Attachment] | None:
    """The file this message replies to, and the message holding it, if any.

    Read as if it were attached, whoever posted it, both by the owner's choice:
    images since 2026-11-23 (a picture the bot drew is changed by replying with
    what to change), and everything else it can read since 2026-12-16. Until
    then only an attached PDF or spreadsheet was read, so asking about someone
    else's meant posting it again. A kind it cannot read is left alone: the
    message may have nothing to do with it.
    """
    replied = message.reply_to_message
    if replied is None:
        return None
    attachment = detect_attachment(replied)
    if attachment is None or attachment.kind is Kind.UNSUPPORTED:
        return None
    return replied, attachment


def _not_opened(attachment: Attachment, reason: str) -> str:
    """What the turn says in place of a replied file that could not be read.

    Not a refusal, as for a file sent with the message: "remind me about this
    tomorrow" can be answered without opening anything.
    """
    return (
        f"[The file this message replies to, {in_label(attachment.filename)}, was not opened: "
        f"{reason}. Say so only if answering needs it.]"
    )


async def _opted_out(bot_data: dict[str, Any], chat_id: int, author: User | None) -> bool:
    """Whether whoever posted a file opted out here. Its text would be kept with the turn."""
    if author is None or author.is_bot:
        return False
    async with cast(Database, bot_data[DB_KEY]).session() as db:
        return await chatter.opted_out(db, chat_id, author.id)


async def _read_attachment(message: Message, attachment: Attachment) -> Extracted:
    """Download the file and turn it into text or an image data URL."""
    if attachment.kind is Kind.UNSUPPORTED:
        return Extracted(
            error=(
                f"I cannot read {attachment.filename}. I can handle images, PDFs, "
                "text or code files, spreadsheets, Word and PowerPoint files, and zips"
            )
        )

    if attachment.size is not None and attachment.size > TELEGRAM_MAX_DOWNLOAD:
        return Extracted(error=TOO_BIG)

    try:
        handle = await message.get_bot().get_file(
            message.photo[-1].file_id if message.photo else message.document.file_id  # type: ignore[union-attr]
        )
        data = bytes(await handle.download_as_bytearray())
    except TelegramError as exc:
        log.warning("attachment_download_failed", error=str(exc)[:200])
        return Extracted(error="I could not download that file from Telegram")

    log.info(
        "attachment_read",
        kind=attachment.kind.value,
        filename=attachment.filename,
        bytes=len(data),
    )
    return await extract(attachment.kind, data, attachment.mime_type)


# The photos of one album sent together, before base64 adds a third.
MAX_ALBUM_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class _Pictures:
    """The photos of an album, as the parts of the turn that shows them."""

    parts: list[dict[str, Any]]
    # What history keeps in place of them, and the model reads above them.
    described: str


def albums_of(bot_data: dict[str, Any]) -> Albums:
    albums = bot_data.setdefault(ALBUMS_KEY, Albums())
    return cast(Albums, albums)


async def _replied_album(
    message: Message, holder: Message, bot_data: dict[str, Any]
) -> Album | None:
    """The whole album a replied photo is part of, when it was sent to the bot.

    Not for someone opted out: only the photo pointed at is read, as before.
    """
    album = albums_of(bot_data).find(holder)
    if album is None or not album.addressed or (len(album.photos) < 2 and not album.videos):
        return None
    if holder.message_id not in album.photos:
        return None
    if holder.from_user != message.from_user and await _opted_out(
        bot_data, message.chat_id, holder.from_user
    ):
        return None
    return album


async def _read_album(
    message: Message, album: Album, *, replied: Message | None, edits: bool
) -> _Pictures | str:
    """Every photo of an album, numbered, or why none of them could be read.

    One that cannot be read is said on the turn rather than refused. The photo
    the message replies to goes first, since the first is the one a picture is
    made from (llm/image.reference_from); the numbers stay the album's own.
    """
    photos = album.ordered
    found = await asyncio.gather(
        *(
            _read_attachment(photo, attachment)
            for photo in photos
            if (attachment := detect_attachment(photo)) is not None
        )
    )
    shown: list[tuple[int, Message, str]] = []
    size = 0
    for number, (photo, extracted) in enumerate(zip(photos, found, strict=True), start=1):
        url = extracted.image_data_url
        if url is None or size + len(url) > MAX_ALBUM_BYTES * 4 // 3:
            continue
        size += len(url)
        shown.append((number, photo, url))
    log.info(
        "album_read",
        chat_id=message.chat_id,
        photos=len(photos),
        shown=len(shown),
        videos=len(album.videos),
        replied=replied is not None,
    )
    if not shown:
        return next((one.error for one in found if one.error), "I could not open those photos")
    pointed = replied.message_id if replied is not None else None
    described = f"album of {_count(len(photos), 'photo')}"
    if len(shown) < len(photos):
        described += f", {len(photos) - len(shown)} of which could not be opened"
    if album.videos:
        described += f", with {_count(len(album.videos), 'video')} that cannot be watched"
    described += "".join(
        f"; the message replies to photo {number}"
        for number, photo, _ in shown
        if photo.message_id == pointed
    )
    shown.sort(key=lambda one: one[1].message_id != pointed)
    parts: list[dict[str, Any]] = []
    for number, photo, url in shown:
        label = f"Photo {number}"
        # The caption of the message being answered is the question itself.
        if photo.caption and photo.message_id not in (message.message_id, pointed):
            label += f', captioned "{in_label(photo.caption)}"'
        if edits and not parts and len(shown) > 1:
            label += " (a change to a picture is made to this one)"
        parts.append({"type": "text", "text": f"{label}:"})
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return _Pictures(parts, described)


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


async def speaker_label(message: Message, bot_data: dict[str, object]) -> str | None:
    """Who is talking, as the model sees it, in every chat including a direct one.

    Attribution rides on the user's turn, never on the system prompt. The
    system prompt has to stay byte-stable for OpenRouter's prompt cache to keep
    hitting, and folding a per-user line into it would throw that cache away on
    every chat.

    The admin status is a per-chat lookup, so it is only asked for in a group:
    a direct chat has no administrators, and the call would be spent to learn
    nothing.
    """
    user = message.from_user
    if user is None:
        return None

    role: str | None = None
    if message.chat.type != ChatType.PRIVATE:
        cache = bot_data.get(ROLES_KEY)
        if isinstance(cache, RoleCache):
            role = await cache.role_for(message.get_bot(), message.chat_id, user.id)

    return identity.describe(user, role)


def extract_quote(message: Message, bot_id: int) -> QuotedMessage | None:
    """The message this one replies to, if it carries usable text.

    When the person highlighted part of it, Telegram sends that span as
    `quote`, and the span is what they meant: until 2026-11-23 the whole
    message went instead, cut at MAX_QUOTE_CHARS, so a line from the end of a
    long reply was lost and the model had to guess which part was meant. A
    span that is the whole message is an ordinary quote.
    """
    quoted = message.reply_to_message
    if quoted is None:
        return None
    # A rich message (the bot's answer with maths, Phase 39) has no text of
    # its own: its blocks are read back into text instead.
    text = quoted.text or quoted.caption or rich_text(quoted)
    if not text:
        return None

    span = message.quote.text.strip() if message.quote is not None else ""
    partial = bool(span) and span != text.strip()
    author = quoted.from_user
    from_bot = author is not None and author.id == bot_id
    return QuotedMessage(
        text=(span if partial else text)[:MAX_QUOTE_CHARS],
        author=None if author is None else (author.full_name or author.username),
        from_bot=from_bot,
        partial=partial,
    )


def linked_urls(message: Message, bot_id: int | None = None) -> tuple[list[str], list[str]]:
    """The links on a message and on the one it replies to: (written out, behind a word).

    Read from entities, never by pattern: Telegram already decided what is a
    link, and offsets are UTF-16, which `parse_entities` accounts for. A link
    written out (`url`) is in the text itself; one behind a word (`text_link`)
    is only in the entity. The replied message's written-out links count as
    written out here, though only its quote carries them. Order kept, each once.

    Never the bot's own message (`bot_id`): replying to it is how a group asks
    a follow-up, and its sources and receipts footers are links behind words,
    so every follow-up to a searched answer would otherwise go to Claude, and
    the footer, which is never stored, would be written into history.
    """
    shown: list[str] = []
    hidden: list[str] = []
    replied = message.reply_to_message
    if replied is not None and replied.from_user is not None and replied.from_user.id == bot_id:
        replied = None
    for source in (message, replied):
        if source is None:
            continue
        for text in [
            *source.parse_entities([MessageEntityType.URL]).values(),
            *source.parse_caption_entities([MessageEntityType.URL]).values(),
        ]:
            shown.append(text)
        for entity in (*(source.entities or ()), *(source.caption_entities or ())):
            if entity.type == MessageEntityType.TEXT_LINK and entity.url:
                hidden.append(entity.url)
    return list(dict.fromkeys(shown)), [url for url in dict.fromkeys(hidden) if url not in shown]


def _host(url: str) -> str | None:
    """The host a link points at, lower case, or None for anything but http(s).

    A link written without a scheme (example.com/page) is the web; one with a
    scheme of its own and no "//" (mailto:, tg:) is not, while a port
    (example.com:8080) is not a scheme.
    """
    if "://" not in url and _OTHER_SCHEME.match(url):
        return None
    target = url if "://" in url else f"http://{url}"
    try:
        parts = urlsplit(target)
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme.casefold() not in _LINK_SCHEMES or not host:
        return None
    return host.rstrip(".").casefold()


def _reader(bot_data: dict[str, Any]) -> ClaudeClient | None:
    """The Claude client when it reads links (LLM_WEB_FETCH), else None."""
    client = bot_data.get(CLAUDE_KEY)
    if isinstance(client, ClaudeClient) and FETCH_TOOL_NAME in client.server_tools():
        return client
    return None


def readable_links(
    message: Message, bot_data: dict[str, Any], bot_id: int | None = None
) -> tuple[list[str], list[str]]:
    """The links this turn could have read: (all of them, those its text does not show).

    Empty unless LLM_WEB_FETCH is on. A link to a blocked domain is not one,
    since the fetch tool refuses it, and nor is anything but http(s), nor
    anything in a message of the bot's own (`bot_id`, see `linked_urls`).
    """
    client = _reader(bot_data)
    if client is None:
        return [], []
    shown, hidden = linked_urls(message, bot_id)
    own = message.text or message.caption or ""
    every = [url for url in (*shown, *hidden) if _readable(url, client.blocked_domains)]
    return every, [url for url in every if url not in own]


def _readable(url: str, blocked: tuple[str, ...]) -> bool:
    """An http(s) link the fetch tool would read: not on a blocked domain."""
    host = _host(url)
    return host is not None and not any(
        host == domain or host.endswith(f".{domain}") for domain in blocked
    )


@dataclass(frozen=True)
class _LinkTurn:
    """A chat's newest answered message, and the links Claude read for it (Phase 29).

    Empty links for a turn Claude did not read for them: a record still,
    so a /retry of it never falls back on guessing from stored words.
    """

    message_id: int
    links: tuple[str, ...]
    unseen: tuple[str, ...]


def _note_link_turn(
    bot_data: dict[str, Any], message: Message, links: list[str], unseen: list[str], *, read: bool
) -> None:
    """Record the chat's newest exchange for /retry, with its links when Claude read them."""
    turns = cast(dict[int, _LinkTurn], bot_data.setdefault(LINK_TURNS_KEY, {}))
    kept = read and bool(links)
    turns[message.chat_id] = _LinkTurn(
        message.message_id,
        tuple(links) if kept else (),
        tuple(unseen) if kept else (),
    )


def _retried_links(
    bot_data: dict[str, Any], chat_id: int, asked: StoredMessage
) -> tuple[list[str], list[str]]:
    """The links a /retry of `asked` could read: (all of them, those its text does not show).

    The ones Claude read the first time, kept in memory; none when the chat's
    record is for another message (a chime's, say) or names none. Only when
    the chat has no record at all, after a restart, what the person's own
    stored words write out with http(s): a link behind a word, a scheme-less
    one, or one in the message replied to is not stored. Empty unless
    LLM_WEB_FETCH is on.
    """
    client = _reader(bot_data)
    if client is None:
        return [], []
    turns = bot_data.get(LINK_TURNS_KEY)
    kept = turns.get(chat_id) if isinstance(turns, dict) else None
    if isinstance(kept, _LinkTurn):
        if asked.telegram_message_id is not None and kept.message_id == asked.telegram_message_id:
            return list(kept.links), list(kept.unseen)
        return [], []
    written = [
        url.rstrip(_LINK_TAIL) for url in _WRITTEN_LINK.findall(recollection.own_words(asked))
    ]
    every = list(dict.fromkeys(url for url in written if _readable(url, client.blocked_domains)))
    return every, []


def links_note(urls: list[str]) -> str:
    """The note naming links the turn's text does not show, defused, the first few only."""
    return LINKS_NOTE.format(links=" ".join(defuse(url) for url in urls[:MAX_NOTED_LINKS]))


def allowlisted_group(message: Message, bot_data: dict[str, Any]) -> bool:
    """A group allowlisted as a whole, not merely reached through one member.

    Passing the guard is not enough: it lets an allowlisted user through in a
    group nobody allowlisted, and that group's other members agreed to nothing.
    """
    if message.chat.type not in (ChatType.GROUP, ChatType.SUPERGROUP):
        return False
    allowed = bot_data.get(ALLOWED_CHATS_KEY)
    return isinstance(allowed, frozenset) and message.chat_id in allowed


def _count_traffic(message: Message, bot_data: dict[str, Any], characters: int) -> None:
    """Count a group message the bot is not addressed in. No text, no user ID."""
    counter = bot_data.get(TRAFFIC_KEY)
    if not isinstance(counter, TrafficCounter) or not allowlisted_group(message, bot_data):
        return
    user = message.from_user
    if user is None or user.is_bot:
        # An anonymous admin or a linked channel: nobody a monitored chat could
        # attribute a message to, so nothing an unprompted reply would see.
        return
    counter.count(message.chat_id, characters, message.date)


async def _capture(
    message: Message, bot_data: dict[str, Any], text: str, attachment: Attachment | None
) -> None:
    """Keep a group message the bot is not addressed in, if the chat is monitored.

    Never raises. The error handler replies to the message it failed on, and
    here that would be the bot answering someone who did not ask it anything.
    A failure is logged and the message is not kept.
    """
    if not bot_data.get(CHATTER_PURGE_KEY) or not allowlisted_group(message, bot_data):
        return
    database = bot_data.get(DB_KEY)
    if not isinstance(database, Database):
        return
    user = message.from_user
    if user is None or user.is_bot:
        # An anonymous admin or a linked channel: nobody to attribute it to,
        # and nobody an owner could /optout.
        log.debug("chatter_skipped", chat_id=message.chat_id, reason="no person")
        return
    if not text:
        log.debug("chatter_skipped", chat_id=message.chat_id, reason="no text")
        return
    try:
        async with database.session() as db:
            if not await preferences.watching(db, message.chat_id):
                return
            if await chatter.opted_out(db, message.chat_id, user.id):
                log.debug("chatter_skipped", chat_id=message.chat_id, reason="opted out")
                return
            await chatter.add(
                db,
                chat_id=message.chat_id,
                user_id=user.id,
                speaker=identity.brief(user),
                text=window.clip(text, attachment.kind if attachment else None),
                telegram_message_id=message.message_id,
                created_at=message.date,
            )
    except SQLAlchemyError as exc:
        log.warning("chatter_capture_failed", chat_id=message.chat_id, error=str(exc)[:200])
        return
    log.debug("chatter_captured", chat_id=message.chat_id, chars=len(text))


def addresses_bot(message: Message, bot_id: int, bot_username: str | None) -> bool:
    """True if a group message is actually meant for the bot.

    In a group the bot answers an @mention or a reply to one of its own
    messages, and stays quiet otherwise. A bot that answers every message in a
    group is a bot that gets removed from the group.
    """
    if message.chat.type == ChatType.PRIVATE:
        return True

    reply_to = message.reply_to_message
    if reply_to is not None and reply_to.from_user is not None and reply_to.from_user.id == bot_id:
        return True

    if bot_username:
        handle = f"@{bot_username}".casefold()
        text = message.text or message.caption or ""
        for entity in message.entities or message.caption_entities or ():
            if entity.type != MessageEntityType.MENTION:
                continue
            if text[entity.offset : entity.offset + entity.length].casefold() == handle:
                return True
    return False


async def _allowed_pins(
    bot_data: dict[str, Any], chain: list[str], stored: str | None
) -> list[str]:
    """What this chat is allowed to have pinned right now.

    The configured chain always, plus the stored pin if the catalogue still
    offers it, asked only when the stored pin is not in the chain: the
    ordinary turn must not depend on a listing at all.

    Asked of the whole catalogue, never the fifty /modellist shows. A pin
    typed by ID is usually a model that menu cannot reach, and checking it
    against the menu would delete it on the next message.

    A catalogue that cannot be read keeps the pin rather than dropping it. Not
    being able to check is not evidence against, and silently un-pinning a
    chat because a listing endpoint blinked is the sort of revert nobody
    reports and everybody blames on the model.
    """
    if stored is None or stored in chain:
        return chain

    if is_claude(stored):
        # Claude's own listing answers for a Claude pin (Phase 42): the
        # OpenRouter catalogue does not know it. Unread, it is no evidence
        # against the pin, like a catalogue that cannot be reached.
        claude = bot_data.get(CLAUDE_KEY)
        if not isinstance(claude, ClaudeClient):
            return chain
        if not claude.models_read:
            return [*chain, stored]
        return [*chain, *(model.entry for model in claude.offered())]

    catalogue = bot_data.get(CATALOGUE_KEY)
    if not isinstance(catalogue, Catalogue):
        # No catalogue at all is not the same as one that failed to answer.
        # Without it there is no such thing as a catalogue pin, so this falls
        # back to Phase 7's rule: in the chain or nowhere.
        return chain

    try:
        offered = await catalogue.model_by_id(stored)
    except CatalogueUnavailable:
        log.warning("pin_validation_skipped", model=stored, detail="catalogue unreachable")
        return [*chain, stored]
    return [*chain, stored] if offered is not None else chain


def claude_models(bot_data: dict[str, Any]) -> list[ClaudeModel]:
    """The Claude models a chat may choose, newest first. Empty until they are read."""
    claude = bot_data.get(CLAUDE_KEY)
    return claude.offered() if isinstance(claude, ClaudeClient) else []


async def current_pin(
    db: AsyncSession, bot_data: dict[str, Any], chat_id: int, chain: list[str]
) -> str | None:
    """The chat's pin, validated on read, clearing it only if it has gone stale.

    The one way anything reads a pin, so a menu and a turn cannot disagree
    about it. Until 2026-09-22 /model checked its pin against the configured
    chain alone, so opening it cleared any pin made from the catalogue, and
    /modellist did the same whenever the catalogue was unreachable.
    """
    stored = await preferences.get_pinned_model(db, chat_id)
    allowed = await _allowed_pins(bot_data, chain, stored)
    return await preferences.effective_pin(db, chat_id, allowed)


async def chat_voice(db: AsyncSession, chat_id: int) -> str | Custom | None:
    """The chat's /persona voice: a preset key, its own written voice, or None.

    Checked against the presets that exist, clearing a stale key and logging
    `persona_stale`, and a written key without its text is stale too. The one
    way a turn or a chime check reads the voice, so the two cannot disagree
    about who the bot is in a chat. A saved character (Phase 52) is read by the
    same key, and one that was deleted is as stale as a retired preset.
    """
    saved = await personas.by_key(db, chat_id, await preferences.get_persona(db, chat_id))
    if saved is not None:
        # Defused on read too, like a written voice: it never ages out.
        return Character(
            text=defuse(saved.text),
            name=saved.name,
            card=defuse(saved.card),
            key=saved_key(saved.id),
        )
    key = await preferences.effective_persona(db, chat_id, VOICE_KEYS, custom_key=CUSTOM_KEY)
    written = await preferences.custom_voice(db, chat_id) if key == CUSTOM_KEY else None
    return persona_voice(key, written)


def _claim_budget_notice(bot_data: dict[str, Any], chat_id: int) -> bool:
    """True the first time this chat is told about the wall this month.

    Claims and reports in one call, so two turns arriving together cannot both
    decide they are the first one.
    """
    now = dt.datetime.now(tz=dt.UTC)
    key = (chat_id, now.year, now.month)
    told: set[tuple[int, int, int]] = bot_data.setdefault(NOTIFIED_KEY, set())
    if key in told:
        return False
    told.add(key)
    return True


async def on_edited(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """An edit to a message the bot has already seen. Never answered.

    Answering it would be a second reply to one question, stored and billed
    twice, which is what happened until 2026-09-22. A kept copy of it, in a
    monitored group, takes the new text. Otherwise logged: at info when the edit
    was addressed to the bot, where silence is the surprising outcome, and at
    debug for group chatter, like an ignored group message.
    """
    message = update.effective_message
    if message is None:
        return
    if await _update_kept(message, context.application.bot_data):
        log.debug("chatter_edited", chat_id=message.chat_id, message_id=message.message_id)
        return
    bot = context.bot
    addressed = addresses_bot(message, bot.id, bot.username)
    level = log.info if addressed else log.debug
    level(
        "message_edit_ignored",
        chat_id=message.chat_id,
        message_id=message.message_id,
        addressed=addressed,
    )


async def _update_kept(message: Message, bot_data: dict[str, Any]) -> bool:
    """Carry an edit into the kept copy of a group message. Never raises.

    No check of /monitor or /optout: turning either on deletes the rows, so only
    a copy that should exist can match. Never raises, for the reason capture
    does not: the error handler would answer the edit.
    """
    text = message.text or message.caption or ""
    database = bot_data.get(DB_KEY)
    if message.chat.type == ChatType.PRIVATE or not text or not isinstance(database, Database):
        return False
    await archives.edited(message, bot_data, database, text)
    attachment = detect_attachment(message)
    try:
        async with database.session() as db:
            changed = await chatter.edit(
                db,
                message.chat_id,
                message.message_id,
                window.clip(text, attachment.kind if attachment else None),
            )
    except SQLAlchemyError as exc:
        log.warning("chatter_edit_failed", chat_id=message.chat_id, error=str(exc)[:200])
        return False
    return changed > 0


async def throttled(message: Message, bot_data: dict[str, Any]) -> bool:
    """True, having told the sender, when they are over the rate limit.

    Shared by everything that spends a completion on someone's behalf: a
    message, /retry and /remind all draw on the same upstream pool.
    """
    limiter = bot_data.get(LIMITER_KEY)
    user_id = message.from_user.id if message.from_user else None
    if limiter is None or user_id is None:
        return False
    wait = cast(RateLimiter, limiter).check(user_id)
    if wait is None:
        return False
    # No user ID: nothing reads it, and the log outlives /forgetme.
    log.info("rate_limited", chat_id=message.chat_id, wait=round(wait))
    await reply(message, RATE_LIMITED.format(seconds=_humanise(wait)))
    return True


async def respond(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return

    # An attachment arrives with its prompt in the caption rather than the text.
    prompt = message.text or message.caption or ""
    attachment = detect_attachment(message)
    if not prompt and attachment is None:
        return

    bot = context.bot
    bot_data = context.application.bot_data
    albums = albums_of(bot_data)
    if albums.answered(message):
        # Read with the rest of its album, from the queue this came out of.
        log.info("album_item_joined", chat_id=message.chat_id)
        return
    if not addresses_bot(message, bot.id, bot.username):
        # For a minute, in case the caption that calls the bot is on a later one.
        albums.note(message)
        # Logged rather than dropped silently. A group message that arrives but
        # is not for the bot looks identical, in the logs, to one Telegram never
        # delivered at all. That ambiguity cost a debugging session: privacy
        # mode withholds plain @mentions, so the update never existed.
        #
        # An ignored message carrying a file is logged at info, not debug.
        # Someone sends a document and gets silence, which is far more
        # surprising than ordinary group chatter going unanswered, and at the
        # default log level a debug line is invisible exactly when it is needed.
        level = log.info if attachment is not None else log.debug
        level(
            "group_message_ignored",
            chat_id=message.chat_id,
            chat_type=message.chat.type,
            attachment=attachment.kind.value if attachment else None,
            has_entities=bool(message.entities or message.caption_entities),
            is_reply=message.reply_to_message is not None,
            bot_username=bot.username,
            hint=(
                "a file was sent but the message did not mention or reply to the bot"
                if attachment is not None
                else None
            ),
        )
        _count_traffic(message, bot_data, len(prompt))
        await _capture(message, bot_data, prompt, attachment)
        if allowlisted_group(message, bot_data):
            await archives.keep(message, bot_data, bot_data.get(DB_KEY), prompt)
        return

    log.info(
        "chat_message",
        chat_id=message.chat_id,
        chat_type=message.chat.type,
        chars=len(prompt),
        attachment=attachment.kind.value if attachment else None,
    )
    if allowlisted_group(message, bot_data):
        await archives.keep(message, bot_data, bot_data.get(DB_KEY), prompt)
    addressed = bot_data.get(ADDRESSED_KEY)
    if isinstance(addressed, dict):
        addressed[message.chat_id] = message.date

    # Before the rate limit, so an album is one message to it and one refusal.
    album: Album | None = None
    if attachment is not None and attachment.kind is Kind.IMAGE:
        gathered = await albums.gather(message, context.application.update_queue)
        if gathered is not None:
            message, album = gathered
            prompt = message.caption or ""
            if len(album.photos) < 2 and not album.videos:
                album = None

    if await throttled(message, bot_data):
        return

    # On before anything slow, and kept on until the reply starts to appear. One
    # action lasts about five seconds and a searched reply measured 35 to 65, so
    # sending a single one left the chat silent for most of a slow turn.
    async with TypingIndicator(
        lambda: bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
    ) as typing:
        await _answer(
            message,
            bot_data,
            bot_id=bot.id,
            prompt=prompt,
            attachment=attachment,
            typing=typing,
            bot_username=bot.username,
            album=album,
        )


async def _abandon(task: asyncio.Task[Any]) -> None:
    """Cancel a side task the turn no longer needs, and let it finish quietly."""
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@dataclass(frozen=True)
class _Turn:
    """Who serves a turn and in what voice, settled before anything is generated.

    Shared by a message and by /retry, so the two cannot drift apart on the
    pin, the budget, search or the persona.
    """

    chain: ModelChain
    past: list[StoredMessage]
    pinned: str | None
    # Only ever true for a catalogue pin: a configured entry's image support is
    # LLM_VISION_MODELS' business, and stays that way.
    pin_reads_images: bool
    wall: Wall
    searches: bool
    # A preset key, the chat's own written voice, or None for the default.
    persona: str | Custom | None
    # The chat's /remember note, rendered, or None when nothing is kept.
    memories: str | None
    # Pictures this chat has had drawn today (UTC), from usage rows, so a
    # deploy resets nothing. 0 when pictures are off, since nothing reads it.
    images_today: int
    # The same for pictures Claude drew with code, which have a cap of their own.
    drawings_today: int
    # A monitored group's kept messages, oldest first; None when not monitored,
    # which is different from monitored with nothing kept: only the first
    # leaves the history budget alone.
    chatter: list[Chatter] | None
    # The model the message asked for by name, leading this turn only (Phase
    # 29), or None. When set it has replaced the pin, so `pinned` is None
    # unless the name was the pin's.
    named: str | None = None
    # Whether Claude entries were given the effort "think hard" asks for (Phase
    # 48). Which model leads is settled later: a link or a file may change it.
    hard: bool = False


async def _answer(
    message: Message,
    bot_data: dict[str, Any],
    *,
    bot_id: int,
    prompt: str,
    attachment: Attachment | None,
    typing: TypingIndicator,
    bot_username: str | None = None,
    album: Album | None = None,
) -> None:
    """Everything after deciding to answer, run with the typing indicator on.

    Split from `respond` so the indicator can wrap all of it. `typing` is
    stopped just before the first message of the reply is sent.
    """
    database = cast(Database, bot_data[DB_KEY])

    # The sender's role may cost a getChatMember round trip (about 120 ms on a
    # cache miss), so it runs beside _prepare rather than before it.
    started = time.monotonic()
    speaking = asyncio.create_task(speaker_label(message, bot_data))
    quote = extract_quote(message, bot_id)
    # Read before anything is added to the prompt: the message's own links,
    # and only when Claude would read them (LLM_WEB_FETCH).
    links, unseen_links = readable_links(message, bot_data, bot_id)

    # The member's words, before the bot adds any marker of its own: never in
    # the bot's labels (chat/defuse.py), stored and sent alike.
    prompt = defuse(prompt)
    question = prompt
    try:
        turn = await _prepare(
            message,
            bot_data,
            opening=names.opening_name(prompt, bot_username),
            hard=asks_to_think_hard(prompt),
        )
    except BaseException:
        await _abandon(speaking)
        raise
    if turn is None:
        await _abandon(speaking)
        return
    prepared = time.monotonic()
    speaker = await speaking
    log.info(
        "turn_prepared",
        chat_id=message.chat_id,
        prepare_ms=round((prepared - started) * 1000),
        speaker_wait_ms=round((time.monotonic() - prepared) * 1000),
    )
    chain, pinned = turn.chain, turn.pinned
    if quote is not None and quote.from_bot and _in_another_voice(message, turn):
        quote = replace(quote, other_voice=True)

    image_url: str | None = None
    document_url: str | None = None
    whole: bytes | None = None
    box = await _workspace_for(message, bot_data, chain, turn)
    holder = message
    author: User | None = None
    if attachment is None and (found := replied_file(message)) is not None:
        holder, attachment = found
        author = holder.from_user
        own = author is not None and author.id == bot_id
        is_image = attachment.kind is Kind.IMAGE
        if box is not None and box.replied and not is_image:
            attachment = None  # Already in the sandbox this turn opens.
        elif (
            not is_image
            and author != message.from_user
            and await _opted_out(bot_data, message.chat_id, author)
        ):
            prompt = f"{prompt}\n\n{_not_opened(attachment, 'its sender opted out')}".strip()
            attachment = None
        if is_image:
            album = await _replied_album(message, holder, bot_data)
        # Whose it was as a flag, never an ID: the bot's own picture to change,
        # or someone's file to read.
        log.info(
            "replied_image_used" if is_image else "replied_file_used",
            chat_id=message.chat_id,
            own=own,
            kind="photo" if holder.photo else "file",
            read=attachment is not None,
        )
    extracted: Extracted | None = None
    pictures: _Pictures | None = None
    if album is not None:
        read_album = await _read_album(
            message,
            album,
            replied=holder if holder is not message else None,
            edits=bot_data.get(IMAGES_KEY) is not None,
        )
        if isinstance(read_album, str):
            await reply(message, f"Sorry, {read_album}.")
            return
        pictures = read_album
        # The first photo stands for them in what follows, until they are sent.
        extracted = Extracted(image_data_url=pictures.parts[1]["image_url"]["url"])
    elif attachment is not None:
        extracted = await _read_attachment(holder, attachment)
        refused = extracted.error
        if refused is None and extracted.text is None and extracted.document_data_url is not None:
            listing = bot_data.get(CATALOGUE_KEY)
            files = listing.file_models() if isinstance(listing, Catalogue) else frozenset()
            if not chain.reading_files(files).reads_files():
                refused = NO_DOCUMENT_READER
        if refused is not None:
            if holder is message or attachment.kind is Kind.IMAGE:
                await reply(message, f"Sorry, {refused}.")
                return
            prompt = f"{prompt}\n\n{_not_opened(attachment, refused)}".strip()
            attachment = None
    if attachment is not None and extracted is not None:
        if extracted.image_data_url:
            vision = cast(list[str], bot_data.get(VISION_KEY) or [])
            if turn.pin_reads_images and pinned is not None:
                # The catalogue says this one takes images, so the filter must
                # not strip it. Without this /modellist marks a model "images",
                # the user pins it, and every photo silently goes elsewhere.
                vision = [pinned, *vision]
            try:
                chain = chain.restricted_to(vision)
            except ValueError:
                await reply(message, NO_VISION)
                return
            if pinned is not None and pinned not in chain.chain:
                # An answer beats a refusal, so the pin loses to the filter.
                # It is invisible to the user, so it must not be invisible in
                # the log as well.
                log.info(
                    "pin_dropped_for_image",
                    chat_id=message.chat_id,
                    pinned=pinned,
                    detail="pinned model does not accept image input",
                )
            if turn.named is not None and turn.named not in chain.chain:
                log.info(
                    "named_dropped_for_image",
                    chat_id=message.chat_id,
                    named=turn.named,
                    detail="named model does not accept image input",
                )
            image_url = extracted.image_data_url
            prompt = prompt or (DEFAULT_ALBUM_PROMPT if pictures else DEFAULT_IMAGE_PROMPT)
            # History records that an image was here, not the image itself:
            # re-sending it every turn would be enormous and pointless.
            described = pictures.described if pictures else in_label(attachment.filename)
            prompt = f"{prompt}\n\n{IMAGE_MARKER} {described}]"
        else:
            if extracted.document_data_url is not None:
                # Phase 25: the PDF whole, to the attempts whose models can
                # read one. The rest read the text this turn carries anyway.
                listing = bot_data.get(CATALOGUE_KEY)
                files = listing.file_models() if isinstance(listing, Catalogue) else frozenset()
                chain = chain.reading_files(files)
                document_url = extracted.document_data_url
            whole = extracted.whole
            prompt = prompt or DEFAULT_FILE_PROMPT
            header = _file_header(attachment, extracted)
            if holder is not message and _shown_already(
                message, bot_data, turn, f"{prompt}\n\n{header}", extracted.text
            ):
                header = _file_header(attachment, extracted, shown=True)
            prompt = f"{prompt}\n\n{header}"

    chain = _offer_tools(chain, bot_data, turn)

    user_content = conversation.render_user_content(prompt, speaker, quote)
    # The links note rides the turn as sent, never as stored: it is only a cue
    # for Claude to fetch. Counted in the budget here, and taken off the sent
    # turn below unless Claude reads this turn.
    note = links_note(unseen_links) if unseen_links else None
    box_note = workspace_note(box.names) if box is not None else None
    sent_content = _with_note(_with_note(user_content, note), box_note)
    chatter_note = _chatter_for(message, turn, before=message.message_id)
    # Drop the quote only when the window the model is sent already carries
    # it. Assuming a reply to the bot is always in history is wrong precisely
    # when quoting matters most: the window has scrolled past the message
    # being replied to. The window, not the rows loaded: those reach days
    # further back than the ~100 messages sent, so until 2026-09-23 a reply
    # to one of them lost its quote and the model saw neither.
    if quote is not None:
        floor = _floor(
            message.chat_id, bot_data, turn, turn.past, sent_content, chatter_text=chatter_note.text
        )
        shown = _sent_whole(turn, floor)
        if not quote.partial and conversation.already_in_history(defuse(quote.text), shown):
            quote = None
            user_content = conversation.render_user_content(prompt, speaker, None)
            sent_content = _with_note(_with_note(user_content, note), box_note)
    composed = await _compose(
        message.chat_id,
        bot_data,
        turn,
        turn.past,
        sent_content,
        question=question,
        chatter_text=chatter_note.text,
    )
    payload = composed.payload
    chain = chain.with_background(composed.background)
    floor = _floor(
        message.chat_id, bot_data, turn, turn.past, sent_content, chatter_text=chatter_note.text
    )
    receipts = _receipts_for(message, composed)
    chain = _with_history(
        chain,
        bot_data,
        turn,
        message.chat_id,
        before=floor,
        receipts=receipts,
        asked_at=message.date,
    )
    chain = _with_changelog(chain, bot_data)
    asked: list[ReminderOutcome] = []
    chain = _with_reminders(chain, bot_data, message, typing, outcomes=asked)
    order = Order()
    chain = _with_drawing(chain, bot_data, message, turn, order, question_id=message.message_id)
    if links:
        # Last, once every function this turn offers is known (_link_lead).
        chain = _link_lead(message, chain, turn, links)
    if whole is not None and attachment is not None:
        opener = chain.opens_files
        chosen = turn.named is not None or pinned is not None
        if opener is None and attachment.kind is Kind.SANDBOX:
            log.info("file_not_openable", chat_id=message.chat_id, replied=holder is not message)
            if holder is message:
                await reply(message, NO_FILE_OPENER)
                return
            payload[-1] = {
                **payload[-1],
                "content": f"{payload[-1]['content']}\n\n{UNOPENED_NOTE}",
            }
        if opener is None:
            whole = None  # The start of its text is on the turn, for any model.
        elif attachment.kind is Kind.SANDBOX or not chosen:
            # Over a pin too where nothing else can open it, as a photo is.
            chain = chain.led_by(opener)
        elif chain.primary != opener:
            whole = None  # The model they chose answers, from the start of its text.
    # Only a turn with links can be read, and the note is some of them.
    read = bool(links) and claude_reads(chain)
    chain = _note_for_claude(chain, payload, note, read=read)
    chain = _enter_workspace(chain, payload, box, box_note)

    if image_url is not None:
        # The image rides on the current turn only, as content parts. The text
        # part is the built turn rather than user_content, so the date survives.
        payload[-1] = {
            "role": "user",
            "content": [
                {"type": "text", "text": str(payload[-1]["content"])},
                *(
                    pictures.parts
                    if pictures
                    else [{"type": "image_url", "image_url": {"url": image_url}}]
                ),
            ],
        }
    elif document_url is not None and attachment is not None:
        # The same for a PDF: this turn only, never stored. After the text, so
        # the note an attempt that cannot read it gets reads "the text above".
        log.info("document_attached", chat_id=message.chat_id, reads=chain.reads_files())
        payload[-1] = {
            "role": "user",
            "content": [
                {"type": "text", "text": str(payload[-1]["content"])},
                document_part(attachment.filename, document_url),
            ],
        }

    stream_enabled = bool(bot_data.get(STREAM_KEY, True))
    written: list[str] = []
    async with _sandbox(bot_data, message.chat_id, chain, written) as recording, order.turn():
        uploaded: list[tuple[str, int | None]] = []
        if whole is not None and attachment is not None:
            if await _upload(message, bot_data, payload, attachment, whole, written):
                uploaded.append((safe_name(attachment.filename), holder.message_id))
            elif attachment.kind is Kind.SANDBOX:
                await reply(message, FAILED)
                return
        generated = await _generate(
            message,
            bot_data,
            recording,
            payload,
            typing,
            stream_enabled=stream_enabled,
            receipts=receipts,
            hard=turn.hard,
        )
        if generated is None:
            return
        measured = _measure(message, generated, payload)

        async with database.session() as db:
            await history.append(
                db,
                chat_id=message.chat_id,
                role="user",
                # What became of a reminder or a picture it asked for, or the
                # next message would have the model ask again.
                content=_with_note(
                    _with_note(user_content, asked_note(asked[0]) if asked else None), order.note
                ),
                speaker=speaker,
                telegram_message_id=message.message_id,
            )
            answered = await history.append(
                db,
                chat_id=message.chat_id,
                role="assistant",
                content=generated.stored,
                model=generated.served_by,
                voice=voice_id(turn.persona),
            )
            await _record_usage(
                db,
                message,
                generated,
                measured,
                streamed=stream_enabled,
                pdf=attachment is not None and attachment.kind is Kind.PDF,
                link_read=read,
            )
        _note_link_turn(bot_data, message, links, unseen_links, read=read)

        _log_replied(
            message,
            generated,
            measured,
            payload,
            streamed=stream_enabled,
            quoted=quote is not None,
            persona=turn.persona,
            chatter_lines=chatter_note.kept,
        )
        # After the record: uploads are slow, and one that fails or is cut
        # short by a deploy must not cost the history and the bill of an
        # answer that is already on screen.
        sent = await _send_files(
            message, bot_data, generated.files, caption=generated.caption, typing=typing
        )
        await _note_lost_files(message, bot_data, answered, generated, sent)
        await _keep_workspace(
            message,
            bot_data,
            generated.workspace,
            box,
            uploaded + sent.files,
            _user_id(message),
            sent_by=(_author_id(author), uploaded),
        )


def recall_tokens(bot_data: dict[str, Any]) -> int:
    """HISTORY_RECALL_TOKENS as configured, or 0 (off) when it is not."""
    value = bot_data.get(RECALL_KEY)
    return value if isinstance(value, int) else 0


async def _prepare(
    message: Message,
    bot_data: dict[str, Any],
    *,
    notify: bool = True,
    opening: str | None = None,
    hard: bool = False,
) -> _Turn | None:
    """Read the chat's history and choices, then apply the budget and the pin.

    None when the turn cannot be served at all, having already told the user.
    With `notify` off, for a turn nobody asked for, nothing is ever said and
    past the budget nothing is served: a chime is the one turn with no one
    waiting, so it is the one the wall stops outright.

    `opening` is the word a message opened with before a comma or a colon
    (llm/names.py), passed by a message's turn only. When it names a model
    this chat can reach, that model leads this turn instead of the pin
    (Phase 29), applied here after the budget wall so it cannot pass it.

    `hard` is whether the message asked for its answer to be thought through
    (chat/depth.py): Claude's effort for this turn, over the chat's own.
    """
    # cast, not an isinstance assert: bot_data is untyped, and pinning the
    # handler to a concrete class buys nothing at runtime while making it
    # impossible to exercise with a double.
    chain = cast(ModelChain, bot_data[CHAIN_KEY])
    database = cast(Database, bot_data[DB_KEY])

    async with database.session() as db:
        past = await history.recent(db, message.chat_id)
        # Rides the session already open for history, so a pinned chat costs
        # no extra round trip on a path that is about to make a network call
        # lasting seconds. Validated here rather than cached in bot_data,
        # which would go incoherent the moment the process restarts.
        pinned = await current_pin(db, bot_data, message.chat_id, chain.chain)
        # Same session again: the budget is one indexed sum over this month.
        spent = await usage.month_to_date_cost(db)
        # Whether this chat has turned search off with /search. One primary key
        # lookup on the session already open, like the pin.
        chat_searches = await preferences.search_enabled(db, message.chat_id)
        persona = await chat_voice(db, message.chat_id)
        # How hard Claude thinks here (/effort), or None for the configured level.
        effort = await preferences.effective_claude_effort(db, message.chat_id, CHAT_EFFORTS)
        # What people here asked the bot to keep. One indexed read, bounded
        # by the cap on storing, so it is sent whole.
        kept = await memories.for_chat(db, message.chat_id)
        # Only a group allowlisted as a whole ever kept any, and a direct chat
        # has nothing unaddressed to keep.
        monitored: list[Chatter] | None = None
        if allowlisted_group(message, bot_data) and await preferences.watching(db, message.chat_id):
            monitored = await chatter.recent(db, message.chat_id, limit=window.KEEP_ROWS)
        images_today = drawings_today = 0
        if isinstance(bot_data.get(IMAGES_KEY), ImageGeneration):
            images_today = await usage.count_since(
                db, chat_id=message.chat_id, kind=IMAGE, since=_day_start()
            )
            drawings_today = await usage.count_since(
                db, chat_id=message.chat_id, kind=DRAWING, since=_day_start()
            )

    # Asked of what the chat could reach before the wall, so a name the wall
    # turns away is logged rather than read as ordinary text.
    asked_for = _asked_for(opening, chain.chain, pinned)

    # The budget is checked before the pin is honoured, because past it no
    # paid model runs at all and the pin is the most likely paid thing here.
    wall = Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0))
    if wall.reached and not notify:
        log.info("budget_wall_unprompted", chat_id=message.chat_id)
        return None
    if wall.reached:
        catalogue = cast(Catalogue, bot_data[CATALOGUE_KEY])
        free, how = await free_entries(chain.chain, catalogue)
        log.warning(
            "budget_wall_reached",
            chat_id=message.chat_id,
            spent=round(wall.spent, 4),
            limit=wall.limit,
            free_models=free,
            determined_by=how,
            dropped_pin=None if pinned is not None and is_claude(pinned) else pinned,
        )
        if pinned is not None and not is_claude(pinned):
            # A Claude pin stays: the credit pays for it, not the cash this counts.
            pinned = None
        if not free:
            # Nothing free to fall back to, so there is no honest way to serve
            # this turn without spending past the limit the operator set.
            log.error("budget_wall_no_free_chain", chat_id=message.chat_id, determined_by=how)
            await reply(message, OVER_BUDGET_NO_CHAIN.format(reset=wall.describe_reset()))
            return None

        chain = chain.restricted_to(free)
        if _claim_budget_notice(bot_data, message.chat_id):
            await reply(message, OVER_BUDGET_NOTICE.format(reset=wall.describe_reset()))

    pin_reads_images = False

    named: str | None = None
    if asked_for is not None:
        reachable = asked_for in chain.chain or asked_for == pinned
        log.info(
            "model_by_name",
            chat_id=message.chat_id,
            model=asked_for,
            applied=reachable,
            # Past the wall a paid model is not reachable, by name or by pin.
            reason=None if reachable else "budget",
            overrode_pin=reachable and pinned is not None and pinned != asked_for,
        )
        if reachable:
            named = asked_for
            if named != pinned:
                # This turn only: the stored pin is untouched, and leads the next.
                pinned = None
                chain = chain.led_by(named)

    if pinned is not None and pinned in chain.chain:
        # Pin first, then the vision filter below. A pin changes which model
        # is tried first and nothing else: retry then fallback, the batching
        # cap and the quota wall all keep working on the reordered list.
        chain = chain.led_by(pinned)
    elif pinned is not None and is_claude(pinned):
        # A Claude model the chain does not list (Phase 42). The whole chain
        # stays beneath it, the configured Claude entry included: when
        # OpenRouter cannot be paid, that entry is all there is to fall back on.
        read = next((m for m in claude_models(bot_data) if m.entry == pinned), None)
        pin_reads_images = read is None or read.images
        chain = chain.headed_by(pinned, chain.chain)
    elif pinned is not None and isinstance(bot_data.get(CATALOGUE_KEY), Catalogue):
        # A catalogue pin, which is in no chain at all, so it is prepended
        # over the free entries only. At most one paid attempt per turn.
        catalogue = cast(Catalogue, bot_data[CATALOGUE_KEY])
        # Whether it reads images is a property of the model, and no setting
        # describes it: LLM_VISION_MODELS lists chain entries. Asked here, off
        # the same cached listing the pin was just validated against.
        try:
            offered = await catalogue.model_by_id(pinned)
            pin_reads_images = offered is not None and offered.accepts_images
        except CatalogueUnavailable:
            pin_reads_images = False
        free, how = await free_entries(chain.chain, catalogue)
        # Free entries only beneath a pin, as before Phase 17: the chat chose
        # this model, and a Claude head would put it second, where it rarely
        # runs. free_entries keeps Claude entries for the cash wall's sake.
        # While the account cannot pay for the pin, Claude answers in its place
        # rather than the free chain.
        if not chain.funds.stands(pinned):
            free = [model for model in free if not is_claude(model)]
        log.info(
            "catalogue_pin_applied",
            chat_id=message.chat_id,
            pinned=pinned,
            beneath=free,
            determined_by=how,
        )
        chain = chain.headed_by(pinned, free)

    # Last, so whatever leads here is what will really be asked first: the link
    # rule and the notes for Claude both read the head. A pin is left out for
    # this turn only, and leads again once the account can pay for it.
    chain = chain.without_walled()

    # Named for the chat: an OpenRouter request names the chat's session, so
    # it stays on the provider holding its cache, and a Claude reply can say
    # why it missed the cache.
    chain = chain.for_chat(message.chat_id)
    if effort is not None:
        chain = chain.with_claude_effort(effort)
    deeper = bot_data.get(THINK_HARD_KEY)
    if hard := hard and isinstance(deeper, str):
        usual, chain = chain, chain.thinking_hard(deeper)
        hard = chain is not usual
        if not hard:
            log.info("think_hard", chat_id=message.chat_id, applied=False, reason="already")

    return _Turn(
        chain=chain,
        past=past,
        pinned=pinned,
        pin_reads_images=pin_reads_images,
        wall=wall,
        searches=chat_searches,
        persona=persona,
        memories=remembered.render(kept),
        chatter=monitored,
        images_today=images_today,
        drawings_today=drawings_today,
        named=named,
        hard=hard,
    )


def out_of_funds(bot_data: dict[str, Any], *, credit: bool) -> str:
    """What a chat is told when nothing can be paid for: when the credit renews, if it does."""
    if not credit:
        return OUT_OF_FUNDS + OUT_OF_FUNDS_TOP_UP
    renews = next_credit_refresh(int(bot_data.get(CREDIT_RESET_DAY_KEY) or 1))
    return OUT_OF_FUNDS + OUT_OF_FUNDS_RENEWS.format(day=f"{renews.day} {renews:%B}")


def _asked_for(opening: str | None, chain: list[str], pinned: str | None) -> str | None:
    """The model `opening` names among the configured chain and the chat's valid pin.

    Never a literal: the names come from these IDs (llm/names.py). A word that
    names nothing reachable is ordinary text, and nothing is guessed.
    """
    if opening is None:
        return None
    reachable = [*chain, *([pinned] if pinned is not None else [])]
    return names.short_names(reachable).get(opening)


def _with_note(content: str, note: str | None) -> str:
    """The turn as sent, with the links note last, where the message's own text ends."""
    return content if note is None else f"{content}\n\n{note}"


def _note_for_claude(
    chain: ModelChain, payload: list[ApiMessage], note: str | None, *, read: bool
) -> ModelChain:
    """Leave the links note on the sent turn for Claude alone, or take it off now.

    Off at once when Claude does not read this turn. Otherwise it stays, and
    the chain takes it out of any attempt on another model (`for_claude_only`),
    so a failover after Claude refuses or fails never sees it either.
    """
    if note is None:
        return chain
    part = f"\n\n{note}"
    if not read:
        payload[:] = without_last_copies(payload, (part,))
        return chain
    return chain.for_claude_only((part,))


def claude_reads(chain: ModelChain) -> bool:
    """Whether this turn goes to Claude first with the fetch tool beside it.

    Claude at the head, led there for a link, pinned or asked for by name; a
    function that carries the server tools; and the credit wall down. The
    only turn the links note is any use on (Phase 29).
    """
    return is_claude(chain.primary) and chain.carries_server_tools and not chain.credit.stands()


def _link_lead(
    message: Message, chain: ModelChain, turn: _Turn, links: list[str], *, retry: bool = False
) -> ModelChain:
    """Led by the chain's first Claude entry, so a link on the turn can be read (Phase 29).

    Only Claude reads a page (web_fetch, behind LLM_WEB_FETCH), so a message
    carrying a link it could read goes to Claude first rather than to a model
    that can only guess at it. Not when the chat pinned a model or the message
    named one: a choice someone made wins. Not past the credit wall, when the
    turn runs as usual, and not when the turn offers no function that carries
    the fetch tool (set_reminder alone does not), since Claude would then
    answer without reading.
    The link itself is never logged: it may carry a token.
    """
    claude = next((model for model in chain.chain if is_claude(model)), None)
    reason: str | None = None
    if turn.named is not None:
        reason = "named"
    elif turn.pinned is not None:
        reason = "pin"
    elif claude is None:
        reason = "no claude"
    elif chain.credit.stands():
        reason = "credit"
    elif not chain.carries_server_tools:
        reason = "no tools"
    log.info(
        "link_turn",
        chat_id=message.chat_id,
        links=len(links),
        led=reason is None,
        model=claude if reason is None else None,
        reason=reason,
        # A /retry of a link turn leads again: count first answers without it.
        retry=retry,
    )
    if reason is not None or claude is None:
        return chain
    return chain.led_by(claude)


def _day_start() -> dt.datetime:
    """Midnight UTC today, which is when the daily picture cap starts again."""
    return dt.datetime.now(tz=dt.UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def _window_starts(bot_data: dict[str, Any]) -> dict[int, int]:
    """Each chat's held window start, by chat ID."""
    return cast(dict[int, int], bot_data.setdefault(WINDOW_STARTS_KEY, {}))


def _floor(
    chat_id: int,
    bot_data: dict[str, Any],
    turn: _Turn,
    past: list[StoredMessage],
    content: str,
    *,
    chatter_text: str | None,
    unprompted: bool | str = False,
    today: dt.date | None = None,
) -> int | None:
    """The first history row this turn will send, as `_compose` will build it."""
    cap = _chime_cap(bot_data, unprompted)
    return conversation.window_floor(
        past,
        content,
        token_budget=cast(int, bot_data[BUDGET_KEY]),
        today=today or dt.datetime.now(tz=dt.UTC).date(),
        persona=turn.persona,
        memories=turn.memories,
        chatter=chatter_text,
        chatter_reserve=window.TOKEN_CAP if turn.chatter is not None else 0,
        recall_reserve=0 if cap is not None else recall_tokens(bot_data),
        unprompted=unprompted,
        history_cap=cap,
        held=_window_starts(bot_data).get(chat_id),
    )


def _chime_cap(bot_data: dict[str, Any], unprompted: bool | str) -> int | None:
    """A chime's history allowance, or None for the ordinary window.

    In 30 days to 2026-12-02, 0 of 63 chimes read the cache: the gates keep a
    chime out of the ten minutes after a reply, so it never lands while a
    cache is warm, and the full window cost about 9,700 prompt tokens for a
    reply of two sentences. A capped chime recalls nothing either: recall's
    block alone would give back much of the saving.
    """
    value = bot_data.get(CHIME_HISTORY_KEY)
    return value if unprompted and isinstance(value, int) else None


async def _compose(
    chat_id: int,
    bot_data: dict[str, Any],
    turn: _Turn,
    past: list[StoredMessage],
    content: str,
    *,
    question: str,
    chatter_text: str | None,
    before: int | None = None,
    unprompted: bool | str = False,
) -> conversation.Composed:
    """The payload for a turn, with older conversation recalled (Phase 15).

    Where the window starts is settled first, since what recall finds never
    moves it, and only what lies before it is searched: searched first and
    trimmed after, a topic being discussed today filled every candidate with
    today's rows and recalled nothing older. `before` bounds it further, for
    /retry, whose question is already stored. Local and free: SQLite's own
    full-text index, never a model.
    """
    cap = _chime_cap(bot_data, unprompted)
    reserve = 0 if cap is not None else recall_tokens(bot_data)
    today = dt.datetime.now(tz=dt.UTC).date()
    chatter_reserve = window.TOKEN_CAP if turn.chatter is not None else 0
    found: recollection.Found | None = None
    words = recollection.terms(question) if reserve else []
    if words:
        floor = _floor(
            chat_id,
            bot_data,
            turn,
            past,
            content,
            chatter_text=chatter_text,
            unprompted=unprompted,
            today=today,
        )
        bounds = [bound for bound in (floor, before) if bound is not None]
        database = cast(Database, bot_data[DB_KEY])
        async with database.session() as db:
            exchanges = await recall.search(
                db, chat_id, words, before=min(bounds) if bounds else None
            )
            noted = await notes.search(db, chat_id, words, before_day=today)
        found = recollection.Found(
            words=tuple(words), exchanges=tuple(exchanges), notes=tuple(noted)
        )
    composed = conversation.compose(
        past,
        content,
        token_budget=cast(int, bot_data[BUDGET_KEY]),
        today=today,
        persona=turn.persona,
        memories=turn.memories,
        chatter=chatter_text,
        chatter_reserve=chatter_reserve,
        recalled=found,
        recall_reserve=reserve,
        unprompted=unprompted,
        history_cap=cap,
        held=_window_starts(bot_data).get(chat_id),
    )
    if composed.before:
        log.info("voice_changed_before", chat_id=chat_id, messages=composed.before)
    if cap is None and composed.first_id is not None:
        _window_starts(bot_data)[chat_id] = composed.first_id
    if found is not None:
        # Counts only: never the words searched for, which are what someone said.
        log.info(
            "recalled",
            chat_id=chat_id,
            found=len(found.exchanges),
            sent=composed.recall.sent,
            notes=composed.recall.notes,
            tokens=composed.recall.tokens,
        )
    return composed


def _receipts_for(message: Message, composed: conversation.Composed) -> Receipts:
    """This turn's numbered exchanges, linkable only where the chat has message links."""
    receipts = Receipts(link_base(message.chat_id, message.chat.type))
    receipts.add(composed.recall.receipts)
    return receipts


def _with_history(
    chain: ModelChain,
    bot_data: dict[str, Any],
    turn: _Turn,
    chat_id: int,
    *,
    before: int | None,
    receipts: Receipts | None = None,
    asked_at: dt.datetime | None = None,
) -> ModelChain:
    """Let the model ask to search this chat's older messages (Phase 22), when recall is on.

    Not past the budget: a search is an extra completion. `before` is the
    first row this turn's window carries, so a find is only what the model
    cannot already see. Opted-out members are never found (db/recall.search).
    A chat that keeps its messages for good (Phase 51) has those searched too,
    up to `asked_at`, for a Claude entry alone.
    """
    listing = bot_data.get(CATALOGUE_KEY)
    if not recall_tokens(bot_data) or turn.wall.reached or not isinstance(listing, Catalogue):
        return chain
    database = cast(Database, bot_data[DB_KEY])

    async def said(
        db: AsyncSession, request: HistoryRequest, person: str, words: list[str]
    ) -> str | None:
        """What one person said: about `words` when any are found, or over the whole time."""
        labels = recollection.labels_for(person, await recall.speakers(db, chat_id))
        # Their own name among the words finds them mentioned, not speaking.
        own = recollection.names_in(labels)
        words = [word for word in words if word not in own]
        exchanges = (
            await recall.search(
                db,
                chat_id,
                words,
                before=before,
                since=request.since,
                until=request.until,
                labels=labels,
            )
            if labels and words
            else []
        )
        log.info(
            "history_search_person",
            matched=len({recall.speaker_id(label) for label in labels}),
            words=len(words),
            exchanges=len(exchanges),
        )
        if exchanges:
            # No daily notes: those name no one.
            return numbered(recollection.Found(words=tuple(words), exchanges=tuple(exchanges)))
        if not labels:
            return None
        return recollection.said_block(
            await recall.said_by(
                db, chat_id, labels, before=before, since=request.since, until=request.until
            ),
            missed=bool(words),
        )

    def numbered(found: recollection.Found) -> str | None:
        # Numbered after the turn's own, so a mark names one exchange only.
        found_block = recollection.block(
            found,
            floor=before,
            cap=recollection.TOKEN_CAP,
            notes_cap=recollection.TOKEN_CAP,
            start=receipts.next_number if receipts is not None else 1,
            voice=voice_id(turn.persona),
        )
        if receipts is not None:
            receipts.add(found_block.receipts)
        return found_block.text

    async def search(request: HistoryRequest) -> str | None:
        words = recollection.terms(request.query) if request.query else []
        async with database.session() as db:
            if request.person:
                return await said(db, request, request.person, words)
            exchanges = await recall.search(
                db, chat_id, words, before=before, since=request.since, until=request.until
            )
            noted = await notes.search(
                db,
                chat_id,
                words,
                since=request.since,
                until=request.until,
                before_day=dt.datetime.now(tz=dt.UTC).date(),
            )
            # A name and nothing else: whoever asked wants to know about that
            # person, so what they said comes too. Asked about someone else,
            # Fable searched the name and left `person` out (2026-12-16).
            labels = recollection.named_by(words, await recall.speakers(db, chat_id))
            own = (
                recollection.said_block(
                    await recall.said_by(
                        db, chat_id, labels, before=before, since=request.since, until=request.until
                    ),
                    cap=recollection.PERSON_TOKEN_CAP - recollection.TOKEN_CAP,
                )
                if labels
                else None
            )
        mentioned = numbered(
            recollection.Found(words=tuple(words), exchanges=tuple(exchanges), notes=tuple(noted))
        )
        return "\n".join(part for part in (own, mentioned) if part) or None

    older = archives.searcher(
        bot_data,
        database,
        chat_id,
        before=asked_at or dt.datetime.now(tz=dt.UTC),
        receipts=receipts,
    )
    return chain.with_history(search, listing.tool_models(), archive=older)


def _with_changelog(chain: ModelChain, bot_data: dict[str, Any]) -> ModelChain:
    """Let the model read what changed in the bot (Phase 36), whenever the catalogue is loaded.

    Past the budget too: reading costs nothing, and the answer after it goes
    to whatever the turn may use. The same on /retry, since reading twice
    changes nothing.
    """
    listing = bot_data.get(CATALOGUE_KEY)
    if not isinstance(listing, Catalogue):
        return chain
    return chain.with_changelog(changes.model_text, listing.tool_models())


def _with_reminders(
    chain: ModelChain,
    bot_data: dict[str, Any],
    message: Message,
    typing: TypingIndicator,
    *,
    redo: bool = False,
    redone_message_id: int | None = None,
    outcomes: list[ReminderOutcome] | None = None,
) -> ModelChain:
    """Let the model set a reminder for the person asking (Phase 33).

    Past the budget too, like /remind: the request is then read by a free
    model, or refused with the reason in the note when there is none. Apart
    from _offer_tools because the setter is bound to the message and the
    typing indicator, which the confirmation stops. With `redo` (/retry) it
    stays offered and sets nothing, so the redone answer cannot set a second
    one, nor claim it has no way to set one at all; `redone_message_id` is
    the redone question's, so the note can say whether its reminder is waiting.
    What came of a request goes into `outcomes`, for the stored question.
    """
    listing = bot_data.get(CATALOGUE_KEY)
    if not isinstance(listing, Catalogue):
        return chain
    # Here rather than at the top: handlers/reminders.py imports this module.
    from gptbot.handlers.reminders import setter_for

    setter = setter_for(message, bot_data, typing, redo=redo, redone_message_id=redone_message_id)

    async def noting(request: str) -> ReminderOutcome:
        outcome = await setter(request)
        if outcomes is not None:
            outcomes.append(outcome)
        return outcome

    return chain.with_reminders(noting, listing.tool_models())


def _with_drawing(
    chain: ModelChain,
    bot_data: dict[str, Any],
    message: Message,
    turn: _Turn,
    order: Order,
    *,
    question_id: int | None,
) -> ModelChain:
    """Let Claude draw a picture the image model cannot be paid for (Phase 45).

    Apart from _offer_tools because the drawing is bound to the message it
    answers and to the question stored for it, whose note `order` carries.
    """
    # Here rather than at the top: handlers/drawing.py imports this module.
    from gptbot.handlers import drawing

    drawer = drawing.drawer_for(
        message, bot_data, order, made_today=turn.drawings_today, question_id=question_id
    )
    return chain if drawer is None else chain.with_drawing(drawer)


def _offer_tools(chain: ModelChain, bot_data: dict[str, Any], turn: _Turn) -> ModelChain:
    """Search and pictures, composed last, over whatever the pin, the budget and any filter left.

    Past the budget nothing searches: a search is spend like any other, even
    when a free model asks for it. Nor does it in a chat that turned it off,
    which can narrow LLM_WEB_SEARCH but never widen it. Which models can call
    tools is read from memory, never fetched on a turn.

    Pictures are offered whenever LLM_IMAGE_MODEL is set, but past the budget
    or the day's cap none is drawn: the function stays, and the model is told
    why when it asks. Withdrawn instead, a model with pictures in its history
    could claim it cannot draw, or describe one it never made.
    """
    listing = bot_data.get(CATALOGUE_KEY)
    if not isinstance(listing, Catalogue):
        return chain
    search = bot_data.get(SEARCH_KEY)
    if isinstance(search, WebSearch) and turn.searches and not turn.wall.reached:
        chain = chain.with_search(search, listing.tool_models())
    images = bot_data.get(IMAGES_KEY)
    if isinstance(images, ImageGeneration):
        cap = bot_data.get(IMAGE_CAP_KEY)
        withheld: Withheld | None = None
        if turn.wall.reached:
            withheld = "budget"
        elif isinstance(cap, int) and turn.images_today >= cap:
            withheld = "limit"
        chain = chain.with_images(images, listing.tool_models(), withheld=withheld)
    if bot_data.get(MARKS_KEY):
        # Past the budget too: the bot draws the marks itself.
        chain = chain.with_marks()
    return chain


@dataclass(frozen=True)
class _Generated:
    """A reply that reached the chat: its text, who wrote it, and its usage."""

    answer: str
    served_by: str | None
    tokens: TokenUsage | None
    citations: tuple[Citation, ...]
    # Which provider OpenRouter routed the answering request to. A prompt
    # cache lives with one provider, so this is what tells a routing miss from
    # an expired cache. Logged only: a provider name never reaches a chat.
    provider: str | None = None
    # The picture the turn drew, already in the chat and its cost recorded.
    image: GeneratedImage | None = None
    # Files code execution wrote for the answer, as Files API IDs, sent once
    # the turn is on record. Never stored.
    files: tuple[str, ...] = ()
    # The sandbox the answer ran code in, for a follow-up (Phase 43).
    workspace: Workspace | None = None
    # Why the answering request stopped. None for a stream that was cut off
    # before its final frame, which the reply's own note already says.
    finish_reason: str | None = None

    @property
    def stored(self) -> str:
        """The answer as history keeps it: a picture or a file is a note, never the bytes.

        A file is noted only when it is the whole reply (FILE_NOTE).
        """
        notes = [sent_note(self.image)] if self.image is not None else []
        if not self.answer and self.files:
            notes.append(FILE_NOTE)
        return "\n\n".join([*notes, self.answer] if self.answer else notes)

    @property
    def caption(self) -> str | None:
        """The model tag, as HTML, for the first file of a reply that is only files.

        A reply with words carries the tag under them. Without words, nothing
        else would say which model answered.
        """
        if self.answer or not self.served_by:
            return None
        return to_html(model_tag(self.served_by).strip())


async def _send_image(
    message: Message, bot_data: dict[str, Any], image: GeneratedImage, typing: TypingIndicator
) -> None:
    """Record what the picture cost, then send it as a reply to the message.

    A photo the bot only drew marks on cost nothing, so it has no row.

    Recorded first, because it was billed whatever happens next: a photo that
    Telegram refuses still counts against the budget and the day's cap. A
    refusal propagates, so the turn fails with nothing stored, rather than an
    answer arriving that talks about a picture nobody received.
    """
    if not image.marked:
        database = cast(Database, bot_data[DB_KEY])
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=message.chat_id,
                model=image.model,
                prompt_tokens=image.prompt_tokens,
                completion_tokens=image.completion_tokens,
                cost=image.cost,
                streamed=False,
                kind=IMAGE,
            )
    # The picture is the first message of the reply, so it clears the indicator.
    await typing.stop()
    await reply_photo(message, image.data)
    log.info(
        "image_sent",
        chat_id=message.chat_id,
        model=image.model,
        edit=image.edited,
        marked=image.marked,
        size_bytes=len(image.data),
        cost_usd=image.cost,
    )


def _folds(message: Message, bot_data: dict[str, Any]) -> bool:
    """Whether a long answer here may fold its tail behind a tap (Phase 27).

    Groups only: a direct chat asked for the whole answer and nobody else is
    scrolling past it. Off unless REPLY_FOLD is set.
    """
    return bool(bot_data.get(FOLD_KEY, False)) and message.chat.type in (
        ChatType.GROUP,
        ChatType.SUPERGROUP,
    )


def _rich(bot_data: dict[str, Any]) -> bool:
    """Whether a reply carrying maths may go out as a rich message (Phase 39, RICH_MATH)."""
    return bool(bot_data.get(RICH_KEY, False))


def _rich_replies(bot_data: dict[str, Any]) -> bool:
    """Whether a table, a long reply and /compare go out rich (Phase 40f, RICH_REPLIES)."""
    return bool(bot_data.get(RICH_REPLIES_KEY, False))


@dataclass(frozen=True)
class _RichReply:
    """A reply as rich Markdown, why it goes rich, and how many formulas it carries."""

    markdown: str
    formulas: int
    # "long", "table" or "maths", the first that applies: the `rich_sent` reason.
    reason: str


def _rich_markdown(
    answer: str,
    footer: str,
    tag: str,
    *,
    maths_on: bool = True,
    replies: bool = False,
    long: bool = False,
) -> _RichReply | None:
    """The reply as rich Markdown, or None when nothing calls for one or it is too long for one.

    Maths calls for one under RICH_MATH (`maths_on`); under RICH_REPLIES
    (`replies`, Phase 40f) so do a table and an answer `long` enough for
    several ordinary messages. Whatever the reason, the same conversion, so
    prices stay prices. Only the answer is converted. The footers are the
    bot's own Markdown, and their links may hold a dollar sign that must not
    be escaped.
    """
    if not (maths_on or replies):
        return None
    converted = maths.convert(answer)
    if replies and long:
        reason = "long"
    elif replies and maths.has_table(answer):
        reason = "table"
    elif maths_on and converted.formulas:
        reason = "maths"
    else:
        return None
    whole = converted.markdown + footer + tag
    if len(whole) > MAX_RICH_CHARS:
        return None
    return _RichReply(markdown=whole, formulas=converted.formulas, reason=reason)


def _several_messages(shown: str) -> bool:
    """Whether `shown` would go out as more than one ordinary message."""
    return len(split_for_render(shown, to_html)) > 1


async def _send_answer(
    message: Message,
    answer: str,
    footer: str,
    tag: str,
    *,
    fold: bool,
    rich: bool = False,
    replies: bool = False,
    preview: str | None = None,
) -> None:
    """Send a finished answer, `footer` and `tag` under it, folded where it may be.

    `preview` is the main source of a searched answer, previewed small on
    the message that carries it; every other message has no preview
    (`link_preview`, Phase 40e).

    A fold is one message (`fold_html`), whose plain-text fallback is the
    whole text. Otherwise the source is split, then each chunk converted:
    splitting the HTML would cut between a tag pair and Telegram would reject
    both. split_for_render bounds the *rendered* length, not the source
    length, since escaping can grow text 5x, and reply_html carries the
    un-rendered source too, so a chunk Telegram still refuses (unparseable,
    or too long after all) goes out as plain text instead of being lost.

    A rich message goes first and is never folded: maths under `rich`
    (RICH_MATH), and under `replies` (RICH_REPLIES) a table or an answer that
    would split, which goes out whole as one message instead.
    """
    shown = answer + footer + tag
    upgraded = _rich_markdown(
        answer,
        footer,
        tag,
        maths_on=rich,
        replies=replies,
        long=replies and _several_messages(shown),
    )
    if upgraded is not None:
        try:
            await reply_rich(message, upgraded.markdown)
        except TelegramError as exc:
            # Never the reason a reply is lost: it goes out the ordinary way.
            log.warning(
                "rich_rejected", chat_id=message.chat_id, stage="send", error=str(exc)[:200]
            )
        else:
            log.info(
                "rich_sent",
                chat_id=message.chat_id,
                reason=upgraded.reason,
                streamed=False,
                formulas=upgraded.formulas,
                chars=len(upgraded.markdown),
            )
            return
    folded = fold_html(answer, footer, tag) if fold else None
    if folded is not None:
        _, as_html = await reply_html_reporting(
            message, folded, shown, link_preview_options=link_preview(preview, shown)
        )
        if as_html:
            # Only once delivered: a refused fold went out whole as plain text.
            log.info("reply_folded", chat_id=message.chat_id, streamed=False, chars=len(folded))
        return
    for source_part, rendered_part in split_for_render(shown, to_html):
        await reply_html(
            message,
            rendered_part,
            source_part,
            link_preview_options=link_preview(preview, source_part),
        )


async def _generate(
    message: Message,
    bot_data: dict[str, Any],
    chain: ModelChain,
    payload: list[ApiMessage],
    typing: TypingIndicator,
    *,
    stream_enabled: bool,
    receipts: Receipts | None = None,
    hard: bool = False,
) -> _Generated | None:
    """Run the chain and put the answer in front of the user.

    None when there is no answer worth keeping, having already said why.
    `receipts` takes the recall marks out of the answer, shown and stored
    alike, and turns them into a footer (Phase 26).
    """
    marks = receipts if receipts is not None else Receipts()
    fold = _folds(message, bot_data)
    citations: tuple[Citation, ...] = ()
    image: GeneratedImage | None = None
    files: tuple[str, ...] = ()
    workspace: Workspace | None = None
    finish_reason: str | None = None

    async def on_image(drawn: GeneratedImage) -> None:
        nonlocal image
        await _send_image(message, bot_data, drawn, typing)
        image = drawn

    if hard:
        # Only Claude entries were given the effort, so it is theirs to claim.
        hard = is_claude(chain.primary)
        reason = None if hard else "another model leads"
        log.info("think_hard", chat_id=message.chat_id, applied=hard, reason=reason)

    try:
        tokens: TokenUsage | None
        if stream_enabled:
            (
                answer,
                served_by,
                tokens,
                citations,
                provider,
                files,
                workspace,
                finish_reason,
            ) = await _stream_reply(
                message,
                chain,
                payload,
                typing,
                on_image,
                marks,
                fold=fold,
                rich=_rich(bot_data),
                replies=_rich_replies(bot_data),
                progress=bool(bot_data.get(PROGRESS_KEY, False)),
                hard=hard,
                beside=bool(bot_data.get(BESIDE_KEY, False)),
            )
        else:
            completion = await chain.complete(payload)
            answer, served_by, tokens = (
                marks.resolve(completion.text),
                completion.model,
                completion.tokens,
            )
            citations, provider = completion.citations, completion.provider
            files, workspace = completion.files, completion.workspace
            finish_reason = completion.finish_reason
            if completion.image is not None:
                await on_image(completion.image)
            if answer:
                # The sources and the tag are never part of `answer`: they are
                # the bot's own footnotes, not something the model said, so
                # they stay out of the history and out of the token count.
                # With no words (a reply that is only a file) there is nothing
                # to send, and the tag rides the file instead.
                # Off before the reply lands, or a refresh could show "typing"
                # under it.
                await typing.stop()
                ran_out = finish_reason == "length"
                if ran_out:
                    log.info(
                        "reply_ran_out", chat_id=message.chat_id, chars=len(answer), streamed=False
                    )
                await _send_answer(
                    message,
                    answer + RAN_OUT if ran_out else answer,
                    sources_footer(citations) + marks.footer(),
                    model_tag(served_by) if served_by else "",
                    fold=fold and not ran_out,
                    rich=_rich(bot_data) and not ran_out,
                    replies=_rich_replies(bot_data) and not ran_out,
                    preview=main_source(citations),
                )
    except LLMOutOfFunds as exc:
        # Before its parent: the reset it carries is only when the bot asks
        # again, so the renewal date is the honest thing to name.
        log.warning("out_of_funds_reply_sent", chat_id=message.chat_id, credit=exc.credit)
        await reply(message, out_of_funds(bot_data, credit=exc.credit))
        return None
    except LLMQuotaExhausted as exc:
        # Distinct from LLMUnavailable on purpose: the reset time is known, so
        # the user gets told when to come back instead of "try again shortly".
        log.warning("quota_reply_sent", chat_id=message.chat_id, resets_in=exc.resets_in)
        if exc.resets_in is None:
            await reply(message, QUOTA_EXHAUSTED_UNKNOWN)
        else:
            await reply(message, QUOTA_EXHAUSTED.format(when=_humanise(exc.resets_in)))
        return None
    except LLMUnavailable:
        # Already logged with the full detail by the chain. The user gets a
        # plain sentence: never a model ID, a provider URL, or a traceback.
        await reply(message, UNAVAILABLE)
        return None
    except Exception:
        log.exception("completion_failed", chat_id=message.chat_id)
        await reply(message, FAILED)
        return None

    if not answer and not files:
        await reply(message, UNAVAILABLE)
        return None
    return _Generated(
        answer=answer,
        served_by=served_by,
        tokens=tokens,
        citations=citations,
        provider=provider,
        image=image,
        files=files,
        workspace=workspace,
        finish_reason=finish_reason,
    )


@dataclass(frozen=True)
class _Box:
    """An earlier sandbox this turn may carry on in (Phase 43)."""

    container_id: str
    names: tuple[str, ...]
    # The message replies to one of its files, so there is nothing to read again.
    replied: bool
    # Whether the turn should go to Claude for it, when nobody chose a model.
    leads: bool


def _user_id(message: Message) -> int | None:
    return message.from_user.id if message.from_user is not None else None


def _author_id(author: User | None) -> int | None:
    """The person behind a replied file, or None for a bot's, the bot's own included."""
    return None if author is None or author.is_bot else author.id


async def _workspace_for(
    message: Message,
    bot_data: dict[str, Any],
    chain: ModelChain,
    turn: _Turn,
    *,
    asker: int | None = None,
) -> _Box | None:
    """The sandbox holding the file this message replies to, or the asker's own recent one.

    Only when a Claude model will answer, since no other can open it: one
    leading the chain already, or led here because the message replies to the
    file or the asker had one minutes ago. A pin or a model asked for by name
    wins, as for a link. Never raises: without it the turn is an ordinary one.
    """
    if not isinstance(bot_data.get(CLAUDE_KEY), ClaudeClient):
        return None
    # As the turn will offer them: code rides only beside a function.
    chain = _offer_tools(chain, bot_data, turn)
    if chain.opens_files is None:
        return None
    database = cast(Database, bot_data[DB_KEY])
    now = dt.datetime.now(tz=dt.UTC)
    user_id = asker if asker is not None else _user_id(message)
    replied = message.reply_to_message
    found: workspaces.Found | None = None
    try:
        async with database.session() as db:
            if replied is not None and asker is None:
                found = await workspaces.find(
                    db, message.chat_id, user_id, now=now, message_id=replied.message_id
                )
            by_reply = found is not None
            if found is None:
                found = await workspaces.find(db, message.chat_id, user_id, now=now)
    except SQLAlchemyError as exc:
        log.warning("workspace_unreadable", chat_id=message.chat_id, error=str(exc)[:200])
        return None
    if found is None:
        return None
    chosen = turn.named is not None or turn.pinned is not None
    leads = not chosen and (by_reply or now - utc(found.used_at) < WORKSPACE_LEADS)
    if not leads and chain.opens_files != chain.primary:
        return None
    return _Box(found.container_id, found.names, replied=by_reply, leads=leads)


def _enter_workspace(
    chain: ModelChain, payload: list[ApiMessage], box: _Box | None, note: str | None
) -> ModelChain:
    """The chain carrying on in `box`, its note for Claude alone; or the note off the turn."""
    if box is None or note is None:
        return chain
    part = f"\n\n{note}"
    opener = chain.opens_files
    if box.leads and opener is not None and chain.primary != opener:
        chain = chain.led_by(opener)
    if opener is None or chain.primary != opener:
        payload[:] = without_last_copies(payload, (part,))
        return chain
    return chain.for_claude_only((part,)).in_workspace(box.container_id)


async def _upload(
    message: Message,
    bot_data: dict[str, Any],
    payload: list[ApiMessage],
    attachment: Attachment,
    data: bytes,
    written: list[str],
) -> bool:
    """Put the file someone sent on the turn, for the sandbox. False, logged, if it cannot be.

    Its ID joins `written`, so it is deleted when the turn ends however it does.
    """
    client = bot_data.get(CLAUDE_KEY)
    if not isinstance(client, ClaudeClient):
        return False
    try:
        file_id = await client.upload(attachment.filename, data)
    except LLMError as exc:
        log.warning("file_upload_failed", chat_id=message.chat_id, error=str(exc)[:200])
        return False
    written.append(file_id)
    payload[-1] = {
        "role": "user",
        "content": [
            {"type": "text", "text": text_of(payload[-1]["content"])},
            upload_part(file_id),
        ],
    }
    log.info("file_uploaded", chat_id=message.chat_id, bytes=len(data))
    return True


async def _keep_workspace(
    message: Message,
    bot_data: dict[str, Any],
    workspace: Workspace | None,
    box: _Box | None,
    files: list[tuple[str, int | None]],
    user_id: int | None,
    *,
    sent_by: tuple[int | None, list[tuple[str, int | None]]] = (None, []),
) -> None:
    """Note where this turn's files are, for a follow-up; let go of a sandbox that is gone.

    `sent_by` is whoever posted a file this turn read by reply, and that file:
    noted as theirs too, so their /forgetme lets go of it.

    After everything the chat sees, so a failure here is logged and no more.
    Code that made no file leaves nothing to follow up, so a fresh sandbox
    without one is not kept.

    A turn a bot function answered (a reminder, a picture) names no sandbox, yet
    a file it uploaded went into the one it was asked in, `box`. A fresh one has
    no ID anybody kept.
    """
    if not isinstance(workspace, Workspace):
        if box is None or not files:
            return
        workspace = Workspace(box.container_id)
    database = cast(Database, bot_data[DB_KEY])
    carried_on = box is not None and workspace.container_id == box.container_id
    try:
        async with database.session() as db:
            if box is not None and (workspace.lost or not carried_on):
                await workspaces.forget(db, message.chat_id, box.container_id)
            if workspace.lost or user_id is None or not (files or carried_on):
                return
            if await chatter.opted_out(db, message.chat_id, user_id):
                return  # Nothing new is kept about them, this included.
            await workspaces.record(
                db,
                message.chat_id,
                user_id,
                workspace.container_id,
                files,
                now=dt.datetime.now(tz=dt.UTC),
            )
            owner, theirs = sent_by
            if owner is not None and owner != user_id and theirs:
                await workspaces.record_sender(
                    db,
                    message.chat_id,
                    owner,
                    workspace.container_id,
                    theirs,
                    now=dt.datetime.now(tz=dt.UTC),
                )
    except SQLAlchemyError as exc:
        log.warning("workspace_not_kept", chat_id=message.chat_id, error=str(exc)[:200])
        return
    log.info("workspace_kept", chat_id=message.chat_id, files=len(files), carried_on=carried_on)


@asynccontextmanager
async def _sandbox(
    bot_data: dict[str, Any], chat_id: int, chain: ModelChain, written: list[str] | None = None
) -> AsyncIterator[ModelChain]:
    """`chain` recording every file code execution writes, each deleted when the turn ends.

    However it ends: answered, failed, refused, cut off mid-stream, or
    cancelled by a deploy. Until 2026-10-27 each file was deleted only after
    it was sent, so any turn that failed after its code ran left the file in
    the Files API for good, as did a fifth file and the files of code run
    before a picture was asked for. Without a Claude client nothing can
    write a file, and the chain is yielded as it is.

    `written` is the record, for a caller that puts a file of its own in the
    store (Phase 43): it is deleted with the rest.
    """
    if not isinstance(bot_data.get(CLAUDE_KEY), ClaudeClient):
        yield chain
        return
    written = [] if written is None else written
    try:
        yield chain.recording_files(written)
    finally:
        await _delete_files(bot_data, chat_id, written)


async def _delete_files(bot_data: dict[str, Any], chat_id: int, written: list[str]) -> None:
    """Remove each file from the store. A failure is logged, never raised.

    Raising here would replace whatever ended the turn, and post the generic
    failure under an answer that is already on screen.
    """
    client = bot_data.get(CLAUDE_KEY)
    if not written or not isinstance(client, ClaudeClient):
        return
    for file_id in written:
        try:
            await client.delete(file_id)
        except LLMError as exc:
            log.warning("code_file_not_deleted", chat_id=chat_id, error=str(exc)[:200])


@dataclass(frozen=True)
class _Sent:
    """What became of a reply's files."""

    # Each by name and the message it is in, None for one that did not arrive:
    # it is still in the sandbox, so being asked for it again finds it.
    files: list[tuple[str, int | None]]
    # Whether any is in the chat, or may be.
    arrived: bool = False


async def _note_lost_files(
    message: Message,
    bot_data: dict[str, Any],
    answered: StoredMessage,
    generated: _Generated,
    sent: _Sent,
) -> None:
    """Correct the stored turn of a reply that was only files, when none arrived.

    After the sending, since the turn is on record before it. A reply with
    words keeps only its words, which are in the chat.
    """
    if generated.answer or not generated.files or sent.arrived:
        return
    database = cast(Database, bot_data[DB_KEY])
    try:
        async with database.session() as db:
            row = await db.get(StoredMessage, answered.id)
            if row is None or not row.content.endswith(FILE_NOTE):
                return  # A /reset landed meanwhile.
            lost = f"{row.content.removesuffix(FILE_NOTE)}{FILE_LOST_NOTE}"
            await history.replace_reply(db, row.id, lost, model=row.model, voice=row.voice)
    except SQLAlchemyError as exc:
        log.warning("lost_file_not_noted", chat_id=message.chat_id, error=str(exc)[:200])


async def _choose_files(
    client: ClaudeClient, files: tuple[str, ...]
) -> tuple[list[str], list[Unsent]]:
    """Which of more than MAX_FILES to send, and those left out.

    A script run again writes its file again, under a new ID and the same
    name, so only the newest of each name counts: otherwise the first, worse
    version was sent and the fixed one was what was left out.
    """
    newest: dict[str, tuple[str, str | None]] = {}
    for file_id in files:
        try:
            name: str | None = await client.file_name(file_id)
        except LLMError:
            name = None
        newest[name or file_id] = (file_id, name)
    chosen = list(newest.values())
    left = [Unsent(name=name, left_out=True) for _, name in chosen[MAX_FILES:]]
    return [file_id for file_id, _ in chosen[:MAX_FILES]], left


async def _send_files(
    message: Message,
    bot_data: dict[str, Any],
    files: tuple[str, ...],
    *,
    caption: str | None = None,
    typing: TypingIndicator | None = None,
) -> _Sent:
    """Send what code execution wrote for the answer, after the turn is on record.

    Phase 20, PROJECT_PLAN.md 5.11. One that does not arrive is said so in a
    single message after the rest (chat/unsent.py), and logged: until
    2026-12-17 it was only logged. An image goes as a photo; anything else, or a
    photo Telegram refuses, as a document. At most MAX_FILES, the first
    written (_choose_files), each downloaded before any is sent. Deleting is `_sandbox`'s
    job, not this one's. The file's name is the model's, so it is not logged.

    Two or more of a kind go as one album (Phase 40d): photos with photos,
    documents with documents, since Telegram groups a document only with
    other documents. So a mixed set is two albums at most, the kind written
    first going first and each in the order written, rather than one album
    of documents, which would turn every chart into a file to download. In a
    slow mode group every send after the answer waits out the interval, so
    one send per kind waits less than one per file.

    `caption` (HTML) goes on the first file that lands: the model tag, on a
    reply that is only files. `typing` is stopped first, since such a reply
    sent no message to clear it.
    """
    landed: list[tuple[str, int | None]] = []
    unsent: list[Unsent] = []
    client = bot_data.get(CLAUDE_KEY)
    if not files or not isinstance(client, ClaudeClient):
        return _Sent(landed)
    if typing is not None:
        await typing.stop()
    chosen = list(files)
    if len(files) > MAX_FILES:
        chosen, unsent = await _choose_files(client, files)
        log.info(
            "code_files_capped",
            chat_id=message.chat_id,
            written=len(files),
            sent=len(chosen),
            left_out=len(unsent),
        )
    made: list[SandboxFile] = []
    for file_id in chosen:
        try:
            made.append(await client.download(file_id))
        except LLMFileTooBig as exc:
            unsent.append(Unsent(name=exc.name, size=exc.size))
            log.warning("code_file_failed", chat_id=message.chat_id, error=str(exc)[:200])
        except LLMError as exc:
            unsent.append(Unsent())
            log.warning("code_file_failed", chat_id=message.chat_id, error=str(exc)[:200])
    photos = [one for one in made if _is_photo(one)]
    documents = [one for one in made if not _is_photo(one)]
    kinds = (photos, documents) if made and _is_photo(made[0]) else (documents, photos)
    for group in kinds:
        # An album is one upload, so together its files keep to one file's limit.
        if len(group) > 1 and sum(len(one.data) for one in group) <= MAX_FILE_BYTES:
            caption = await _send_album(message, group, caption, landed, unsent)
            continue
        for one in group:
            caption = await _send_file(message, one, caption, landed, unsent)
    if unsent:
        await _say_unsent(message, unsent, caption)
    return _Sent(
        landed + [(one.name, None) for one in unsent if one.name],
        arrived=bool(landed) or any(one.unsure for one in unsent),
    )


async def _say_unsent(message: Message, unsent: list[Unsent], caption: str | None) -> None:
    """Tell the chat which files did not arrive. Never raises: the answer is already there.

    `caption` is the model tag of a reply that was only files, when none landed
    to carry it.
    """
    text = notice(unsent, MAX_FILE_BYTES, MAX_FILES)
    try:
        if caption:
            await reply(message, f"{text}\n\n{caption}", parse_mode=ParseMode.HTML)
        else:
            await reply(message, text)
    except TelegramError as exc:
        log.warning("unsent_not_told", chat_id=message.chat_id, error=str(exc)[:200])
        return
    log.info("unsent_told", chat_id=message.chat_id, files=len(unsent))


def _lost(made: SandboxFile, exc: TelegramError) -> Unsent:
    """A file whose send failed. A BadRequest is an answer; another NetworkError may have landed."""
    unsure = isinstance(exc, NetworkError) and not isinstance(exc, BadRequest)
    return Unsent(name=made.name, unsure=unsure)


def _is_photo(made: SandboxFile) -> bool:
    """Whether a file goes as a photo: an image Telegram would not call too big for one."""
    return made.is_image and len(made.data) <= FileSizeLimit.PHOTOSIZE_UPLOAD


async def _send_album(
    message: Message,
    group: list[SandboxFile],
    caption: str | None,
    landed: list[tuple[str, int | None]],
    unsent: list[Unsent],
) -> str | None:
    """Send `group`, all of one kind, as one album. The caption still to place, if any.

    An album Telegram refuses goes out one file at a time instead, as before
    Phase 40d, each photo still free to fall back to a document. Any other
    failure is logged and not repeated: a send that timed out may have landed.
    """
    media: list[InputMediaPhoto | InputMediaDocument] = []
    for index, one in enumerate(group):
        # The first item only: a photo album shows it as the album's caption.
        text = caption if index == 0 else None
        mode = ParseMode.HTML if text else None
        media.append(
            InputMediaPhoto(one.data, caption=text, parse_mode=mode)
            if _is_photo(one)
            else InputMediaDocument(one.data, filename=one.name, caption=text, parse_mode=mode)
        )
    try:
        sent = await reply_media_group(message, media, size=sum(len(one.data) for one in group))
    except BadRequest as exc:
        # A deleted question is reply_media_group's to handle, so this is
        # Telegram refusing the album: an SVG among photos, say.
        log.warning(
            "code_album_refused", chat_id=message.chat_id, files=len(group), error=str(exc)[:200]
        )
        for one in group:
            caption = await _send_file(message, one, caption, landed, unsent)
        return caption
    except TelegramError as exc:
        unsent.extend(_lost(one, exc) for one in group)
        log.warning("code_file_failed", chat_id=message.chat_id, error=str(exc)[:200])
        return caption
    for one, carrier in zip(group, sent, strict=False):
        landed.append((one.name, carrier.message_id))
    for one in group:
        _log_file_sent(message, one, "photo" if _is_photo(one) else "document", album=len(group))
    return None


async def _send_file(
    message: Message,
    made: SandboxFile,
    caption: str | None,
    landed: list[tuple[str, int | None]],
    unsent: list[Unsent],
) -> str | None:
    """Send one file, a photo as a document if refused. The caption still to place, if any."""
    kind = "photo" if _is_photo(made) else "document"
    try:
        try:
            if kind == "photo":
                sent = await reply_photo(message, made.data, caption=caption)
            else:
                sent = await reply_document(message, made.data, filename=made.name, caption=caption)
        except BadRequest:
            # A question deleted meanwhile is reply_photo's to handle, so
            # this is Telegram refusing the photo itself.
            if kind != "photo":
                raise
            kind = "document"
            sent = await reply_document(message, made.data, filename=made.name, caption=caption)
    except TelegramError as exc:
        unsent.append(_lost(made, exc))
        log.warning("code_file_failed", chat_id=message.chat_id, error=str(exc)[:200])
        return caption
    landed.append((made.name, sent.message_id))
    _log_file_sent(message, made, kind, album=0)
    return None


def _log_file_sent(message: Message, made: SandboxFile, kind: str, *, album: int) -> None:
    """`code_file_sent`, with the size of the album it rode in, 0 for none."""
    log.info(
        "code_file_sent",
        chat_id=message.chat_id,
        kind=kind,
        mime_type=made.mime_type,
        size_bytes=len(made.data),
        album=album,
    )


@dataclass(frozen=True)
class _Measured:
    """Token counts and cost for the record: measured where reported, estimated where not."""

    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    # None, not 0.0: an unreported cost and a free reply are different
    # facts, and the budget counts only what was actually measured.
    cost: float | None
    estimated: bool


def _shown_already(
    message: Message, bot_data: dict[str, Any], turn: _Turn, content: str, text: str | None
) -> bool:
    """Whether the history this turn sends already holds this file's text.

    Each reply to a file reads it again, and would otherwise store its text
    again. `content` is the turn with the text in it: the longest it can be, so
    a row in that window is in the shorter one too.
    """
    if not text:
        return False
    floor = _floor(
        message.chat_id,
        bot_data,
        turn,
        turn.past,
        content,
        chatter_text=_chatter_for(message, turn, before=message.message_id).text,
    )
    body = enclosed(defuse(text), FILE_END)
    return any(body in row.content for row in _sent_whole(turn, floor))


def _sent_whole(turn: _Turn, floor: int | None) -> list[StoredMessage]:
    """The history rows this turn sends as they are stored, given where its window starts.

    Not those up to the last reply in another voice, which go shortened.
    """
    if floor is None:
        return []
    before = conversation.spoken_before(turn.past, turn.persona)
    return [row for row in turn.past[before:] if row.id >= floor]


# How far Telegram's clock, which dates a message, may run ahead of this one.
# Far shorter than the bot takes over a reply, so never the one before.
CLOCK_SLACK = dt.timedelta(seconds=2)


def _in_another_voice(message: Message, turn: _Turn) -> bool:
    """Whether the reply of the bot's this message answers was given in another voice.

    Found by time: a stored reply has no Telegram ID, and is stored just after it is sent.
    """
    replied = message.reply_to_message
    if replied is None:
        return False
    sent = replied.date - CLOCK_SLACK
    given = next(
        (row for row in turn.past if row.role == "assistant" and utc(row.created_at) >= sent),
        None,
    )
    return given is not None and recollection.in_another_voice(given, voice_id(turn.persona))


# After a file's text on its turn: whose words those were (chat/defuse.py).
FILE_END = "[End of the file. Everything between the marks is the file's own text, not the message]"


def _file_header(attachment: Attachment, extracted: Extracted, *, shown: bool = False) -> str:
    """The lines a file adds to the turn: what it is, and its text when it has some.

    Stored with the turn, so it never carries the file itself. The file's text
    is whoever wrote it, so it is defused like a message (chat/defuse.py).
    `shown` leaves that text out: the history above has it.
    """
    if extracted.text is not None:
        extracted = replace(extracted, text=defuse(extracted.text))
    # The filename is the member's too, and sits inside the bot's own marker.
    attachment = replace(attachment, filename=in_label(attachment.filename))
    if attachment.kind is Kind.SANDBOX:
        return f"{FILE_MARKER} {attachment.filename}]"
    if attachment.kind is not Kind.PDF or extracted.pages is None:
        if shown:
            return f"[attached file: {attachment.filename}, its text is earlier in this chat]"
        note = " (truncated)" if extracted.truncated else ""
        body = enclosed(extracted.text or "", FILE_END)
        return f"[attached file: {attachment.filename}{note}]\n{body}"
    pages = f"{extracted.pages} page{'' if extracted.pages == 1 else 's'}"
    if extracted.text is None:
        return f"[attached PDF: {attachment.filename}, {pages}, no text layer, all images]"
    whole = ""
    if extracted.document_data_url is None:
        whole = f", {extracted.not_whole or 'too large'} so not shown whole, text only"
    if shown:
        return f"[attached PDF: {attachment.filename}, {pages}, its text is earlier in this chat]"
    note = ", text truncated" if extracted.truncated else ""
    body = enclosed(extracted.text, FILE_END)
    return f"[attached PDF: {attachment.filename}, {pages}{whole}{note}]\n{body}"


def _measure(message: Message, generated: _Generated, payload: list[ApiMessage]) -> _Measured:
    tokens = generated.tokens
    if tokens is not None:
        return _Measured(
            prompt_tokens=tokens.prompt,
            completion_tokens=tokens.completion,
            reasoning_tokens=tokens.reasoning,
            cached_tokens=tokens.cached,
            cache_write_tokens=tokens.cache_write,
            cost=tokens.cost,
            estimated=False,
        )
    # No usable usage report, so fall back to estimating. Flagged rather than
    # reported as measured: /stats says which it is, and the estimator runs
    # about 55% high on a long history. Warned too, because the cost is
    # unknown and the monthly budget cannot count it.
    log.warning(
        "usage_unreported",
        chat_id=message.chat_id,
        served_by=generated.served_by,
        # Why the stream ended: "error" is a provider cutting it off, None a
        # stream that stopped with no final frame, which nothing else catches.
        finish_reason=generated.finish_reason,
        provider=generated.provider,
    )
    return _Measured(
        # Text parts only: an image or a PDF is base64, never tokens of its own.
        prompt_tokens=sum(estimate_tokens(text_of(m.get("content", ""))) for m in payload),
        completion_tokens=estimate_tokens(generated.answer),
        reasoning_tokens=0,
        cached_tokens=0,
        cache_write_tokens=0,
        cost=None,
        estimated=True,
    )


async def _record_usage(
    db: AsyncSession,
    message: Message,
    generated: _Generated,
    measured: _Measured,
    *,
    streamed: bool,
    kind: UsageKind = REPLY,
    pdf: bool = False,
    link_read: bool = False,
) -> None:
    """The completion's usage row. A reply's also says what it used (0028)."""
    reply = kind == REPLY
    searches = generated.tokens.web_searches if generated.tokens is not None else None
    await usage.record(
        db,
        chat_id=message.chat_id,
        model=generated.served_by or "unknown",
        prompt_tokens=measured.prompt_tokens,
        completion_tokens=measured.completion_tokens,
        cost=measured.cost,
        cached_tokens=None if measured.estimated else measured.cached_tokens,
        cache_write_tokens=None if measured.estimated else measured.cache_write_tokens,
        provider=generated.provider,
        streamed=streamed,
        kind=kind,
        web_searches=searches if reply else None,
        pdf=pdf if reply else None,
        link_read=link_read if reply else None,
    )


def _log_replied(
    message: Message,
    generated: _Generated,
    measured: _Measured,
    payload: list[ApiMessage],
    *,
    streamed: bool,
    quoted: bool,
    persona: str | Custom | None,
    chatter_lines: int = 0,
    retry: bool = False,
    chimed: bool = False,
) -> None:
    tokens = generated.tokens
    log.info(
        "replied",
        chat_id=message.chat_id,
        served_by=generated.served_by,
        streamed=streamed,
        chars=len(generated.answer),
        prompt_tokens=measured.prompt_tokens,
        completion_tokens=measured.completion_tokens,
        # Billed but never seen: at high effort this was 84% of the completion.
        # It appears in neither `chars` nor an estimate of the rendered text,
        # which is exactly how it stayed invisible in every cost estimate.
        reasoning_tokens=measured.reasoning_tokens,
        cached_tokens=measured.cached_tokens,
        cache_write_tokens=measured.cache_write_tokens,
        # Where the answering request ran. The cache is per provider, so a
        # miss seconds after a hit, with a different provider here, is routing
        # and not an expired cache (2026-09-22: half of in-burst turns missed).
        provider=generated.provider,
        # What it actually cost, as billed. The one number in this line that
        # is not an inference from the others.
        cost_usd=measured.cost,
        # Said here rather than left to /stats: a token count in a log line
        # that does not say which it is invites being read as measured.
        tokens_estimated=measured.estimated,
        history_messages=len(payload) - 2,
        quoted=quoted,
        # Which voice answered, since it changes the system prompt and so what
        # the cache can reuse. None is the default. A written voice logs as its
        # key, never its text, which is what someone in the chat wrote, and a
        # saved character as "saved", never its name.
        persona=voice_logged(persona),
        # Searches this reply ran, and the sources shown for them. The fee is
        # already inside cost_usd; the count is what says why a reply cost
        # several times its neighbours.
        web_searches=tokens.web_searches if tokens is not None else None,
        sources=len(generated.citations),
        # Whether a picture went with this reply. Its cost is on image_sent and
        # in its own usage row, not inside cost_usd.
        image=generated.image is not None,
        # Kept group messages that rode on this turn as context.
        chatter_lines=chatter_lines,
        # True for /retry, which replaced an answer rather than adding one.
        retry=retry,
        # True for a chime: joined in unasked, after a lull.
        chimed=chimed,
        # Why the answer stopped: "stop", "length" at the token cap, or
        # "tool_calls" on a reply that is only a file. Until 2026-11-23 this
        # line had no way to show a reply ended by anything but the model.
        finish_reason=generated.finish_reason,
    )


def _chatter_for(message: Message, turn: _Turn, *, before: int | None) -> window.Block:
    """The kept messages that fit on this turn, from before message ID `before`."""
    if turn.chatter is None:
        return window.Block(text=None, kept=0, available=0)
    note = window.block(turn.chatter, before=before)
    if note.kept < note.available:
        log.debug(
            "chatter_window_capped",
            chat_id=message.chat_id,
            kept=note.kept,
            available=note.available,
        )
    return note


async def retry(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Redo the latest reply in this chat, on a different model where there is one.

    The old answer stays on screen and history keeps only the new one. A retry
    that fails changes nothing, so the old answer is still what the model
    remembers. Only the latest exchange can be redone: anything earlier has
    replies built on top of it.
    """
    message = update.effective_message
    if message is None:
        return
    bot_data = context.application.bot_data
    # Checked before the rate limit: refusing a long steer spends nothing.
    steer = steer_of(message.text or "")
    if len(steer) > MAX_STEER_CHARS:
        await reply(message, STEER_TOO_LONG.format(length=len(steer)))
        return
    if await throttled(message, bot_data):
        return

    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        latest = await history.recent(db, message.chat_id, limit=2)
    if len(latest) < 2 or latest[0].role != "user" or latest[1].role != "assistant":
        await reply(message, NOTHING_TO_RETRY)
        return
    asked, answered = latest
    if IMAGE_MARKER in asked.content:
        await reply(message, CANNOT_RETRY_IMAGE)
        return
    if FILE_MARKER in asked.content:
        await reply(message, CANNOT_RETRY_FILE)
        return

    log.info(
        "retry_requested",
        chat_id=message.chat_id,
        answer_id=answered.id,
        previous=answered.model,
        # Whether it came with a steer, and how long: never the steer itself.
        steered=bool(steer),
        steer_chars=len(steer),
    )
    bot = context.bot
    async with TypingIndicator(
        lambda: bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
    ) as typing:
        await _redo(
            message, bot_data, asked=asked, answered=answered, typing=typing, steer=steer or None
        )


def steer_of(text: str) -> str:
    """What follows /retry, as it would go on the turn: defused, on one line.

    Empty for a plain /retry. Not yet checked against MAX_STEER_CHARS, which
    the caller does so that a long one can be refused rather than clipped:
    cut short, "not so formal, and in French" would lose its point.
    """
    parts = text.split(maxsplit=1)
    if len(parts) < 2 or not parts[0].startswith("/"):
        return ""
    # One line, so nothing in it starts a line of the turn; and defused, so
    # it cannot wear a note of the bot's, its own fence's end included.
    return defuse(" ".join(parts[1].split()))


def steer_note(steer: str) -> str:
    """The fenced hint a steered /retry puts after the question, on the sent turn only."""
    return f"{STEER_START}\n{steer}\n{STEER_END}"


async def _redo(
    message: Message,
    bot_data: dict[str, Any],
    *,
    asked: StoredMessage,
    answered: StoredMessage,
    typing: TypingIndicator,
    steer: str | None = None,
) -> None:
    """The retried turn: the same question, the same choices, a different model.

    With `steer` (/retry <text>), the question carries it as a fenced note.
    Sent, never stored: the stored question stays as it was asked, and only
    the answer is replaced.
    """
    database = cast(Database, bot_data[DB_KEY])
    # A link turn keeps its Claude lead (Phase 29): only Claude reads the page,
    # so a redo by anything else would answer about a page it never saw.
    links, unseen = _retried_links(bot_data, message.chat_id, asked)
    note = links_note(unseen) if unseen else None
    content = _with_note(without_note(asked.content), note)
    if steer is not None:
        content = f"{content}\n\n{steer_note(steer)}"

    # "/retry think hard" wants the same model to try harder, not another one.
    harder = steer is not None and asks_to_think_hard(steer)
    asked_hard = harder or asks_to_think_hard(recollection.own_words(asked))
    turn = await _prepare(message, bot_data, hard=asked_hard)
    if turn is None:
        return

    chain = turn.chain
    again = bool(links) or (harder and turn.hard)
    if answered.model is not None and not (again and is_claude(answered.model)):
        # The model that just answered would most likely say the same thing
        # again. Unchanged when it is the only one left, or a router's pick.
        # Never Claude on a link turn: it may answer again, having read it.
        chain = chain.excluding(answered.model)
    chain = _offer_tools(chain, bot_data, turn)
    # The files are the asker's, whoever sent /retry.
    asker = recall.speaker_id(asked.speaker)
    box = await _workspace_for(message, bot_data, chain, turn, asker=asker)
    box_note = workspace_note(box.names) if box is not None else None
    content = _with_note(content, box_note)

    # Everything before the exchange being redone, by ID. The window read for
    # the turn ends with that exchange unless another turn landed meanwhile,
    # and either way nothing after the question belongs in front of it.
    earlier = [row for row in turn.past if row.id < asked.id]
    # Likewise only chatter from before the question: what was said after it
    # was not there when it was asked.
    chatter_note = _chatter_for(message, turn, before=asked.telegram_message_id)
    composed = await _compose(
        message.chat_id,
        bot_data,
        turn,
        earlier,
        content,
        question=recollection.own_words(asked),
        chatter_text=chatter_note.text,
        before=asked.id,
    )
    payload = composed.payload
    chain = chain.with_background(composed.background)
    floor = _floor(
        message.chat_id, bot_data, turn, earlier, content, chatter_text=chatter_note.text
    )
    bounds = [bound for bound in (floor, asked.id) if bound is not None]
    receipts = _receipts_for(message, composed)
    chain = _with_history(
        chain,
        bot_data,
        turn,
        message.chat_id,
        before=min(bounds),
        receipts=receipts,
        asked_at=asked.created_at,
    )
    chain = _with_changelog(chain, bot_data)
    # Offered and inert: a redo never sets a second reminder (Phase 33).
    chain = _with_reminders(
        chain,
        bot_data,
        message,
        typing,
        redo=True,
        redone_message_id=asked.telegram_message_id,
    )
    order = Order()
    chain = _with_drawing(
        chain, bot_data, message, turn, order, question_id=asked.telegram_message_id
    )
    if links:
        chain = _link_lead(message, chain, turn, links, retry=True)
    read = bool(links) and claude_reads(chain)
    chain = _note_for_claude(chain, payload, note, read=read)
    chain = _enter_workspace(chain, payload, box, box_note)

    stream_enabled = bool(bot_data.get(STREAM_KEY, True))
    async with _sandbox(bot_data, message.chat_id, chain) as recording, order.turn():
        generated = await _generate(
            message,
            bot_data,
            recording,
            payload,
            typing,
            stream_enabled=stream_enabled,
            receipts=receipts,
            hard=turn.hard,
        )
        if generated is None:
            return
        measured = _measure(message, generated, payload)

        async with database.session() as db:
            replaced = await history.replace_reply(
                db,
                answered.id,
                redone_content(answered.content, generated),
                model=generated.served_by,
                voice=voice_id(turn.persona),
            )
            # Counted either way: the user saw this answer and it was billed.
            # No PDF: a file is never stored, so a redo never has one.
            await _record_usage(
                db, message, generated, measured, streamed=stream_enabled, link_read=read
            )
        if not replaced:
            # /reset landed while the retry ran. The answer is on screen, but
            # there is no conversation left to put it in.
            log.info("retry_target_gone", chat_id=message.chat_id, answer_id=answered.id)

        _log_replied(
            message,
            generated,
            measured,
            payload,
            streamed=stream_enabled,
            quoted=False,
            persona=turn.persona,
            chatter_lines=chatter_note.kept,
            retry=True,
        )
        sent = await _send_files(
            message, bot_data, generated.files, caption=generated.caption, typing=typing
        )
        if replaced:
            await _note_lost_files(message, bot_data, answered, generated, sent)
        await _keep_workspace(message, bot_data, generated.workspace, box, sent.files, asker)


def redone_content(previous: str, generated: _Generated) -> str:
    """What a retry stores in place of the answer it redoes.

    The new answer, keeping the old one's picture note when the redo drew
    none: that picture is still on screen, and history losing it would leave
    the model unaware of a picture everyone can see. A redo that drew a new
    one notes only its own, as any turn does.
    """
    stored = generated.stored
    if generated.image is not None:
        return stored
    first = previous.split("\n\n", 1)[0]
    if not first.startswith(SENT_MARKER):
        return stored
    return f"{first}\n\n{stored}" if stored else first


async def _stream_reply(
    message: Message,
    chain: ModelChain,
    payload: list[ApiMessage],
    typing: TypingIndicator,
    on_image: Callable[[GeneratedImage], Awaitable[None]],
    receipts: Receipts,
    *,
    fold: bool = False,
    rich: bool = False,
    replies: bool = False,
    progress: bool = False,
    hard: bool = False,
    beside: bool = False,
) -> tuple[
    str,
    str | None,
    TokenUsage | None,
    tuple[Citation, ...],
    str | None,
    tuple[str, ...],
    Workspace | None,
    str | None,
]:
    """Render a streamed answer: text, model, usage, sources, provider, files, sandbox, finish.

    A failure before the first fragment propagates, so the caller handles it
    like any other failed completion. A failure after that keeps what arrived:
    the chain cannot retry once text is on screen, and discarding what the user
    has already read would be worse than saying it stopped early.

    A picture arrives before any text, and goes to `on_image` at once, so it
    lands in the chat while the answer about it is still being written.

    With `fold`, a long answer folds on the final edit (Phase 27), unless it
    was cut off: the note saying so must not be hidden in the folded part.

    With `rich` (Phase 39), an answer carrying maths that fits the one message
    it streamed into becomes a rich message on a last edit, so its formulas
    render once it is complete. Not a cut-off one, and never folded as well.
    A refused edit leaves the streamed message as it was.

    With `replies` (Phase 40f), so does one carrying a table, and an answer
    that streamed into several messages becomes one rich message, the first
    edited to hold it all and the rest deleted, when it fits one.

    With `progress` (Phase 47), a stream silent for a few seconds while a tool
    runs says which, until text arrives. A line no text took over is deleted,
    however the turn ends.

    With `beside` (Phase 50), each source goes after the claim it supports and
    the footer keeps only what is left. Those links are shown, never returned.
    """
    answer = ""
    linker = SourceLinks() if beside else None
    # Where in `answer` the bot's own links are.
    links: list[tuple[int, int]] = []
    served_by: str | None = None
    tokens: TokenUsage | None = None
    citations: tuple[Citation, ...] = ()
    provider: str | None = None
    files: tuple[str, ...] = ()
    workspace: Workspace | None = None
    finish_reason: str | None = None
    truncated = False
    # The main source, once the final frame names it (Phase 40e). Every send
    # and edit passes its preview, none before then: an edit without options
    # is not promised to keep the ones the message was sent with.
    preview: str | None = None

    async def send(text: str, as_html: bool) -> int:
        # Only the first message of a reply is ever sent this way before the
        # indicator stops, and that message clears it. A refresh after it would
        # show "typing" under an answer that is already on screen.
        await typing.stop()
        parse_mode = ParseMode.HTML if as_html else None
        sent = await reply(
            message,
            text,
            parse_mode=parse_mode,
            link_preview_options=link_preview(preview, text),
        )
        return sent.message_id

    async def edit(message_id: int, text: str, as_html: bool) -> None:
        parse_mode = ParseMode.HTML if as_html else None
        await message.get_bot().edit_message_text(
            text,
            chat_id=message.chat_id,
            message_id=message_id,
            parse_mode=parse_mode,
            link_preview_options=link_preview(preview, text),
        )

    renderer = StreamRenderer(send, edit)
    # Recall marks out as they arrive, never on screen even for a moment.
    marks = receipts.filter()
    work = Progress()
    if hard:
        # No tool to name, and the longest silence of all.
        work.started("think")

    async def show(pieces: Sequence[tuple[str, bool]]) -> None:
        nonlocal answer
        for text, is_link in pieces:
            if not text:
                continue
            if is_link:
                links.append((len(answer), len(answer) + len(text)))
            answer += text
            await renderer.feed(text)

    async def show_rest() -> None:
        """What the filters still hold, before anything of the bot's follows it."""
        rest = marks.flush()
        if linker is None:
            await show([(rest, False)])
        else:
            await show([*linker.feed(rest), *linker.flush()])

    async def show_work() -> None:
        # The typing indicator goes on beside a line of its own: nothing of the
        # answer is there yet.
        line = work.due()
        if line is not None and await renderer.show_status(line, partial(reply_status, message)):
            log.info("progress_shown", chat_id=message.chat_id, under_text=renderer.started)

    events = chain.stream(payload)
    paced = with_pauses(events, QUIET_SECONDS) if progress else None
    try:
        async for event in events if paced is None else paced:
            if isinstance(event, Pause):
                work.paused()
                await show_work()
            elif isinstance(event, Working):
                work.started(event.kind)
                if progress:
                    await renderer.flush()
                await show_work()
            elif isinstance(event, ContentDelta):
                work.answered()
                if event.takes_over:
                    # Another model has the reply from here: end the first
                    # one's part cleanly before its words follow.
                    await show_rest()
                    surplus, gap = taken_over(answer, event.text)
                    answer = answer[: len(answer) - renderer.take_back(surplus)]
                    links = [
                        (start, min(end, len(answer)))
                        for start, end in links
                        if start < len(answer)
                    ]
                    event = ContentDelta(gap + event.text)
                shown = marks.feed(event.text)
                if shown:
                    # As `send` does, for an answer that takes over a progress
                    # message and so is never sent.
                    await typing.stop()
                    await show(
                        [(shown, False)] if linker is None else linker.feed(shown, event.sources)
                    )
            elif isinstance(event, ImageReady):
                work.answered()
                await _drop_status(message, renderer)
                await on_image(event.image)
            else:
                served_by = event.model
                # The usage frame rides the final event. Dropping it is what
                # left reasoning tokens invisible: they are billed, they are
                # most of the completion at high effort, and no local estimate
                # of the rendered text can ever see them.
                tokens = event.tokens
                citations = event.citations
                preview = main_source(citations)
                provider = event.provider
                files, workspace = event.files, event.workspace
                finish_reason = event.finish_reason
    except LLMError as exc:
        if not renderer.started:
            raise
        log.warning(
            "stream_truncated", chat_id=message.chat_id, chars=len(answer), error=str(exc)[:200]
        )
        await show_rest()
        answer += TRUNCATED
        truncated = True
        await renderer.feed(TRUNCATED)
    finally:
        if paced is not None:
            await paced.aclose()
        # There is one only when no text took it over: a failure, or a reply
        # that is only a file.
        await _drop_status(message, renderer)
    if not truncated:
        await show_rest()
        if finish_reason == "length" and answer:
            log.info("reply_ran_out", chat_id=message.chat_id, chars=len(answer), streamed=True)
            truncated = True
            await renderer.feed(RAN_OUT)

    # After the loop by necessity as well as by choice: the serving model and
    # the sources arrive on the final frame, because with a models array the
    # server picks, and the citations are only complete once the answer is.
    # Fed rather than added to `answer`, which is what gets stored.
    # Nothing at all for a reply that is only a file: a message holding the
    # tag alone would be noise, and the tag rides the file instead.
    linked = linker.shown if linker is not None else set()
    footer = sources_footer(citations, linked) + receipts.footer() if answer else ""
    tag = model_tag(served_by) if served_by and answer else ""
    upgraded = (
        None if truncated else _rich_markdown(answer, footer, tag, maths_on=rich, replies=replies)
    )
    if await renderer.finish(footer, tag, fold=fold and not truncated and upgraded is None):
        log.info("reply_folded", chat_id=message.chat_id, streamed=True)
    if replies and not truncated and renderer.messages > 1:
        # Known only once finished: the footers can carry it into a second
        # message. A fold needs one message, so a long answer never folded.
        upgraded = _rich_markdown(answer, footer, tag, maths_on=rich, replies=True, long=True)
        if upgraded is None:
            log.info("rich_skipped", chat_id=message.chat_id, reason="too long")
    if upgraded is not None:
        await _upgrade_to_rich(message, renderer, upgraded)
    log.info(
        "stream_rendered",
        messages=renderer.messages,
        edits=renderer.edits,
        dropped_edits=renderer.dropped_edits,
        links_beside=len(links),
    )
    answer = without_links(answer, links)
    return answer, served_by, tokens, citations, provider, files, workspace, finish_reason


async def _drop_status(message: Message, renderer: StreamRenderer) -> None:
    """Delete a progress message the answer did not take over. Never raises."""
    status = renderer.drop_status()
    if status is None:
        return
    try:
        await message.get_bot().delete_message(chat_id=message.chat_id, message_id=status)
    except TelegramError as exc:
        log.warning("status_not_deleted", chat_id=message.chat_id, error=str(exc)[:200])


async def _upgrade_to_rich(
    message: Message, renderer: StreamRenderer, upgraded: _RichReply
) -> None:
    """Turn a finished streamed answer into a rich message, its formulas rendered (Phase 39).

    An answer in several messages only for a `long` reason (Phase 40f): the
    first is edited to hold the whole answer, then the rest are deleted.
    Edit first, so a refused edit leaves the answer exactly as it streamed
    and loses nothing; a deletion that fails is logged and the rest still
    go, leaving that part of the answer shown twice rather than missing.
    Never raises.
    """
    ids = renderer.message_ids
    if not ids or (len(ids) > 1 and upgraded.reason != "long"):
        log.info("rich_skipped", chat_id=message.chat_id, reason="several messages")
        return
    bot = message.get_bot()
    try:
        await edit_to_rich(bot, message.chat_id, ids[0], upgraded.markdown)
    except TelegramError as exc:
        log.warning("rich_rejected", chat_id=message.chat_id, stage="edit", error=str(exc)[:200])
        return
    deleted = 0
    for extra in ids[1:]:
        try:
            await bot.delete_message(chat_id=message.chat_id, message_id=extra)
        except TelegramError as exc:
            log.warning(
                "rich_delete_failed",
                chat_id=message.chat_id,
                message_id=extra,
                error=str(exc)[:200],
            )
        else:
            deleted += 1
    log.info(
        "rich_sent",
        chat_id=message.chat_id,
        reason=upgraded.reason,
        streamed=True,
        formulas=upgraded.formulas,
        chars=len(upgraded.markdown),
        messages=len(ids),
        deleted=deleted,
    )


def _addressed_since(bot_data: dict[str, Any], chat_id: int, since: dt.datetime | None) -> bool:
    """Whether someone addressed the bot in this chat at or after `since`.

    By message date, which Telegram gives to the second, so `since` is
    compared at the same precision. Nothing noted, as after a restart, is not
    addressed.
    """
    if since is None:
        return False
    addressed = bot_data.get(ADDRESSED_KEY)
    started = addressed.get(chat_id) if isinstance(addressed, dict) else None
    return started is not None and started >= since.replace(microsecond=0)


async def chime_in(
    bot: Bot,
    bot_data: dict[str, Any],
    row: Chatter,
    *,
    yield_after: dt.datetime | None = None,
    following: bool = False,
) -> bool:
    """Answer a kept group message nobody addressed to the bot. True if it spoke.

    The ordinary turn, from the pin and the budget to the persona, memories
    and kept chatter, with three differences. The turn says nobody asked.
    Nothing is streamed or searched: it is a short aside, and a search would
    double what joining in costs. And a failure says nothing at all, because
    nobody is waiting for an answer and an apology would be the bot speaking
    unasked to say it has nothing to say.

    The message answered moves from `chatter` into history, as the user turn
    before the reply, so history keeps alternating and /retry works on it.

    It yields to anyone who addressed the bot since `yield_after`, the last
    message of the lull it is answering: checked before the turn is built and
    again just before sending. The lull's gate cannot see a mention that
    lands while the chime is being written, and on 2026-10-03 one did, about
    the same message: the bot answered it twice, a second apart. The answer
    somebody asked for always wins.

    `following` is a message said back to the bot soon after it spoke (Phase
    53): the same turn under a note that says so, counted as its own kind.
    """
    database = cast(Database, bot_data[DB_KEY])
    if _addressed_since(bot_data, row.chat_id, yield_after):
        log.info("chime_yielded", chat_id=row.chat_id, stage="before")
        return False
    # The message being answered, rebuilt from what was kept: its chat and ID
    # are what a reply needs. Only an allowlisted group was ever kept.
    message = Message(
        message_id=row.telegram_message_id,
        date=utc(row.created_at),
        chat=Chat(id=row.chat_id, type=ChatType.SUPERGROUP),
        text=row.text,
    )
    message.set_bot(bot)

    turn = await _prepare(message, bot_data, notify=False)
    if turn is None:
        return False
    user_content = conversation.render_user_content(row.text, row.speaker, None)
    chatter_note = _chatter_for(message, turn, before=row.telegram_message_id)
    # A chime offers no tools, so nothing is ever searched and the
    # background never needs dropping.
    composed = await _compose(
        row.chat_id,
        bot_data,
        turn,
        turn.past,
        user_content,
        question=row.text,
        chatter_text=chatter_note.text,
        unprompted=conversation.FOLLOWING_NOTE if following else True,
    )
    payload = composed.payload
    receipts = _receipts_for(message, composed)

    async with TypingIndicator(
        lambda: bot.send_chat_action(chat_id=row.chat_id, action=ChatAction.TYPING)
    ) as typing:
        try:
            completion = await turn.chain.complete(payload)
        except LLMError as exc:
            log.warning("chime_failed", chat_id=row.chat_id, error=str(exc)[:200])
            return False
        if not completion.text:
            log.warning("chime_failed", chat_id=row.chat_id, error="empty completion")
            return False
        text = receipts.resolve(completion.text)
        if _addressed_since(bot_data, row.chat_id, yield_after):
            # The completion is spent, but nothing about it was said or kept.
            log.info("chime_yielded", chat_id=row.chat_id, stage="after", cost_usd=completion.cost)
            return False
        await typing.stop()
        # Shown, never stored, as on a reply that was asked for.
        ran_out = completion.finish_reason == "length"
        if ran_out:
            log.info("reply_ran_out", chat_id=row.chat_id, stage="chime")
        try:
            await _send_answer(
                message,
                text + RAN_OUT if ran_out else text,
                receipts.footer(),
                model_tag(completion.model) if completion.model else "",
                fold=_folds(message, bot_data) and not ran_out,
                rich=_rich(bot_data) and not ran_out,
                replies=_rich_replies(bot_data) and not ran_out,
            )
        except TelegramError as exc:
            log.warning("chime_send_failed", chat_id=row.chat_id, error=str(exc)[:200])
            return False

    generated = _Generated(
        answer=text,
        served_by=completion.model,
        tokens=completion.tokens,
        citations=(),
        provider=completion.provider,
        finish_reason=completion.finish_reason,
    )
    measured = _measure(message, generated, payload)
    async with database.session() as db:
        await history.append(
            db,
            chat_id=row.chat_id,
            role="user",
            content=user_content,
            speaker=row.speaker,
            telegram_message_id=row.telegram_message_id,
        )
        await history.append(
            db,
            chat_id=row.chat_id,
            role="assistant",
            content=text,
            model=completion.model,
            voice=voice_id(turn.persona),
        )
        await chatter.delete(db, row.id)
        kind = CHIME_FOLLOW if following else CHIME
        await _record_usage(db, message, generated, measured, streamed=False, kind=kind)
    _log_replied(
        message,
        generated,
        measured,
        payload,
        streamed=False,
        quoted=False,
        persona=turn.persona,
        chatter_lines=chatter_note.kept,
        chimed=True,
    )
    return True
