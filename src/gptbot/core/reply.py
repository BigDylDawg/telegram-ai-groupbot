"""Replying to a message that may no longer be there.

Telegram rejects a reply whose target has been deleted: the send fails with
`BadRequest: message to be replied not found`. A user deleting their own
message while the bot is still answering is ordinary behaviour, not an error
state, and the answer is still worth delivering, so the reply degrades to a
plain message in the same chat rather than failing.

This mattered more than a lost reply. Every error path in `handlers/chat.py`
answers with `message.reply_text`, so a deleted target failed the reply, then
failed the apology about the reply, and surfaced as an unhandled exception with
a full traceback in the log.

`reply_html` is the second rescue this module carries: Telegram can also
reject a message outright because the HTML does not parse, or because a
render-length estimate elsewhere turned out to be wrong and the message is
still too long. Either way the reply must not be silently lost.

The third is Telegram's flood control, `RetryAfter`. A group in slow mode
holds a bot that is not an admin to one message per interval, edits exempt,
so a stream never meets it and two messages sent back to back always do:
until 2026-11-25 every `/compare` in a 10 second slow mode group showed the
first answer and lost the second, both paid for, and the apology after it.
Every send here waits out the interval Telegram names and tries again, but
only up to `MAX_FLOOD_WAIT`: updates are handled one at a time, so honouring
a real flood ban of minutes would stall the whole bot behind one reply.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Awaitable, Callable, Sequence
from html import escape as escape_html
from typing import Any

from telegram import (
    InlineKeyboardMarkup,
    InputMediaDocument,
    InputMediaPhoto,
    LinkPreviewOptions,
    Message,
)
from telegram.constants import ChatType, DiceEmoji, ParseMode
from telegram.error import BadRequest, RetryAfter, TelegramError

from gptbot.log import get_logger

log = get_logger(__name__)

# Telegram has used both wordings. Matched on the text because the API gives no
# error code to distinguish this from any other BadRequest, and the rest of them
# (unparseable HTML, a chat the bot was removed from) must keep propagating.
_TARGET_GONE = ("message to be replied not found", "reply message not found")

# Also matched on text, for the same reason. Both mean Telegram refused the
# HTML: it either could not parse it, or (rarely, since callers are expected
# to pre-check rendered length) it was still too long once rendered. Anything
# else, a deleted chat or an unrelated 400, must keep propagating.
_HTML_REJECTED = ("can't parse entities", "message is too long")

# Slow mode intervals run from 10 seconds to an hour. A wait past this is
# re-raised rather than slept through, since nothing else is answered meanwhile.
MAX_FLOOD_WAIT = 30.0
# Sends of one call, the first included. Slow mode names the time exactly, so
# a second refusal means something else is sending into the same chat.
FLOOD_ATTEMPTS = 3
# Added to every wait. The hint is whole seconds rounded down: two sends 0.27s
# apart in a 10 second slow mode were told 9, so the hint alone lands inside.
FLOOD_MARGIN = 1.0

# Past this an upload gets longer than the request's own 20 seconds, by its
# size at this pace: a 50 MB file has 100. Nothing else is answered meanwhile,
# so the pace is one a slow line still makes, not one any line would.
SLOW_UPLOAD_BYTES = 10_000_000
UPLOAD_BYTES_PER_SECOND = 500_000
UPLOAD_READ_TIMEOUT = 60.0

# Patched by tests, so nothing really waits.
_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


def retry_seconds(exc: RetryAfter) -> float:
    """How long Telegram asked for, in seconds.

    A timedelta under PTB_TIMEDELTA, which the image sets, and an int
    otherwise, so both are normalised rather than assuming either.
    """
    hint = exc.retry_after
    return hint.total_seconds() if isinstance(hint, dt.timedelta) else float(hint)


async def _flood_safe[T](
    send: Callable[[], Awaitable[T]], chat_id: int, *, attempts: int = FLOOD_ATTEMPTS
) -> T:
    """`send()`, waiting out flood control a bounded number of times."""
    for attempt in range(attempts):
        try:
            return await send()
        except RetryAfter as exc:
            wait = retry_seconds(exc)
            if wait > MAX_FLOOD_WAIT or attempt + 1 == attempts:
                raise
            log.info("flood_wait", chat_id=chat_id, seconds=wait, attempt=attempt + 1)
            await _sleep(wait + FLOOD_MARGIN)
    raise AssertionError("unreachable")  # pragma: no cover


# For a message a model wrote or worded, outside an answer (which passes
# `link_preview`'s). Telegram opens a previewed link itself, as the message is
# sent, so a link a planted line had the model write, with something from the
# chat in it, would reach whoever runs that site with nobody tapping it.
NO_PREVIEW = LinkPreviewOptions(is_disabled=True)


def link_preview(url: str | None, text: str) -> LinkPreviewOptions:
    """The link preview for one message of an answer (Phase 40e, the owner's choice).

    A small card of `url`, the answer's main source, on the message that
    carries it (as written, or as an href, escaped); no preview at all on
    every other. Without options Telegram previews the first link in full
    size, which on a searched answer was the first source, as a large card.
    Only the message holding the link: a long answer split in two must not
    show the same card twice, under a part that has no link in it.
    """
    if url and (url in text or escape_html(url, quote=True) in text):
        return LinkPreviewOptions(url=url, prefer_small_media=True)
    return NO_PREVIEW


def _target_is_gone(exc: BadRequest) -> bool:
    text = str(exc).lower()
    return any(phrase in text for phrase in _TARGET_GONE)


def html_rejected(exc: BadRequest) -> bool:
    """Whether `exc` is Telegram refusing a message's HTML, not something else."""
    text = str(exc).lower()
    return any(phrase in text for phrase in _HTML_REJECTED)


async def reply(
    message: Message,
    text: str,
    *,
    parse_mode: str | None = None,
    reply_markup: InlineKeyboardMarkup | None = None,
    link_preview_options: LinkPreviewOptions | None = None,
    attempts: int = FLOOD_ATTEMPTS,
) -> Message:
    """Reply to `message`, falling back to a plain send if it has been deleted.

    `link_preview_options` None is Telegram's default, a full-size card of
    the first link: the bot's answers pass `link_preview`'s instead.
    `attempts` of 1 raises flood control rather than waiting it out.
    """
    try:
        return await _flood_safe(
            lambda: message.reply_text(
                text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
                link_preview_options=link_preview_options,
            ),
            message.chat_id,
            attempts=attempts,
        )
    except BadRequest as exc:
        if not _target_is_gone(exc):
            raise
        # Never dropped silently: this is indistinguishable from a lost reply
        # in the log otherwise, and only one of the two is a bug.
        log.info("reply_target_gone", chat_id=message.chat_id, message_id=message.message_id)
        # The keyboard has to survive the fallback too. A /model reply that
        # degrades to a plain send and loses its buttons is a dead end. So do
        # the preview options, or the fallback shows the card they turned off.
        return await _flood_safe(
            lambda: message.get_bot().send_message(
                chat_id=message.chat_id,
                text=text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
                link_preview_options=link_preview_options,
            ),
            message.chat_id,
            attempts=attempts,
        )


async def reply_status(message: Message, html: str) -> int | None:
    """Reply with a progress line (core/progress.py). Its message ID, or None if it was not sent.

    As `reply` sends, since the answer takes this message over, but tried once:
    in slow mode the interval belongs to the answer. And not at all where slow
    mode outlasts MAX_FLOOD_WAIT. A line no answer takes over is deleted, and
    the picture, file or apology sent instead would be refused, not waited for.
    """
    try:
        if await _slow_mode(message) > MAX_FLOOD_WAIT:
            return None
        sent = await reply(
            message,
            html,
            parse_mode=ParseMode.HTML,
            link_preview_options=LinkPreviewOptions(is_disabled=True),
            attempts=1,
        )
    except TelegramError as exc:
        log.info("status_not_sent", chat_id=message.chat_id, error=str(exc)[:200])
        return None
    return sent.message_id


async def _slow_mode(message: Message) -> float:
    """The chat's slow mode in seconds, 0 without one. Asked of Telegram: no message says."""
    if message.chat.type != ChatType.SUPERGROUP:
        return 0.0
    delay = (await message.get_bot().get_chat(message.chat_id)).slow_mode_delay
    return delay.total_seconds() if isinstance(delay, dt.timedelta) else float(delay or 0)


def _upload_time(size: int) -> dict[str, float]:
    """Longer timeouts for an upload the usual 20 seconds may not cover; none for a small one.

    The whole file is one write to httpx, so the write timeout is for all of it.
    """
    if size <= SLOW_UPLOAD_BYTES:
        return {}
    return {
        "write_timeout": size / UPLOAD_BYTES_PER_SECOND,
        "read_timeout": UPLOAD_READ_TIMEOUT,
    }


async def reply_photo(message: Message, photo: bytes, *, caption: str | None = None) -> Message:
    """Reply with `photo`, falling back to a plain send if `message` has been deleted.

    As `reply` does for text: a picture or a chart takes long enough to make
    that the question is sometimes gone by the time it is ready. `caption`
    is HTML. Any other BadRequest propagates, such as a photo Telegram will
    not take, which the caller may send another way.
    """
    parse_mode = ParseMode.HTML if caption else None
    try:
        return await _flood_safe(
            lambda: message.reply_photo(photo=photo, caption=caption, parse_mode=parse_mode),
            message.chat_id,
        )
    except BadRequest as exc:
        if not _target_is_gone(exc):
            raise
        log.info("reply_target_gone", chat_id=message.chat_id, message_id=message.message_id)
        return await _flood_safe(
            lambda: message.get_bot().send_photo(
                chat_id=message.chat_id, photo=photo, caption=caption, parse_mode=parse_mode
            ),
            message.chat_id,
        )


async def reply_document(
    message: Message, document: bytes, *, filename: str, caption: str | None = None
) -> Message:
    """Reply with `document` under `filename`, as `reply_photo` does with a photo."""
    parse_mode = ParseMode.HTML if caption else None
    times: dict[str, Any] = _upload_time(len(document))
    try:
        return await _flood_safe(
            lambda: message.reply_document(
                document=document,
                filename=filename,
                caption=caption,
                parse_mode=parse_mode,
                **times,
            ),
            message.chat_id,
        )
    except BadRequest as exc:
        if not _target_is_gone(exc):
            raise
        log.info("reply_target_gone", chat_id=message.chat_id, message_id=message.message_id)
        return await _flood_safe(
            lambda: message.get_bot().send_document(
                chat_id=message.chat_id,
                document=document,
                filename=filename,
                caption=caption,
                parse_mode=parse_mode,
                **times,
            ),
            message.chat_id,
        )


async def reply_media_group(
    message: Message, media: Sequence[InputMediaPhoto | InputMediaDocument], *, size: int = 0
) -> tuple[Message, ...]:
    """Reply with `media` as one album, as `reply_photo` does with a photo (Phase 40d).

    Two to ten items, photos with photos or documents with documents: Telegram
    groups a document only with other documents. A caption rides the item it
    was given to. One send, so slow mode is waited out once, as for any
    other; whether Telegram counts an album as one message or several against
    the interval is not known, and nothing here depends on either. Any other
    BadRequest propagates, such as an album Telegram will not take, which the
    caller may send another way. `size` is the album's in bytes, for the time
    its upload is given.
    """
    times: dict[str, Any] = _upload_time(size)
    try:
        return await _flood_safe(
            lambda: message.reply_media_group(media=media, **times), message.chat_id
        )
    except BadRequest as exc:
        if not _target_is_gone(exc):
            raise
        log.info("reply_target_gone", chat_id=message.chat_id, message_id=message.message_id)
        return await _flood_safe(
            lambda: message.get_bot().send_media_group(
                chat_id=message.chat_id, media=media, **times
            ),
            message.chat_id,
        )


async def reply_poll(
    message: Message,
    question: str,
    options: list[str],
    *,
    multiple: bool = False,
    shuffle: bool = False,
    hide_results: bool = False,
    open_period: int | None = None,
) -> Message:
    """Reply with a native anonymous poll, as `reply_photo` does with a photo.

    Anonymous always: who voted for what is nobody's business but Telegram's,
    and the bot never reads the votes. Any other BadRequest propagates, such
    as a group that does not let members (or the bot) send polls.

    Only the settings asked for are sent (Phase 40a), so a plain poll is the
    same request it always was. `hide_results` with no `open_period` would
    hide the results for good, since nothing here closes a poll: the caller
    refuses that.
    """
    settings: dict[str, Any] = {}
    if multiple:
        settings["allows_multiple_answers"] = True
    if shuffle:
        settings["shuffle_options"] = True
    if hide_results:
        settings["hide_results_until_closes"] = True
    if open_period is not None:
        settings["open_period"] = open_period
    try:
        return await _flood_safe(
            lambda: message.reply_poll(
                question=question, options=options, is_anonymous=True, **settings
            ),
            message.chat_id,
        )
    except BadRequest as exc:
        if not _target_is_gone(exc):
            raise
        log.info("reply_target_gone", chat_id=message.chat_id, message_id=message.message_id)
        return await _flood_safe(
            lambda: message.get_bot().send_poll(
                chat_id=message.chat_id,
                question=question,
                options=options,
                is_anonymous=True,
                **settings,
            ),
            message.chat_id,
        )


async def reply_dice(message: Message, emoji: str = DiceEmoji.DICE) -> Message:
    """Reply with Telegram's own die, rolled by Telegram.

    The face is on the returned message (`dice.value`) the moment the send
    returns, before the animation has finished playing in anyone's chat.
    """
    try:
        return await _flood_safe(lambda: message.reply_dice(emoji=emoji), message.chat_id)
    except BadRequest as exc:
        if not _target_is_gone(exc):
            raise
        log.info("reply_target_gone", chat_id=message.chat_id, message_id=message.message_id)
        return await _flood_safe(
            lambda: message.get_bot().send_dice(chat_id=message.chat_id, emoji=emoji),
            message.chat_id,
        )


async def reply_html(
    message: Message,
    html: str,
    source: str,
    *,
    reply_markup: InlineKeyboardMarkup | None = None,
    link_preview_options: LinkPreviewOptions | None = None,
) -> Message:
    """Reply with `html` at Telegram's HTML parse mode.

    Falls back to sending `source` as plain text if Telegram refuses the
    HTML, either because it does not parse (a converter bug) or because it is
    still too long once rendered (a render-length estimate upstream was
    wrong). Either way the reply must not be lost, so it goes out unformatted
    rather than not at all, and the rejection is logged so it is never silent.

    `source` must be the model's own markdown, never `html`: sending the
    escaped HTML as plain text would show the reader literal `&amp;` and
    `<b>` rather than the characters the model wrote.

    Both attempts get `reply`'s own deleted-target fallback, since each is a
    separate call into it. `link_preview_options` goes on both, so the plain
    fallback previews what the HTML would have.
    """
    sent, _ = await reply_html_reporting(
        message,
        html,
        source,
        reply_markup=reply_markup,
        link_preview_options=link_preview_options,
    )
    return sent


async def reply_html_reporting(
    message: Message,
    html: str,
    source: str,
    *,
    reply_markup: InlineKeyboardMarkup | None = None,
    link_preview_options: LinkPreviewOptions | None = None,
) -> tuple[Message, bool]:
    """`reply_html`, and whether the HTML itself was delivered.

    False when Telegram refused it and `source` went out as plain text: a
    caller logging what the HTML did (a fold) must not log it then.
    """
    try:
        sent = await reply(
            message,
            html,
            parse_mode=ParseMode.HTML,
            reply_markup=reply_markup,
            link_preview_options=link_preview_options,
        )
    except BadRequest as exc:
        if not html_rejected(exc):
            raise
        log.warning("html_rejected", chat_id=message.chat_id, error=str(exc)[:200])
        plain = await reply(
            message,
            source,
            parse_mode=None,
            reply_markup=reply_markup,
            link_preview_options=link_preview_options,
        )
        return plain, False
    return sent, True
