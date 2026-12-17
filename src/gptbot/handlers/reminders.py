"""/remind, /reminders, /timezone, their buttons, and the job that sends reminders when due.

Thin like every handler. The model reads a request in chat/reminders.py, the
rows live in db/reminders.py, and this file parses, delegates and replies.

A reminder fires as plain text and asks no model anything, so it still arrives
when every model is down, the pool is congested, or the budget is spent.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace
from typing import Any, cast
from zoneinfo import ZoneInfo

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message, ReplyParameters, Update
from telegram.constants import ChatAction, KeyboardButtonStyle, ParseMode
from telegram.error import BadRequest, ChatMigrated, NetworkError, RetryAfter, TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import reminders as reading
from gptbot.chat.clock import resolve
from gptbot.chat.defuse import defuse
from gptbot.core.formatting import TIME_AS_WRITTEN, TIME_LOCAL, escape, time_tag
from gptbot.core.identity import CHAT_OWNER_ROLES
from gptbot.core.reply import NO_PREVIEW, reply
from gptbot.core.typing_indicator import TypingIndicator
from gptbot.db import chatter, preferences, reminders, usage
from gptbot.db.models import REMINDER, Reminder
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers.chat import BUDGET_USD_KEY, CATALOGUE_KEY, CHAIN_KEY, DB_KEY
from gptbot.handlers.commands import owner_or_role
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.chain import ModelChain
from gptbot.llm.errors import LLMError
from gptbot.llm.reminder import ReminderOutcome, ReminderSetter
from gptbot.llm.spend import Wall, free_entries
from gptbot.log import get_logger

log = get_logger(__name__)

# Callback data. "undo" is the button on a confirmation and "cancel" a button
# on the /reminders list: they redraw different messages, so they say which.
REMIND_PREFIX = "rem:"
UNDO_PREFIX = f"{REMIND_PREFIX}undo:"
CANCEL_PREFIX = f"{REMIND_PREFIX}cancel:"

# Per chat, so one busy group cannot fill the table for everyone else.
MAX_PENDING_PER_CHAT = 25
# How often the job looks for due reminders, and so how late one can be.
DELIVERY_INTERVAL_SECONDS = 20
DELIVERY_BATCH = 20
# Past this, a reminder says it is late rather than passing as on time.
LATE_AFTER = dt.timedelta(minutes=5)
# Past this, a delivery that keeps failing on the network is given up on.
GIVE_UP_AFTER = dt.timedelta(days=1)

# bot_data key for REMINDER_TIMEZONE, the zone of a chat with no /timezone.
ZONE_KEY = "reminder_zone"

ALARM = "⏰"
LIST_COLUMNS = 3

# How a reminder's time is marked for each reader's zone (Phase 40b, tg-time).
# The confirmation and /reminders keep the chat-zone text as written: they
# are how a person catches a misread time, so they must say the time the bot
# understood, zone and all, and Telegram offers the reader's own on a tap.
# The late note is only information, so the client draws it in the reader's.
DUE_TIME_FORMAT = TIME_AS_WRITTEN
LATE_TIME_FORMAT = TIME_LOCAL

USAGE = (
    "Tell me what and when, like /remind tomorrow at 5pm to call mum, or "
    "/remind every weekday at 9am to stretch. Send it as a reply to a message, like "
    "/remind tomorrow at 9, to be reminded of that message. Clock times here are read "
    "in {zone}; /timezone changes that. /reminders lists what is waiting."
)
# What a reminder anchored to a message with no text says: it replies to it.
REPLIED_ONLY = "the message this replies to"
TIMEZONE_SHOWN = (
    "Reminders here read clock times in <b>{zone}</b>{note} (it is {now} there now).\n"
    "Change it with /timezone and a zone name, like /timezone Europe/London, "
    "or /timezone default."
)
TIMEZONE_SET = "Done. Reminders here now read clock times in <b>{zone}</b> (it is {now} there now)."
TIMEZONE_UNKNOWN = (
    "I do not know a timezone called {name}. Use a name like America/Chicago, "
    "Europe/London or Asia/Tokyo, or UTC. Abbreviations such as CST are not enough: "
    "several places share each one."
)
DEFAULT_WORDS = {"default", "reset", "clear"}
TOO_MANY = "This chat already has {limit} reminders waiting. Cancel one with /reminders first."
PARSE_FAILED = "I could not read that reminder just now. Try again shortly."
OVER_BUDGET = "I have spent this month's budget and have no free model to read that with. {reset}"
NONE_PENDING = "No reminders waiting in this chat. Set one with /remind."
GONE = "That reminder has already gone off or been cancelled."
NOT_YOURS = "Only whoever set this reminder, the bot's owner, or the group's owner can cancel it."


def default_zone(bot_data: dict[str, Any]) -> str:
    """REMINDER_TIMEZONE, already checked at startup, or UTC."""
    configured = bot_data.get(ZONE_KEY)
    return configured if isinstance(configured, str) and configured else "UTC"


async def chat_zone(db: Any, bot_data: dict[str, Any], chat_id: int) -> ZoneInfo:
    """The zone this chat's reminders read clock times in.

    Validated on read like a pin: a stored name that no longer resolves (the
    zone database changed under it) degrades to the default, is cleared, and
    is logged, rather than failing every /remind in the chat.
    """
    stored = await preferences.get_timezone(db, chat_id)
    if stored is not None:
        resolved = resolve(stored)
        if resolved is not None:
            return ZoneInfo(resolved)
        log.warning("reminder_zone_stale", chat_id=chat_id, zone=stored)
        await preferences.set_timezone(db, chat_id, None)
    return ZoneInfo(default_zone(bot_data))


def _series_zone(reminder: Reminder) -> ZoneInfo:
    """The zone a stored reminder was set in; UTC for one from before zones existed."""
    resolved = resolve(reminder.timezone) if reminder.timezone else None
    return ZoneInfo(resolved) if resolved else reading.UTC


def render_confirmation(
    due: dt.datetime,
    text: str,
    now: dt.datetime,
    zone: ZoneInfo = reading.UTC,
    *,
    repeat: str | None = None,
    anchor: dt.datetime | None = None,
    ends: dt.datetime | None = None,
) -> str:
    if repeat is not None and anchor is not None:
        described = escape(reading.describe_repeat(repeat, anchor, zone.key))
        if ends is not None:
            described += " " + _end_tag(ends, zone)
        return (
            f"{ALARM} Got it. I will remind you "
            f"<b>{described}</b>, starting "
            f"{_due_tag(due, zone)} ({reading.until(due - now)}):\n{escape(text)}"
        )
    return (
        f"{ALARM} Got it. I will remind you <b>{_due_tag(due, zone)}</b> "
        f"({reading.until(due - now)}):\n{escape(text)}"
    )


def _due_tag(due: dt.datetime, zone: ZoneInfo) -> str:
    """The time understood, as written in the chat's zone, marked for each reader's own."""
    return time_tag(due, reading.when(due, zone), DUE_TIME_FORMAT)


def _end_tag(ends: dt.datetime, zone: ZoneInfo) -> str:
    """A series' end as HTML, the words `reading.describe_end` writes for the model's note."""
    return f"until {time_tag(ends, reading.when(ends, zone), DUE_TIME_FORMAT)}"


def undo_keyboard(reminder_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Cancel",
                    callback_data=f"{UNDO_PREFIX}{reminder_id}",
                    style=KeyboardButtonStyle.DANGER,
                )
            ]
        ]
    )


def render_list(waiting: list[Reminder], now: dt.datetime, zone: ZoneInfo = reading.UTC) -> str:
    lines = ["<b>Reminders waiting here</b>", ""]
    for number, reminder in enumerate(waiting, start=1):
        due = reminders.utc(reminder.due_at)
        who = f", for {escape(reminder.name)}" if reminder.name else ""
        series = ""
        if reminder.repeat is not None and reminder.anchor_at is not None:
            series_zone = _series_zone(reminder)
            described = escape(
                reading.describe_repeat(
                    reminder.repeat, reminders.utc(reminder.anchor_at), series_zone.key
                )
            )
            if reminder.ends_at is not None:
                described += " " + _end_tag(reminders.utc(reminder.ends_at), series_zone)
            series = f", repeating {described}"
        lines.append(
            f"{number}. <b>{_due_tag(due, zone)}</b> ({reading.until(due - now)})"
            f"{series}{who}: {escape(reminder.text)}"
        )
    lines += ["", "Tap a number to cancel a reminder you set. Cancelling a repeat ends it."]
    return "\n".join(lines)


def list_keyboard(waiting: list[Reminder]) -> InlineKeyboardMarkup:
    buttons = [
        InlineKeyboardButton(
            f"Cancel {number}",
            callback_data=f"{CANCEL_PREFIX}{reminder.id}",
            style=KeyboardButtonStyle.DANGER,
        )
        for number, reminder in enumerate(waiting, start=1)
    ]
    return InlineKeyboardMarkup(
        [buttons[i : i + LIST_COLUMNS] for i in range(0, len(buttons), LIST_COLUMNS)]
    )


def render_delivery(reminder: Reminder, now: dt.datetime) -> str:
    """The reminder itself. A mention, so it notifies the person in a group."""
    if reminder.user_id is not None:
        who = f'<a href="tg://user?id={reminder.user_id}">{escape(reminder.name or "you")}</a>'
        text = f"{ALARM} {who}, reminder: {escape(reminder.text)}"
    else:
        text = f"{ALARM} Reminder: {escape(reminder.text)}"
    due = reminders.utc(reminder.due_at)
    if now - due > LATE_AFTER:
        late = time_tag(due, reading.when(due, _series_zone(reminder)), LATE_TIME_FORMAT)
        text += f"\n\n<i>Late: this was due {late}.</i>"
    return text


@dataclass(frozen=True)
class Anchor:
    """The message a /remind replies to (Phase 33): what to link back to, and its text."""

    message_id: int
    # Defused, on one line and clipped: the "what" when the request names none.
    text: str
    # Who wrote it, so an opted-out member's words are never kept (anchor_for).
    author_id: int | None = None


def reply_anchor(message: Message) -> Anchor | None:
    """The message this /remind replies to, or None when it replies to nothing.

    In a forum topic every message arrives as a reply to the topic's opening
    service message, which is no anchor. A highlighted part is what the person
    meant, as with a quoted reply. A message with no text (a sticker, a photo
    without a caption) still anchors: the reminder replies to it.
    """
    replied = message.reply_to_message
    if replied is None or replied.forum_topic_created is not None:
        return None
    span = message.quote.text.strip() if message.quote is not None else ""
    text = span or replied.text or replied.caption or ""
    cleaned = defuse(" ".join(text.split()))[: reading.MAX_TEXT_CHARS]
    author = replied.from_user
    return Anchor(
        message_id=replied.message_id,
        text=cleaned or REPLIED_ONLY,
        author_id=author.id if author is not None else None,
    )


async def anchor_for(message: Message, database: Database) -> Anchor | None:
    """reply_anchor, with someone else's words left out when an owner opted them out.

    Their message is still linked, so the reminder replies to it, but its text
    is never stored in a reminder that may repeat for months: /optout keeps
    nothing a member says, and their /forgetme would not reach this table.
    """
    anchor = reply_anchor(message)
    asker = message.from_user.id if message.from_user is not None else None
    if anchor is None or anchor.author_id is None or anchor.author_id == asker:
        return anchor
    async with database.session() as db:
        withheld = await chatter.opted_out(db, message.chat_id, anchor.author_id)
    if not withheld:
        return anchor
    log.info("reminder_anchor_text_withheld", chat_id=message.chat_id)
    return replace(anchor, text=REPLIED_ONLY)


@dataclass(frozen=True)
class _Attempt:
    """What came of one request to set a reminder, from /remind or from the model."""

    now: dt.datetime
    zone: ZoneInfo
    reminder_id: int | None = None
    parsed: reading.Parsed | None = None
    # The sentence /remind answers with when nothing was set.
    refusal: str | None = None
    # The same as a key of llm/reminder.REASONS, for a note to the chat model.
    kind: str | None = None


async def _attempt(
    message: Message,
    bot_data: dict[str, Any],
    request: str,
    *,
    link_to: int,
    fallback: str | None = None,
    source: str,
) -> _Attempt:
    """Read `request`, check it, and store it, or say why not. Raises nothing but LLMError's kin.

    Shared by /remind and the set_reminder function, so the cap, the budget
    wall, the usage row and the checks in interpret() cannot drift apart.
    `link_to` is the message the reminder will reply to when it goes off.
    """
    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        waiting = await reminders.pending_count(db, message.chat_id)
        spent = await usage.month_to_date_cost(db)
        zone = await chat_zone(db, bot_data, message.chat_id)
    now = dt.datetime.now(tz=dt.UTC).replace(microsecond=0)
    if waiting >= MAX_PENDING_PER_CHAT:
        log.info("reminder_refused", chat_id=message.chat_id, reason="full", source=source)
        return _Attempt(
            now=now, zone=zone, refusal=TOO_MANY.format(limit=MAX_PENDING_PER_CHAT), kind="full"
        )

    # The shared chain, never the turn's: it offers no functions, so reading
    # the request cannot ask to set a reminder again.
    chain = cast(ModelChain, bot_data[CHAIN_KEY])
    wall = Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0))
    if wall.reached:
        # The same rule as a message: past the budget, only free models run.
        free, _ = await free_entries(chain.chain, cast(Catalogue, bot_data[CATALOGUE_KEY]))
        if not free:
            log.info("reminder_refused", chat_id=message.chat_id, reason="budget", source=source)
            return _Attempt(
                now=now,
                zone=zone,
                refusal=OVER_BUDGET.format(reset=wall.describe_reset()),
                kind="budget",
            )
        chain = chain.restricted_to(free)

    try:
        parsed, completion = await reading.parse(chain, request, now, zone, fallback=fallback)
    except LLMError as exc:
        log.warning(
            "reminder_parse_failed", chat_id=message.chat_id, error=str(exc)[:200], source=source
        )
        return _Attempt(now=now, zone=zone, refusal=PARSE_FAILED, kind="unavailable")

    user = message.from_user
    user_id = user.id if user else None
    reminder_id: int | None = None
    async with database.session() as db:
        # Counted whether or not the time was understood: the call was billed.
        # Marked as a reminder rather than a reply, so the budget sees the
        # spend while /stats and /model do not count it as an answer.
        await usage.record(
            db,
            chat_id=message.chat_id,
            model=completion.model or "unknown",
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cost=completion.cost,
            cached_tokens=completion.cached_tokens if completion.tokens else None,
            cache_write_tokens=completion.cache_write_tokens if completion.tokens else None,
            provider=completion.provider,
            kind=REMINDER,
            streamed=False,
        )
        if parsed.error is None and parsed.due is not None and parsed.text is not None:
            stored = await reminders.add(
                db,
                chat_id=message.chat_id,
                user_id=user_id,
                name=user.first_name if user else None,
                text=parsed.text,
                due_at=parsed.due,
                telegram_message_id=link_to,
                repeat=parsed.repeat,
                timezone=zone.key,
                anchor_at=parsed.anchor,
                ends_at=parsed.ends,
            )
            reminder_id = stored.id

    if reminder_id is None or parsed.due is None or parsed.text is None:
        refusal = parsed.error or reading.UNREADABLE
        kind = reading.refusal_kind(refusal)
        # The kind, never the sentence: one quotes the reading model's reason.
        log.info("reminder_refused", chat_id=message.chat_id, reason=kind, source=source)
        return _Attempt(now=now, zone=zone, parsed=parsed, refusal=refusal, kind=kind)

    log.info(
        "reminder_set",
        chat_id=message.chat_id,
        reminder_id=reminder_id,
        due_in_seconds=round((parsed.due - now).total_seconds()),
        repeat=parsed.repeat,
        source=source,
        linked=link_to != message.message_id,
    )
    return _Attempt(now=now, zone=zone, reminder_id=reminder_id, parsed=parsed)


def _confirmation(attempt: _Attempt) -> str:
    parsed = attempt.parsed
    assert parsed is not None and parsed.due is not None and parsed.text is not None
    return render_confirmation(
        parsed.due,
        parsed.text,
        attempt.now,
        attempt.zone,
        repeat=parsed.repeat,
        anchor=parsed.anchor,
        ends=parsed.ends,
    )


def _when(attempt: _Attempt) -> str:
    """The time a set reminder goes off, as the confirmation says it, for the model's note."""
    parsed = attempt.parsed
    assert parsed is not None and parsed.due is not None
    first = reading.when(parsed.due, attempt.zone)
    if parsed.repeat is None or parsed.anchor is None:
        return first
    described = reading.describe_repeat(parsed.repeat, parsed.anchor, attempt.zone.key)
    if parsed.ends is not None:
        described += " " + reading.describe_end(parsed.ends, attempt.zone.key)
    return f"{described}, starting {first}"


async def remind(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Read a reminder request with the model, store it, and confirm the time.

    The confirmation names the exact time understood and carries a Cancel
    button, because a model can misread "5" and the person is the only check.

    Sent as a reply (Phase 33), the reminder replies to that message when it
    goes off, and a request naming only a time ("/remind tomorrow at 9")
    takes the replied message's text as what to be reminded of.
    """
    message = update.effective_message
    if message is None:
        return
    request = defuse(" ".join(context.args or []).strip())
    bot_data = context.application.bot_data
    if not request:
        await reply(message, USAGE.format(zone=default_zone(bot_data)))
        return

    # Reading the request is a completion, so it counts against the same limit.
    if await chat_handler.throttled(message, bot_data):
        return

    anchor = await anchor_for(message, cast(Database, bot_data[DB_KEY]))
    bot = context.bot
    async with TypingIndicator(
        lambda: bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
    ):
        attempt = await _attempt(
            message,
            bot_data,
            request,
            link_to=anchor.message_id if anchor is not None else message.message_id,
            fallback=anchor.text if anchor is not None else None,
            source="command",
        )
    if attempt.reminder_id is None:
        await reply(message, attempt.refusal or reading.UNREADABLE)
        return
    await reply(
        message,
        _confirmation(attempt),
        parse_mode=ParseMode.HTML,
        reply_markup=undo_keyboard(attempt.reminder_id),
        link_preview_options=NO_PREVIEW,
    )


def setter_for(
    message: Message,
    bot_data: dict[str, Any],
    typing: TypingIndicator,
    *,
    redo: bool = False,
    redone_message_id: int | None = None,
) -> ReminderSetter:
    """The set_reminder function's work for one turn (Phase 33), handed to the chain.

    Reads and stores the request as /remind would, for the person whose
    message this is, linked back to that message, then posts the usual
    confirmation with its Cancel button before the answer starts. Never
    raises: anything that goes wrong is a reason in the note to the answer.
    A stored reminder whose confirmation could not be posted is deleted, so
    nobody is reminded of something they were never told was set.

    `redo` is /retry's: the function stays offered, so the redone answer is
    not left to claim it has no way to set one, and sets nothing. The note
    says whether a reminder linked to the redone message (`redone_message_id`)
    is waiting, read from the table rather than assumed.
    """

    async def set_reminder(request: str) -> ReminderOutcome:
        if redo:
            waiting = await _linked_to(message.chat_id, bot_data, redone_message_id)
            log.info("reminder_tool_redo", chat_id=message.chat_id, waiting=waiting is not None)
            return ReminderOutcome(
                reason="redo",
                when=(
                    reading.when(reminders.utc(waiting.due_at), _series_zone(waiting))
                    if waiting is not None
                    else None
                ),
            )
        reminder_id: int | None = None
        try:
            attempt = await _attempt(
                message,
                bot_data,
                defuse(request),
                link_to=message.message_id,
                source="model",
            )
            if attempt.reminder_id is None:
                return ReminderOutcome(reason=attempt.kind or "unreadable")
            reminder_id = attempt.reminder_id
            # The confirmation is the first message of the reply.
            await typing.stop()
            await reply(
                message,
                _confirmation(attempt),
                parse_mode=ParseMode.HTML,
                reply_markup=undo_keyboard(reminder_id),
                link_preview_options=NO_PREVIEW,
            )
            return ReminderOutcome(when=_when(attempt))
        except Exception:
            log.exception("reminder_tool_failed", chat_id=message.chat_id)
            if reminder_id is not None:
                database = cast(Database, bot_data[DB_KEY])
                async with database.session() as db:
                    await reminders.delete(db, reminder_id)
            return ReminderOutcome(reason="unavailable")

    return set_reminder


async def _linked_to(
    chat_id: int, bot_data: dict[str, Any], message_id: int | None
) -> Reminder | None:
    """The soonest reminder waiting in the chat that replies to `message_id`, if any."""
    if message_id is None:
        return None
    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        waiting = await reminders.for_chat(db, chat_id)
    return next((row for row in waiting if row.telegram_message_id == message_id), None)


async def list_reminders(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Every reminder waiting in this chat, soonest first, each with a cancel button."""
    message = update.effective_message
    if message is None:
        return
    bot_data = context.application.bot_data
    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        waiting = await reminders.for_chat(db, message.chat_id)
        zone = await chat_zone(db, bot_data, message.chat_id)
    if not waiting:
        await reply(message, NONE_PENDING)
        return
    now = dt.datetime.now(tz=dt.UTC)
    await reply(
        message,
        render_list(waiting, now, zone),
        parse_mode=ParseMode.HTML,
        reply_markup=list_keyboard(waiting),
        link_preview_options=NO_PREVIEW,
    )


async def on_reminder_action(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A Cancel tap, from a confirmation or from the /reminders list.

    Whoever set the reminder can cancel it, and so can the bot's owner or the
    group's owner. Anyone else is refused, an ordinary admin included: a
    friend's reminder is theirs.
    """
    query = update.callback_query
    chat = update.effective_chat
    if query is None or query.data is None or chat is None:
        return

    data = query.data
    prefix = next((p for p in (UNDO_PREFIX, CANCEL_PREFIX) if data.startswith(p)), None)
    raw = data.removeprefix(prefix) if prefix is not None else ""
    if prefix is None or not raw.isdigit():
        # Answered so no spinner is left turning, and logged so an ignored tap
        # does not read like one that never arrived.
        log.info("reminder_action_rejected", chat_id=chat.id, data=data)
        await query.answer()
        return

    database = cast(Database, context.application.bot_data[DB_KEY])
    reminder_id = int(raw)
    async with database.session() as db:
        target = await reminders.get(db, reminder_id)

    cancelled_text: str | None = None
    if target is None or target.chat_id != chat.id:
        await query.answer(GONE, show_alert=True)
    else:
        user = update.effective_user
        is_setter = user is not None and target.user_id is not None and user.id == target.user_id
        if not is_setter and not await owner_or_role(update, context, CHAT_OWNER_ROLES):
            log.info("reminder_cancel_refused", chat_id=chat.id, reminder_id=reminder_id)
            await query.answer(NOT_YOURS, show_alert=True)
            return
        async with database.session() as db:
            await reminders.delete(db, reminder_id)
        log.info(
            "reminder_cancelled", chat_id=chat.id, reminder_id=reminder_id, by_setter=is_setter
        )
        cancelled_text = target.text
        await query.answer("Cancelled.")

    if prefix == UNDO_PREFIX:
        # The confirmation becomes a record of what happened, with no button left.
        body = f"Cancelled: {escape(cancelled_text)}" if cancelled_text is not None else GONE
        await _edit(query, body, None)
        return

    async with database.session() as db:
        waiting = await reminders.for_chat(db, chat.id)
        zone = await chat_zone(db, context.application.bot_data, chat.id)
    if waiting:
        now = dt.datetime.now(tz=dt.UTC)
        await _edit(query, render_list(waiting, now, zone), list_keyboard(waiting))
    else:
        await _edit(query, NONE_PENDING, None)


async def _edit(query: object, text: str, markup: InlineKeyboardMarkup | None) -> None:
    """One edit per tap, outside the streaming pacing rule like the other keyboards."""
    try:
        await query.edit_message_text(  # type: ignore[attr-defined]
            text, parse_mode=ParseMode.HTML, reply_markup=markup
        )
    except BadRequest as exc:
        # A redraw identical to what is on screen, which Telegram rejects.
        if "not modified" not in str(exc).lower():
            raise


async def deliver_due(context: object) -> None:
    """Send every reminder that has fallen due. Run by the job queue, never on a turn."""
    application = getattr(context, "application", None)
    bot_data = application.bot_data if application else {}
    database = bot_data.get(DB_KEY)
    bot = getattr(context, "bot", None)
    if not isinstance(database, Database) or bot is None:
        return

    now = dt.datetime.now(tz=dt.UTC)
    async with database.session() as db:
        batch = await reminders.due(db, now, limit=DELIVERY_BATCH)
    for reminder in batch:
        await _deliver(bot, database, reminder, now)


async def _deliver(bot: object, database: Database, reminder: Reminder, now: dt.datetime) -> None:
    """Send one reminder, then delete it or move a series on, unless worth another pass.

    A series that cannot go on (a chat that is gone) is deleted like a one-off.
    One that was sent, or failed on the network for a day, moves to its next
    time strictly after now, so a bot that was down for a week sends one late
    reminder, not seven.
    """
    keep_series = True
    late = now - reminders.utc(reminder.due_at)
    reply_to = (
        ReplyParameters(message_id=reminder.telegram_message_id, allow_sending_without_reply=True)
        if reminder.telegram_message_id is not None
        else None
    )
    try:
        await bot.send_message(  # type: ignore[attr-defined]
            chat_id=reminder.chat_id,
            text=render_delivery(reminder, now),
            parse_mode=ParseMode.HTML,
            reply_parameters=reply_to,
            link_preview_options=NO_PREVIEW,
        )
    except BadRequest as exc:
        # First, because python-telegram-bot makes BadRequest a NetworkError. A
        # chat that no longer exists is not a blip, and retrying it every pass
        # for a day would only fill the log.
        keep_series = False
        log.warning(
            "reminder_dropped",
            reminder_id=reminder.id,
            chat_id=reminder.chat_id,
            reason="bad request",
            error=str(exc)[:200],
        )
    except (RetryAfter, NetworkError, ChatMigrated) as exc:
        # ChatMigrated: the group became a supergroup and the service message
        # saying so has not been handled yet (updates go one at a time). The
        # move carries this row to the new ID, so the next pass sends it
        # there; dropped as a TelegramError, a series would end for good.
        # A day on, the move never came (the update was refused, missed or
        # failed): the old ID is gone for good, so the series ends too, rather
        # than retrying a day at every one of its times.
        if late < GIVE_UP_AFTER:
            log.warning(
                "reminder_send_retrying",
                reminder_id=reminder.id,
                chat_id=reminder.chat_id,
                error=str(exc)[:200],
            )
            return
        log.warning(
            "reminder_dropped",
            reminder_id=reminder.id,
            chat_id=reminder.chat_id,
            reason="kept failing",
            error=str(exc)[:200],
        )
        keep_series = not isinstance(exc, ChatMigrated)
    except TelegramError as exc:
        # Forbidden and the like: the bot was removed, or blocked by the person.
        keep_series = False
        log.warning(
            "reminder_dropped",
            reminder_id=reminder.id,
            chat_id=reminder.chat_id,
            reason=type(exc).__name__,
            error=str(exc)[:200],
        )
    else:
        log.info(
            "reminder_sent",
            reminder_id=reminder.id,
            chat_id=reminder.chat_id,
            late_seconds=round(late.total_seconds()),
        )

    following = _following(reminder, now) if keep_series else None
    async with database.session() as db:
        if following is not None:
            await reminders.reschedule(db, reminder.id, following)
        else:
            await reminders.delete(db, reminder.id)
    if following is not None:
        log.info("reminder_rescheduled", reminder_id=reminder.id, chat_id=reminder.chat_id)


def _following(reminder: Reminder, now: dt.datetime) -> dt.datetime | None:
    """A series' next time after now, or None for a one-off or a series that cannot go on.

    next_time never raises, so a row with a zone that will not load or a
    repeat this code does not know ends its own series and nobody else's.
    """
    if reminder.repeat is None:
        return None
    anchor = reminders.utc(reminder.anchor_at or reminder.due_at)
    following = reading.next_time(anchor, reminder.repeat, reminder.timezone or "UTC", after=now)
    ends = None if reminder.ends_at is None else reminders.utc(reminder.ends_at)
    if following is not None and ends is not None and following > ends:
        # Its last time has been sent: finished, not broken.
        log.info("reminder_series_finished", reminder_id=reminder.id, chat_id=reminder.chat_id)
        return None
    if following is None:
        log.warning(
            "reminder_series_ended",
            reminder_id=reminder.id,
            chat_id=reminder.chat_id,
            repeat=reminder.repeat,
            zone=reminder.timezone,
        )
    return following


async def timezone_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show or set the zone /remind reads clock times in, in this chat.

    Open to anyone allowlisted, like /search: it changes how new requests are
    read and how times are shown, never when a stored reminder goes off, since
    every stored time is UTC and a series keeps the zone it was set in.
    """
    message = update.effective_message
    if message is None:
        return
    bot_data = context.application.bot_data
    database = cast(Database, bot_data[DB_KEY])
    argument = " ".join(context.args or []).strip()
    now = dt.datetime.now(tz=dt.UTC)

    if argument:
        chosen: str | None
        if argument.lower() in DEFAULT_WORDS:
            chosen = None
        else:
            chosen = resolve(argument)
            if chosen is None:
                await reply(message, TIMEZONE_UNKNOWN.format(name=escape(argument[:64])))
                return
        async with database.session() as db:
            await preferences.set_timezone(db, message.chat_id, chosen)
        zone = ZoneInfo(chosen or default_zone(bot_data))
        log.info(
            "reminder_zone_set", chat_id=message.chat_id, zone=zone.key, default=chosen is None
        )
        await reply(
            message,
            TIMEZONE_SET.format(zone=escape(zone.key), now=f"{now.astimezone(zone):%H:%M}"),
            parse_mode=ParseMode.HTML,
        )
        return

    async with database.session() as db:
        stored = await preferences.get_timezone(db, message.chat_id)
        zone = await chat_zone(db, bot_data, message.chat_id)
    note = "" if stored is not None else ", the default"
    await reply(
        message,
        TIMEZONE_SHOWN.format(
            zone=escape(zone.key), note=note, now=f"{now.astimezone(zone):%H:%M}"
        ),
        parse_mode=ParseMode.HTML,
    )
