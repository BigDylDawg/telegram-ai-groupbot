"""/rsvp, its buttons, and the job that closes one at its deadline (Phase 37).

PROJECT_PLAN.md 5.22. Thin like every handler: the request and the message
are chat/rsvp.py, the rows db/rsvps.py. The only model call is reading a
deadline, the way /remind reads a time; the buttons, the tally and the close
ask no model, so they work with every model down.

At its deadline an RSVP's buttons grey out and the bot posts the final count
once, as a reply to it: the owner's choice on 2026-11-30, a post the
creator asked for by setting the deadline. With no deadline it stays open
until the hourly purge deletes it.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, cast

from telegram import Message, ReplyParameters, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, ChatMigrated, NetworkError, RetryAfter, TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import reminders as reading
from gptbot.chat import rsvp as asking
from gptbot.chat.defuse import defuse
from gptbot.core.reply import reply
from gptbot.core.typing_indicator import TypingIndicator
from gptbot.db import rsvps, usage
from gptbot.db.models import RSVP, Rsvp
from gptbot.db.reminders import utc as _utc
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers.chat import BUDGET_USD_KEY, CATALOGUE_KEY, CHAIN_KEY, DB_KEY
from gptbot.handlers.reminders import chat_zone
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.chain import ModelChain
from gptbot.llm.errors import LLMError
from gptbot.llm.spend import Wall, free_entries
from gptbot.log import get_logger

log = get_logger(__name__)

CLOSE_INTERVAL_SECONDS = 60
CLOSE_BATCH = 20
# A count that kept failing on the network for this long is given up on, as a
# reminder is: the chat is most likely gone.
GIVE_UP_AFTER = dt.timedelta(days=1)


async def _read_deadline(
    message: Message, bot_data: dict[str, Any], deadline: str
) -> tuple[dt.datetime | None, str | None]:
    """The deadline in UTC, or why not. Only the deadline goes to the model, never the title.

    The same chain, budget wall and usage row as /remind: the shared chain,
    which offers no function; past the budget only free models; the reading
    recorded as spend whether or not it was understood.
    """
    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        spent = await usage.month_to_date_cost(db)
        zone = await chat_zone(db, bot_data, message.chat_id)
    chain = cast(ModelChain, bot_data[CHAIN_KEY])
    wall = Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0))
    if wall.reached:
        free, _ = await free_entries(chain.chain, cast(Catalogue, bot_data[CATALOGUE_KEY]))
        if not free:
            log.info("rsvp_refused", chat_id=message.chat_id, reason="budget")
            return None, asking.OVER_BUDGET
        chain = chain.restricted_to(free)

    now = dt.datetime.now(tz=dt.UTC).replace(microsecond=0)
    try:
        parsed, completion = await reading.parse(
            chain, deadline, now, zone, fallback=asking.DEADLINE_FALLBACK
        )
    except LLMError as exc:
        log.warning("rsvp_deadline_failed", chat_id=message.chat_id, error=str(exc)[:200])
        return None, asking.READ_FAILED
    async with database.session() as db:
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
            kind=RSVP,
            streamed=False,
        )
    refused = asking.deadline_refusal(parsed)
    if refused is not None:
        # The kind, never the sentence or the words asked.
        log.info("rsvp_refused", chat_id=message.chat_id, reason="deadline")
        return None, refused
    return parsed.due, None


async def rsvp(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Post a question with In, Maybe and Out buttons, in an allowlisted group."""
    message = update.effective_message
    if message is None:
        return
    bot_data = context.application.bot_data
    request = asking.parse_request(" ".join(context.args or []))
    refused = asking.refusal(request)
    if refused is not None:
        await reply(message, refused)
        return
    if not chat_handler.allowlisted_group(message, bot_data):
        log.info("rsvp_refused", chat_id=message.chat_id, reason="not a group")
        await reply(message, asking.GROUPS_ONLY)
        return

    deadline: dt.datetime | None = None
    if request.deadline is not None:
        # Reading the deadline is a completion, so it counts against the limit.
        if await chat_handler.throttled(message, bot_data):
            return
        bot = context.bot
        async with TypingIndicator(
            lambda: bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
        ):
            deadline, refused = await _read_deadline(message, bot_data, request.deadline)
        if refused is not None:
            await reply(message, refused)
            return

    database = cast(Database, bot_data[DB_KEY])
    user = message.from_user
    async with database.session() as db:
        record = await rsvps.add(
            db,
            chat_id=message.chat_id,
            title=request.title,
            created_by=user.id if user is not None else None,
            deadline_at=deadline,
        )
        rsvp_id = record.id
        zone = await chat_zone(db, bot_data, message.chat_id)
    text = asking.render(request.title, [], deadline=deadline, zone=zone)
    try:
        sent = await reply(
            message, text, parse_mode=ParseMode.HTML, reply_markup=asking.keyboard(rsvp_id)
        )
    except TelegramError:
        # Never kept without its message: nobody could answer it.
        async with database.session() as db:
            await rsvps.delete(db, rsvp_id)
        raise
    async with database.session() as db:
        await rsvps.set_message(db, rsvp_id, sent.message_id)
    log.info(
        "rsvp_created",
        chat_id=message.chat_id,
        rsvp_id=rsvp_id,
        deadline=deadline is not None,
        title_chars=len(request.title),
    )


async def on_rsvp_tap(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """An In, Maybe or Out tap: record it, redraw the message. Never raises on a refusal.

    Closed is judged by the deadline at the moment of the tap, never only by
    the close job's mark, so nothing lands between the deadline and its pass.
    """
    query = update.callback_query
    chat = update.effective_chat
    user = update.effective_user
    if query is None or query.data is None or chat is None:
        return
    tap = asking.parse_tap(query.data)
    if tap is None or user is None:
        log.info("rsvp_tap_rejected", chat_id=chat.id)
        await query.answer()
        return
    rsvp_id, choice = tap
    bot_data = context.application.bot_data
    database = cast(Database, bot_data[DB_KEY])
    now = dt.datetime.now(tz=dt.UTC)
    async with database.session() as db:
        record = await rsvps.get(db, rsvp_id)
        if record is None or record.chat_id != chat.id:
            await query.answer(asking.GONE, show_alert=True)
            return
        if _is_closed(record, now):
            await query.answer(asking.CLOSED, show_alert=True)
            return
        name = defuse(" ".join((user.first_name or "Someone").split()))[:128]
        stands = await rsvps.answer(db, record, user_id=user.id, name=name, choice=choice)
        await db.flush()
        answers = await rsvps.answers(db, rsvp_id)
        zone = await chat_zone(db, bot_data, chat.id)
        title, deadline = record.title, record.deadline_at
    # Which choice, never who: the message itself shows the names.
    log.info("rsvp_answered", chat_id=chat.id, rsvp_id=rsvp_id, choice=stands or "none")
    await query.answer(asking.LABELS[stands] if stands is not None else asking.TAKEN_BACK)
    text = asking.render(title, answers, deadline=_utc(deadline) if deadline else None, zone=zone)
    try:
        await query.edit_message_text(
            text, parse_mode=ParseMode.HTML, reply_markup=asking.keyboard(rsvp_id)
        )
    except RetryAfter:
        # Many taps at once. The answer is kept and the next tap redraws it;
        # sleeping here would hold up every other update behind this one.
        log.info("rsvp_redraw_skipped", chat_id=chat.id, rsvp_id=rsvp_id)
    except BadRequest as exc:
        if "not modified" not in str(exc).lower():
            log.warning("rsvp_redraw_failed", chat_id=chat.id, error=str(exc)[:200])


def _is_closed(record: Rsvp, now: dt.datetime) -> bool:
    if record.closed_at is not None:
        return True
    return record.deadline_at is not None and _utc(record.deadline_at) <= now


async def close_due(context: object) -> None:
    """Close every RSVP past its deadline: buttons greyed, final count posted once. Job only."""
    application = getattr(context, "application", None)
    bot_data = application.bot_data if application else {}
    database = bot_data.get(DB_KEY)
    bot = getattr(context, "bot", None)
    if not isinstance(database, Database) or bot is None:
        return
    now = dt.datetime.now(tz=dt.UTC)
    async with database.session() as db:
        batch = await rsvps.due_to_close(db, now, limit=CLOSE_BATCH)
    for record in batch:
        await _close(bot, bot_data, database, record, now)


async def _close(
    bot: Any, bot_data: dict[str, Any], database: Database, record: Rsvp, now: dt.datetime
) -> None:
    """Grey the buttons and post the count. Marked closed once posted, or refused for good."""
    async with database.session() as db:
        answers = await rsvps.answers(db, record.id)
        zone = await chat_zone(db, bot_data, record.chat_id)
    message_id = record.telegram_message_id
    if message_id is not None:
        try:
            await bot.edit_message_text(
                asking.render(record.title, answers, deadline=None, zone=zone, closed=True),
                chat_id=record.chat_id,
                message_id=message_id,
                parse_mode=ParseMode.HTML,
                # Greyed out with the final counts, rather than taken off
                # (Phase 40c): the closed message still shows what was asked.
                reply_markup=asking.closed_keyboard(answers),
            )
        except TelegramError as exc:
            # Best effort: a tap after the deadline is refused anyway, and the
            # count below is what matters.
            if "not modified" not in str(exc).lower():
                log.info("rsvp_close_edit_failed", rsvp_id=record.id, error=str(exc)[:200])

    late = now - _utc(record.deadline_at) if record.deadline_at else dt.timedelta()
    reply_to = (
        ReplyParameters(message_id=message_id, allow_sending_without_reply=True)
        if message_id is not None
        else None
    )
    done = True
    try:
        await bot.send_message(
            chat_id=record.chat_id,
            text=asking.final_count(record.title, answers),
            parse_mode=ParseMode.HTML,
            reply_parameters=reply_to,
        )
    except BadRequest as exc:
        # Before NetworkError, which python-telegram-bot makes its parent.
        log.warning(
            "rsvp_count_dropped", rsvp_id=record.id, reason="bad request", error=str(exc)[:200]
        )
    except (RetryAfter, NetworkError, ChatMigrated) as exc:
        # Slow mode, the network, or a group mid-upgrade: the next pass tries
        # again, until a day has gone by.
        if late < GIVE_UP_AFTER:
            log.info("rsvp_count_retrying", rsvp_id=record.id, error=str(exc)[:200])
            done = False
        else:
            log.warning("rsvp_count_dropped", rsvp_id=record.id, reason="kept failing")
    except TelegramError as exc:
        log.warning(
            "rsvp_count_dropped", rsvp_id=record.id, reason=type(exc).__name__, error=str(exc)[:200]
        )
    else:
        coming = sum(1 for answer in answers if answer.choice == "in")
        log.info(
            "rsvp_closed",
            chat_id=record.chat_id,
            rsvp_id=record.id,
            answers=len(answers),
            coming=coming,
        )
    if done:
        async with database.session() as db:
            await rsvps.mark_closed(db, record.id, now)
