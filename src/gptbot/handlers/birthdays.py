"""/birthday, /birthdays, and the job that wishes someone happy birthday on the day (Phase 38).

PROJECT_PLAN.md 5.23. Thin like every handler: dates and wording are
chat/birthdays.py, rows db/birthdays.py.

The greeting is a post nobody asked for in the moment, the owner's choice on
2026-11-30: once a year per person, from GREET_HOUR on their day in the
chat's timezone, in groups on ALLOWED_CHAT_IDS only. Written by the chat's
model in the chat's voice, and a fixed line when there is no model to write
it (past the budget, every model failing, or an answer that is no greeting).
Nothing enters `messages`: it is not conversation.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, cast

from telegram import Message, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest, ChatMigrated, NetworkError, RetryAfter, TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import birthdays as dates
from gptbot.chat.defuse import defuse
from gptbot.chat.persona import system_prompt
from gptbot.core.identity import CHAT_OWNER_ROLES
from gptbot.core.markdown import to_html
from gptbot.core.reply import html_rejected, reply
from gptbot.db import birthdays as kept_rows
from gptbot.db import chatter, usage
from gptbot.db.models import BIRTHDAY, Birthday
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers.chat import ALLOWED_CHATS_KEY, BUDGET_USD_KEY, CHAIN_KEY, DB_KEY
from gptbot.handlers.chime import CHECK_CHAIN_KEY
from gptbot.handlers.commands import owner_or_role
from gptbot.handlers.reminders import chat_zone
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import Completion
from gptbot.llm.errors import LLMError
from gptbot.llm.search import textual_search
from gptbot.llm.spend import Wall
from gptbot.log import get_logger

log = get_logger(__name__)

GREET_INTERVAL_SECONDS = 600
# Greetings written but not yet delivered, by (birthday ID, year), so a send
# retried after a network failure does not pay for a second greeting.
WRITTEN_KEY = "birthday_greetings_written"


def _person(message: Message) -> tuple[Message | None, bool]:
    """The message whose sender is meant, and whether it is someone else's.

    A reply means the person replied to, unless it is the sender's own message
    or a forum topic's opening service message, which is no one's.
    """
    replied = message.reply_to_message
    if replied is None or replied.forum_topic_created is not None:
        return None, False
    user, sender = replied.from_user, message.from_user
    if user is not None and sender is not None and user.id == sender.id:
        return None, False
    return replied, True


async def birthday(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Set, show or remove a birthday: your own, or as an owner's reply, someone else's."""
    message = update.effective_message
    if message is None or message.from_user is None:
        return
    bot_data = context.application.bot_data
    if not chat_handler.allowlisted_group(message, bot_data):
        await reply(message, dates.GROUPS_ONLY)
        return
    argument = " ".join(context.args or []).strip()
    replied, for_someone = _person(message)
    # A member's reply is their own birthday: replying to whatever prompted
    # it is a habit, and only an owner may set someone else's.
    if for_someone and not await owner_or_role(update, context, CHAT_OWNER_ROLES):
        replied, for_someone = None, False
    target = replied.from_user if replied is not None else message.from_user
    if target is None or target.is_bot:
        await reply(message, dates.NOT_A_PERSON)
        return
    database = cast(Database, bot_data[DB_KEY])
    if for_someone:
        async with database.session() as db:
            if await chatter.opted_out(db, message.chat_id, target.id):
                log.info("birthday_refused", chat_id=message.chat_id, reason="opted out")
                await reply(message, dates.OPTED_OUT)
                return
    name = defuse(" ".join((target.first_name or "Someone").split()))[:128]

    if not argument:
        async with database.session() as db:
            kept = await kept_rows.get(db, message.chat_id, target.id)
        if kept is None:
            said = dates.NOT_SET if not for_someone else f"{name} has no birthday set here."
        elif for_someone:
            said = f"{name}'s birthday here is {dates.describe(kept.month, kept.day)}."
        else:
            said = dates.SHOWN.format(date=dates.describe(kept.month, kept.day))
        await reply(message, said)
        return

    if argument.lower() in dates.OFF_WORDS:
        async with database.session() as db:
            removed = await kept_rows.remove(db, message.chat_id, target.id)
        log.info("birthday_removed", chat_id=message.chat_id, own=not for_someone, found=removed)
        if not removed:
            said = dates.NOTHING_TO_REMOVE
        else:
            said = dates.REMOVED_THEIRS.format(name=name) if for_someone else dates.REMOVED_OWN
        await reply(message, said)
        return

    try:
        found = dates.parse_date(argument)
    except dates.AmbiguousDateError:
        await reply(message, dates.AMBIGUOUS.format(text=defuse(argument)[:20]))
        return
    if found is None:
        await reply(message, dates.UNREADABLE)
        return
    month, day = found
    async with database.session() as db:
        today = dt.datetime.now(tz=await chat_zone(db, bot_data, message.chat_id)).date()
        # Set on the day itself, it counts as greeted this year: otherwise
        # removing it and setting it again would have the bot post another
        # greeting, and paid for, as often as anyone liked.
        is_today = dates.falls_on(month, day, today)
        await kept_rows.set_birthday(
            db,
            chat_id=message.chat_id,
            user_id=target.id,
            name=name,
            month=month,
            day=day,
            set_by=message.from_user.id,
            greeted_year=today.year if is_today else None,
        )
    # Never the date or the name: who set whose is enough to follow it.
    log.info("birthday_set", chat_id=message.chat_id, own=not for_someone, today=is_today)
    described = dates.describe(month, day)
    if for_someone:
        said = dates.SET_THEIRS.format(name=name, date=described)
    else:
        said = dates.SET_OWN.format(date=described)
    await reply(message, said + (dates.FROM_NEXT_YEAR if is_today else ""))


async def birthdays(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Everyone's birthday here, soonest first."""
    message = update.effective_message
    if message is None:
        return
    bot_data = context.application.bot_data
    if not chat_handler.allowlisted_group(message, bot_data):
        await reply(message, dates.GROUPS_ONLY)
        return
    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        kept = await kept_rows.for_chat(db, message.chat_id)
        zone = await chat_zone(db, bot_data, message.chat_id)
    today = dt.datetime.now(tz=zone).date()
    await reply(message, dates.render_list(kept, today), parse_mode=ParseMode.HTML)


def _writer(bot_data: dict[str, Any]) -> ModelChain:
    """The chime check's chain when one is configured, else the configured primary alone."""
    own = bot_data.get(CHECK_CHAIN_KEY)
    if isinstance(own, ModelChain):
        return own
    chain = cast(ModelChain, bot_data[CHAIN_KEY])
    return chain.restricted_to([chain.primary])


def _now() -> dt.datetime:
    """The time, in one place so a test can set the clock."""
    return dt.datetime.now(tz=dt.UTC)


async def greet_due(context: object) -> None:
    """Wish everyone whose birthday it is, in each allowlisted group, once. Job only."""
    application = getattr(context, "application", None)
    bot_data = application.bot_data if application else {}
    database = bot_data.get(DB_KEY)
    bot = getattr(context, "bot", None)
    if not isinstance(database, Database) or bot is None:
        return
    allowed = bot_data.get(ALLOWED_CHATS_KEY)
    now = _now()
    async with database.session() as db:
        chat_ids = await kept_rows.chats(db)
    for chat_id in chat_ids:
        # Groups allowlisted as a whole only: a group dropped from the list
        # keeps its rows but hears nothing.
        if not isinstance(allowed, frozenset) or chat_id not in allowed:
            continue
        async with database.session() as db:
            zone = await chat_zone(db, bot_data, chat_id)
            kept = await kept_rows.for_chat(db, chat_id)
        local = now.astimezone(zone)
        if local.hour < dates.GREET_HOUR:
            continue
        for row in kept:
            if row.greeted_year == local.year:
                continue
            if dates.falls_on(row.month, row.day, local.date()):
                await _greet(bot, bot_data, database, row, local.year)


async def _write(
    bot_data: dict[str, Any], database: Database, row: Birthday
) -> tuple[str | None, str | None]:
    """The model's greeting as (HTML, markdown), or (None, None) for the fixed line."""
    async with database.session() as db:
        spent = await usage.month_to_date_cost(db)
        voice = await chat_handler.chat_voice(db, row.chat_id)
    if Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0)).reached:
        log.info("birthday_greeting_plain", chat_id=row.chat_id, reason="budget")
        return None, None
    request = [
        {"role": "system", "content": system_prompt(voice)},
        {"role": "user", "content": dates.greeting_request(row.name)},
    ]
    try:
        completion: Completion = (
            await _writer(bot_data).with_max_tokens(dates.MAX_TOKENS).complete(request)
        )
    except LLMError as exc:
        log.warning("birthday_greeting_failed", chat_id=row.chat_id, error=str(exc)[:200])
        return None, None
    async with database.session() as db:
        await usage.record(
            db,
            chat_id=row.chat_id,
            model=completion.model or "unknown",
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cost=completion.cost,
            cached_tokens=completion.cached_tokens if completion.tokens else None,
            cache_write_tokens=completion.cache_write_tokens if completion.tokens else None,
            provider=completion.provider,
            kind=BIRTHDAY,
            streamed=False,
        )
    text = completion.text.strip()
    reason = None
    if not text:
        reason = "empty"
    elif len(text) > dates.MAX_GREETING_CHARS:
        # A voice that runs long: a greeting is a line or two, not a speech.
        reason = "too long"
    elif textual_search(text) is not None:
        reason = "written call"
    elif completion.finish_reason == "length":
        reason = "cut short"
    if reason is not None:
        log.info("birthday_greeting_plain", chat_id=row.chat_id, reason=reason)
        return None, None
    return to_html(text), text


async def _greet(
    bot: Any, bot_data: dict[str, Any], database: Database, row: Birthday, year: int
) -> None:
    """Write (once) and send one greeting; mark the year greeted once sent or refused for good."""
    written = cast(dict[tuple[int, int], tuple[str, str]], bot_data.setdefault(WRITTEN_KEY, {}))
    key = (row.id, year)
    if key not in written:
        html, source = await _write(bot_data, database, row)
        if html is None or source is None:
            written[key] = (
                dates.plain_greeting(row.user_id, row.name),
                f"🎂 Happy birthday, {row.name}!",
            )
        else:
            written[key] = (
                dates.written_greeting(row.user_id, row.name, html),
                f"🎂 {row.name}\n{source}",
            )
    html, plain = written[key]
    done = True
    try:
        try:
            await bot.send_message(chat_id=row.chat_id, text=html, parse_mode=ParseMode.HTML)
        except BadRequest as exc:
            if not html_rejected(exc):
                raise
            log.warning("html_rejected", chat_id=row.chat_id, error=str(exc)[:200])
            await bot.send_message(chat_id=row.chat_id, text=plain)
    except BadRequest as exc:
        # Before NetworkError, which python-telegram-bot makes its parent.
        log.warning(
            "birthday_dropped", chat_id=row.chat_id, reason="bad request", error=str(exc)[:200]
        )
    except (RetryAfter, NetworkError, ChatMigrated) as exc:
        # The next pass tries again with the same words, the same day only.
        log.info("birthday_retrying", chat_id=row.chat_id, error=str(exc)[:200])
        done = False
    except TelegramError as exc:
        log.warning(
            "birthday_dropped", chat_id=row.chat_id, reason=type(exc).__name__, error=str(exc)[:200]
        )
    else:
        log.info(
            "birthday_greeted",
            chat_id=row.chat_id,
            written=html != dates.plain_greeting(row.user_id, row.name),
        )
    if done:
        written.pop(key, None)
        async with database.session() as db:
            await kept_rows.mark_greeted(db, row.id, year)
