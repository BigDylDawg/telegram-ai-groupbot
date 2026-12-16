"""The owner's weekly usage summary, and /report for one on demand (Phase 35).

PROJECT_PLAN.md 5.20. Polled hourly, like the credit heads-up, never a timer:
a timer dies with the process, and the `weekly_summaries` row is what keeps a
deploy from sending a week twice. What it says is decided in chat/weekly.py
from counts in db/weekly.py; no model is called, so it costs nothing.

A summary is not a reply. Nothing is written to `messages`.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, cast

from sqlalchemy.exc import SQLAlchemyError
from telegram import Update
from telegram.constants import ChatType
from telegram.error import BadRequest, Forbidden, TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import weekly
from gptbot.core.reply import reply
from gptbot.db import usage
from gptbot.db import weekly as records
from gptbot.db.session import Database
from gptbot.handlers.chat import (
    ALLOWED_CHATS_KEY,
    BUDGET_USD_KEY,
    CLAUDE_KEY,
    CLIENT_KEY,
    CREDIT_RESET_DAY_KEY,
    CREDIT_USD_KEY,
    DB_KEY,
    OWNER_KEY,
)
from gptbot.handlers.commands import is_bot_owner
from gptbot.handlers.reminders import default_zone
from gptbot.llm.claude import ClaudeClient
from gptbot.llm.client import Balance, OpenRouterClient
from gptbot.llm.errors import LLMError
from gptbot.llm.spend import credit_cycle_start, next_credit_refresh
from gptbot.log import get_logger

log = get_logger(__name__)

INTERVAL_SECONDS = 3600

NOT_OWNER = "Only the bot's owner can ask for the usage report."
DIRECT_ONLY = "Ask for the report in a direct chat with me: it covers every chat."
UNREADABLE = "I could not read the records just now. Try again later."


def _now() -> dt.datetime:
    return dt.datetime.now(tz=dt.UTC)


async def summary(bot_data: dict[str, Any], now: dt.datetime) -> tuple[str, records.Figures]:
    """The last 7 days to `now`, as sent, and the figures it was built from.

    The money is read with the functions /stats and the credit heads-up use,
    never recomputed. The OpenRouter balance is read live and goes only into
    this summary, which only the owner receives, never /stats: a failed read
    is a line saying so, never a failed summary. Raises SQLAlchemyError when
    the database cannot be read.
    """
    balance, balance_failed = await _balance(bot_data)
    database = cast(Database, bot_data[DB_KEY])
    since = now - weekly.WINDOW
    reset_day = int(bot_data.get(CREDIT_RESET_DAY_KEY) or 1)
    claude_on = isinstance(bot_data.get(CLAUDE_KEY), ClaudeClient)
    async with database.session() as db:
        figures = await records.read(db, since=since, now=now)
        spend = weekly.Spend(
            cash_week=await usage.cash_spent_since(db, since),
            claude_week=await usage.credit_spent_since(db, since),
            cash_month=await usage.month_to_date_cost(db, now),
            budget_usd=float(bot_data.get(BUDGET_USD_KEY) or 0.0),
            claude_on=claude_on,
            credit_cycle=await usage.credit_spent_since(db, credit_cycle_start(reset_day, now)),
            credit_usd=float(bot_data.get(CREDIT_USD_KEY) or 0.0),
            credit_renews=next_credit_refresh(reset_day, now),
            balance=balance,
            balance_failed=balance_failed,
        )
    text = weekly.render(
        figures,
        spend,
        since=since,
        now=now,
        zone=default_zone(bot_data),
        groups=frozenset(bot_data.get(ALLOWED_CHATS_KEY, frozenset())),
    )
    return text, figures


async def _balance(bot_data: dict[str, Any]) -> tuple[Balance | None, bool]:
    """The OpenRouter balance and whether reading it failed. Never raises."""
    client = bot_data.get(CLIENT_KEY)
    if not isinstance(client, OpenRouterClient):
        return None, False
    try:
        return await client.balance(), False
    except LLMError as exc:
        log.warning("openrouter_balance_unreadable", error=str(exc)[:200])
        return None, True


async def send_weekly_summary(context: object) -> None:
    """The job: this week's summary to the owner, once, from Monday 09:00 local.

    Never raises. A database or network failure is logged and left for the
    next pass; a chat Telegram refuses is recorded as told.
    """
    application = getattr(context, "application", None)
    bot_data: dict[str, Any] = application.bot_data if application else {}
    database = bot_data.get(DB_KEY)
    owner = bot_data.get(OWNER_KEY)
    bot = getattr(context, "bot", None)
    if not isinstance(database, Database) or not isinstance(owner, int) or bot is None:
        return

    now = _now()
    zone = default_zone(bot_data)
    this_week = weekly.week_of(now, zone)
    try:
        async with database.session() as db:
            already = await records.sent(db, this_week)
        week = weekly.due(now, zone, {this_week} if already else set())
        if week is None:
            return
        text, figures = await summary(bot_data, now)
    except SQLAlchemyError as exc:
        log.warning("weekly_summary_unreadable", error=str(exc)[:200])
        return

    try:
        # No parse mode: plain text cannot be refused as bad HTML.
        await bot.send_message(chat_id=owner, text=text)
    except (BadRequest, Forbidden) as exc:
        # BadRequest first, because python-telegram-bot makes it a
        # NetworkError. Forbidden is an owner who never started the bot, which
        # cannot write first: recorded as told, so it is not tried every hour.
        log.warning("weekly_summary_dropped", week=str(week), error=str(exc)[:200])
    except TelegramError as exc:
        # RetryAfter, a network fault, ChatMigrated, anything else Telegram
        # raises: left unrecorded, so the next pass tries again.
        log.warning(
            "weekly_summary_retrying",
            week=str(week),
            reason=type(exc).__name__,
            error=str(exc)[:200],
        )
        return
    else:
        _log_sent("weekly_summary_sent", figures, week=str(week))
    try:
        async with database.session() as db:
            await records.record(db, week, now)
    except SQLAlchemyError as exc:
        # Sent but not recorded: the next pass sends it again, which is
        # better than raising out of the job.
        log.warning("weekly_summary_unrecorded", week=str(week), error=str(exc)[:200])


async def report(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/report: the same summary for the last 7 days, for the owner, in a direct chat.

    Records no week, so it never stands in for Monday's.
    """
    message = update.effective_message
    if message is None:
        return
    if not is_bot_owner(update, context):
        log.info("report_refused", chat_id=message.chat_id, reason="not owner")
        await reply(message, NOT_OWNER)
        return
    if message.chat.type != ChatType.PRIVATE:
        log.info("report_refused", chat_id=message.chat_id, reason="not a direct chat")
        await reply(message, DIRECT_ONLY)
        return
    try:
        text, figures = await summary(context.application.bot_data, _now())
    except SQLAlchemyError as exc:
        log.warning("report_unreadable", error=str(exc)[:200])
        await reply(message, UNREADABLE)
        return
    await reply(message, text)
    _log_sent("report_sent", figures)


def _log_sent(event: str, figures: records.Figures, **extra: str) -> None:
    """Counts only: never a model's answer, a name or a member's ID."""
    log.info(
        event,
        replies=figures.kinds.get("reply", 0),
        rows=figures.rows,
        estimated=figures.estimated,
        chats=len(set(figures.replies_by_chat) | set(figures.seen_by_chat)),
        **extra,
    )
