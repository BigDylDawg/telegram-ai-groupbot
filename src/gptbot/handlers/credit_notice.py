"""The job that tells each group about the Claude credit (Phase 19).

Polled, like reminders and chime checks, never a timer: a timer dies with the
process, and the rows in credit_notices are what survive a deploy. What a chat
is due is decided in chat/credit_notice.py; this gathers the state and sends.

A notice is not a reply. Nothing is written to `messages`, and the chime gates
never see it.
"""

from __future__ import annotations

import datetime as dt

from telegram.error import BadRequest, ChatMigrated, Forbidden, NetworkError, RetryAfter

from gptbot.chat import credit_notice
from gptbot.db import credit_notices, usage
from gptbot.db.models import NoticeKind
from gptbot.db.reminders import utc
from gptbot.db.session import Database
from gptbot.handlers.chat import (
    ALLOWED_CHATS_KEY,
    CHAIN_KEY,
    CREDIT_RESET_DAY_KEY,
    CREDIT_USD_KEY,
    DB_KEY,
)
from gptbot.llm.chain import ModelChain
from gptbot.llm.providers import is_claude
from gptbot.llm.spend import credit_cycle_start, next_credit_refresh
from gptbot.log import get_logger

log = get_logger(__name__)

CHECK_INTERVAL_SECONDS = 120


async def post_credit_notices(context: object) -> None:
    """Send each allowlisted group the notice it is due, if any. Run by the job queue."""
    application = getattr(context, "application", None)
    bot_data = application.bot_data if application else {}
    database = bot_data.get(DB_KEY)
    chain = bot_data.get(CHAIN_KEY)
    bot = getattr(context, "bot", None)
    if not isinstance(database, Database) or not isinstance(chain, ModelChain) or bot is None:
        return
    if not any(is_claude(entry) for entry in chain.chain):
        return
    # Groups only, checked against ALLOWED_CHAT_IDS, as anything done to a
    # whole group is: a direct chat never asked for this.
    groups = sorted(chat for chat in bot_data.get(ALLOWED_CHATS_KEY, frozenset()) if chat < 0)
    if not groups:
        return

    now = dt.datetime.now(tz=dt.UTC)
    reset_day = int(bot_data.get(CREDIT_RESET_DAY_KEY) or 1)
    cycle_start = credit_cycle_start(reset_day, now)
    async with database.session() as db:
        state = credit_notice.State(
            cycle_start=cycle_start,
            credit_usd=float(bot_data.get(CREDIT_USD_KEY) or 0.0),
            spent=await usage.credit_spent_since(db, cycle_start),
            wall_stands=chain.credit.stands(now),
            wall_until=chain.credit.until,
            last_claude=_utc_or_none(await usage.last_claude_use(db)),
            backup=chain.has_backup,
        )
        already = {
            chat: [
                credit_notice.Sent(
                    kind=row.kind, cycle_start=utc(row.cycle_start), sent_at=utc(row.sent_at)
                )
                for row in await credit_notices.sent(db, chat)
            ]
            for chat in groups
        }

    renews = next_credit_refresh(reset_day, now)
    for chat_id in groups:
        kind = credit_notice.due(already[chat_id], state)
        if kind is not None:
            words = credit_notice.text(kind, renews, backup=state.backup)
            await _send(bot, database, chat_id, kind, words, state, now)


async def _send(
    bot: object,
    database: Database,
    chat_id: int,
    kind: NoticeKind,
    text: str,
    state: credit_notice.State,
    now: dt.datetime,
) -> None:
    """Send one notice and record it, unless the failure is worth another pass."""
    try:
        # No parse mode: plain text cannot be refused as bad HTML.
        await bot.send_message(chat_id=chat_id, text=text)  # type: ignore[attr-defined]
    except (BadRequest, Forbidden) as exc:
        # BadRequest first, because python-telegram-bot makes it a
        # NetworkError. A chat that is gone, or that removed the bot, is
        # recorded as told, so it is not tried again every pass.
        log.warning("credit_notice_dropped", chat_id=chat_id, kind=kind, error=str(exc)[:200])
    except (RetryAfter, NetworkError, ChatMigrated) as exc:
        # ChatMigrated: a group mid-upgrade, its migration update not yet
        # handled. Uncaught it ended the pass for every group after this one.
        log.warning("credit_notice_retrying", chat_id=chat_id, kind=kind, error=str(exc)[:200])
        return
    else:
        log.info("credit_notice_sent", chat_id=chat_id, kind=kind, spent=round(state.spent, 2))
    async with database.session() as db:
        await credit_notices.record(
            db, chat_id=chat_id, kind=kind, cycle_start=state.cycle_start, sent_at=now
        )


def _utc_or_none(value: dt.datetime | None) -> dt.datetime | None:
    return utc(value) if value is not None else None
