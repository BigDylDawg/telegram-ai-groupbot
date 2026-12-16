"""/wrapped: the chat's last 90 days, in numbers and one paragraph (Phase 34).

PROJECT_PLAN.md 5.18. Counted in chat/wrapped.py from rows already kept, and
written up by one completion that sees those counts and the daily notes'
topics, never a message or a name. On the chime check's chain when one is
configured, else the configured primary alone, as the daily notes are: a recap
is nobody's urgent question, and the free chain's account-wide cap belongs to
replies. Recorded as usage of kind `wrapped`. Nothing enters `messages`, so
the next turn does not inherit a recap as conversation.

Past the budget, or when the write-up fails, the numbers still go out alone,
saying so: they are code's, not a model's, so nothing is invented. Once an
hour per chat, held in memory, since the numbers barely move in an hour and a
second ask would be billed for the same paragraph.
"""

from __future__ import annotations

import datetime as dt
import time
from typing import Any, cast

from sqlalchemy.exc import SQLAlchemyError
from telegram import Message, Update
from telegram.constants import ChatAction, ChatType
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import wrapped as recapping
from gptbot.core.formatting import (
    TELEGRAM_MAX_MESSAGE,
    escape,
    model_tag,
    split_for_render,
)
from gptbot.core.markdown import to_html
from gptbot.core.reply import reply, reply_html
from gptbot.core.typing_indicator import TypingIndicator
from gptbot.db import usage
from gptbot.db import wrapped as records
from gptbot.db.models import WRAPPED
from gptbot.db.session import Database
from gptbot.handlers import chat
from gptbot.handlers.chime import CHECK_CHAIN_KEY
from gptbot.handlers.commands import keep_days
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import Completion
from gptbot.llm.errors import LLMError
from gptbot.llm.search import textual_search
from gptbot.llm.spend import Wall
from gptbot.log import get_logger

log = get_logger(__name__)

# chat_id to when its last recap was asked for, by the monotonic clock.
RECENT_KEY = "wrapped_recent"
COOLDOWN_SECONDS = 3600

NOTHING = "There is nothing to look back on in this chat yet."
TOO_SOON = "There was a recap here less than an hour ago. Scroll up for it."
UNREADABLE = "I could not read this chat's records just now. Try again later."
PAST_BUDGET = "The monthly budget is spent, so this time it is the numbers alone."
NO_PROSE = "The write-up did not come through, so this time it is the numbers alone."


def _writer(bot_data: dict[str, Any]) -> ModelChain:
    """The chime check's chain when one is configured, else the configured primary alone."""
    own = bot_data.get(CHECK_CHAIN_KEY)
    if isinstance(own, ModelChain):
        return own
    chain = cast(ModelChain, bot_data[chat.CHAIN_KEY])
    return chain.restricted_to([chain.primary])


def _claim(bot_data: dict[str, Any], chat_id: int) -> bool:
    """True, noting the time, unless this chat had a recap within the cooldown."""
    recent = cast(dict[int, float], bot_data.setdefault(RECENT_KEY, {}))
    now = time.monotonic()
    last = recent.get(chat_id)
    if last is not None and now - last < COOLDOWN_SECONDS:
        return False
    recent[chat_id] = now
    return True


def render(
    card: recapping.Card, prose: str | None, model: str | None, note: str | None
) -> list[tuple[str, str]]:
    """The recap as (HTML, plain) messages: title, paragraph, numbers, model tag.

    One message when it fits, which it nearly always does. Otherwise the
    numbers go first and the paragraph after them, split like any reply.
    `note` replaces a paragraph that could not be had.
    """
    head_html, head_plain = card.head_html, card.head_plain
    if prose is None:
        if note:
            head_html += f"\n\n<i>{escape(note)}</i>"
            head_plain += f"\n\n{note}"
        return [(f"{head_html}\n\n{card.body_html}", f"{head_plain}\n\n{card.body_plain}")]
    tag = model_tag(model) if model else ""
    whole_html = f"{head_html}\n\n{to_html(prose)}\n\n{card.body_html}{to_html(tag)}"
    if len(whole_html) <= TELEGRAM_MAX_MESSAGE:
        return [(whole_html, f"{head_plain}\n\n{prose}\n\n{card.body_plain}{tag}")]
    first = (f"{head_html}\n\n{card.body_html}", f"{head_plain}\n\n{card.body_plain}")
    return [first, *((html, source) for source, html in split_for_render(prose + tag, to_html))]


async def wrapped(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/wrapped: post this chat's recap."""
    message = update.effective_message
    if message is None:
        return
    bot_data = context.application.bot_data
    if await chat.throttled(message, bot_data):
        return
    if not _claim(bot_data, message.chat_id):
        await reply(message, TOO_SOON)
        return
    database = cast(Database, bot_data[chat.DB_KEY])
    now = dt.datetime.now(tz=dt.UTC)
    # Never past what the history purge keeps, or `usage`, which is never
    # purged, would count months the messages beside it no longer cover.
    days = min(recapping.WINDOW_DAYS, keep_days(bot_data))
    try:
        async with database.session() as db:
            found = await records.read(
                db, message.chat_id, since=now - dt.timedelta(days=days), now=now
            )
            spent = await usage.month_to_date_cost(db)
    except SQLAlchemyError as exc:
        log.warning("wrapped_unreadable", chat_id=message.chat_id, error=str(exc)[:200])
        _release(bot_data, message.chat_id)
        await reply(message, UNREADABLE)
        return
    recap = recapping.tally(found, group=message.chat.type != ChatType.PRIVATE)
    if recap.empty:
        _release(bot_data, message.chat_id)
        await reply(message, NOTHING)
        return

    prose: str | None = None
    model: str | None = None
    note: str | None = None
    cut_short = False
    if Wall(spent=spent, limit=float(bot_data.get(chat.BUDGET_USD_KEY) or 0.0)).reached:
        log.info("wrapped_prose_skipped", chat_id=message.chat_id, reason="budget")
        note = PAST_BUDGET
    else:
        completion = await _write(message, bot_data, recap)
        if completion is not None:
            await _record(database, message.chat_id, completion)
            # A search written out as text has nothing to run it here: never shown.
            if completion.text.strip() and textual_search(completion.text) is None:
                prose, model = completion.text.strip(), completion.model
                # Stopped for length: what arrived is shown, marked, never as if whole.
                cut_short = completion.finish_reason == "length"
                if cut_short:
                    prose += recapping.CUT_SHORT
        else:
            # No paragraph came of it, so asking again is not paying for one twice.
            _release(bot_data, message.chat_id)
        if prose is None:
            note = NO_PROSE

    parts = render(recapping.card(recap), prose, model, note)
    sent = 0
    try:
        for html, plain in parts:
            await reply_html(message, html, plain)
            sent += 1
    except TelegramError as exc:
        log.warning("wrapped_send_failed", chat_id=message.chat_id, sent=sent, error=str(exc)[:200])
        if not sent:
            # Nothing reached the chat, so "scroll up for it" would send
            # someone looking for a recap that is not there.
            _release(bot_data, message.chat_id)
        return
    # Counts only: a recap's words are about the chat.
    log.info(
        "wrapped_posted",
        chat_id=message.chat_id,
        days=recap.days,
        months=len(recap.months),
        messages=recap.messages,
        notes=len(recap.notes),
        awards=len(recap.awards),
        prose=prose is not None,
        cut_short=cut_short,
        model=model,
    )


def _release(bot_data: dict[str, Any], chat_id: int) -> None:
    """Give back a cooldown claimed for a recap that was never posted."""
    cast(dict[int, float], bot_data.setdefault(RECENT_KEY, {})).pop(chat_id, None)


async def _write(
    message: Message, bot_data: dict[str, Any], recap: recapping.Recap
) -> Completion | None:
    """The paragraph's completion, or None when it failed (logged)."""
    request = recapping.request_for(recap)
    bot = message.get_bot()
    async with TypingIndicator(
        lambda: bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
    ) as typing:
        try:
            # Its own budget on either chain: the check chain's fits a few
            # tokens of JSON, the primary's a whole reply.
            writer = _writer(bot_data).with_max_tokens(recapping.MAX_TOKENS)
            completion = await writer.complete(request)
        except LLMError as exc:
            log.warning("wrapped_failed", chat_id=message.chat_id, error=str(exc)[:200])
            return None
        finally:
            await typing.stop()
    return completion


async def _record(database: Database, chat_id: int, completion: Completion) -> None:
    async with database.session() as db:
        await usage.record(
            db,
            chat_id=chat_id,
            model=completion.model or "unknown",
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cost=completion.cost,
            cached_tokens=completion.cached_tokens if completion.tokens else None,
            cache_write_tokens=completion.cache_write_tokens if completion.tokens else None,
            provider=completion.provider,
            streamed=False,
            kind=WRAPPED,
        )
