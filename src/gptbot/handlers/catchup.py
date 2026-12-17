"""/catchup: what someone missed in a monitored group, answered in the group.

Phase 32, PROJECT_PLAN.md 5.18. Thin like every handler: the window, the
request and the sentences live in chat/catchup.py.

One completion, on the chime check's chain when one is configured and the
configured primary alone otherwise, as daily notes are: the free chain's
daily cap is account-wide and belongs to replies. Recorded as usage of kind
`catchup`, which the budget counts and /stats does not show as a reply, and
skipped past the budget. Nothing enters `messages` and `chatter` is only
read: a catch-up is not conversation.

A cooldown per person, in memory: `usage` has held no user ID since 0015, so
it cannot count one person's asks, and a lost cooldown on a restart costs at
most one more summary.
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable
from typing import Any, cast

from sqlalchemy import select
from telegram import Update
from telegram.constants import ChatAction, ChatType
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import catchup as catching
from gptbot.chat import chatter as window
from gptbot.core.formatting import model_tag, split_for_render
from gptbot.core.identity import brief
from gptbot.core.markdown import to_html
from gptbot.core.reply import NO_PREVIEW, reply, reply_html
from gptbot.core.typing_indicator import TypingIndicator
from gptbot.db import chatter, history, preferences, usage
from gptbot.db.models import CATCHUP, ChatOptOut
from gptbot.db.session import Database
from gptbot.handlers import chat
from gptbot.handlers.chime import CHECK_CHAIN_KEY
from gptbot.handlers.reminders import chat_zone
from gptbot.llm.chain import ModelChain
from gptbot.llm.errors import LLMError
from gptbot.llm.search import textual_search
from gptbot.llm.spend import Wall
from gptbot.log import get_logger

log = get_logger(__name__)

COOLDOWN_KEY = "catchup_cooldown"
# Per person per chat. Long enough that it is not a way to poll the chat,
# short enough that someone who stepped away twice in an evening can ask again.
COOLDOWN = dt.timedelta(minutes=10)

USAGE = (
    "Send /catchup for what was said here since you last spoke, or name a span, "
    "like /catchup 6h or /catchup 90m."
)
DIRECT_CHAT = "Catching up is for groups. In a direct chat there is nothing you missed."
NOT_MONITORED = (
    "I only keep a group's messages when /monitor is on, so there is nothing here to "
    "catch you up on."
)
NO_PERSON = (
    "Catching up starts from where you last spoke, so it needs to know who is asking: "
    "it cannot answer an anonymous admin or a channel."
)
COOLING = "You caught up here a moment ago. Ask again in {wait}."
PAST_BUDGET = "The monthly budget is spent, so catching up is off until it resets."
FAILED = "I could not write that catch-up just now. Try again in a minute."
# The answer was paid for, so the cooldown stands, and the sentence must not
# invite an ask it would refuse.
UNUSABLE = "I could not write that catch-up. Ask again in {wait}."

# Patched by tests.
_clock: Callable[[], float] = time.monotonic


def _summariser(bot_data: dict[str, Any]) -> ModelChain:
    """The chime check's chain when one is configured, else the configured primary alone."""
    own = bot_data.get(CHECK_CHAIN_KEY)
    if isinstance(own, ModelChain):
        return own
    chain = cast(ModelChain, bot_data[chat.CHAIN_KEY])
    return chain.restricted_to([chain.primary])


def _cooldowns(bot_data: dict[str, Any]) -> dict[tuple[int, int], float]:
    store = cast(dict[tuple[int, int], float], bot_data.setdefault(COOLDOWN_KEY, {}))
    now = _clock()
    for key in [key for key, until in store.items() if until <= now]:
        del store[key]
    return store


def _wait(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    return f"{minutes} minute{'s' if minutes != 1 else ''}"


async def catchup(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/catchup [span]: a summary of the kept messages this person missed."""
    message = update.effective_message
    if message is None:
        return
    if message.chat.type == ChatType.PRIVATE:
        log.info("catchup_refused", chat_id=message.chat_id, reason="direct chat")
        await reply(message, DIRECT_CHAT)
        return
    if message.from_user is None or message.from_user.is_bot:
        # An anonymous admin or a linked channel arrives as Telegram's stand-in
        # account, marked a bot: nobody whose last word could be found, and one
        # cooldown every anonymous admin would share.
        log.info("catchup_refused", chat_id=message.chat_id, reason="no person")
        await reply(message, NO_PERSON)
        return
    bot_data = context.application.bot_data
    database = cast(Database, bot_data[chat.DB_KEY])
    if not bot_data.get(chat.CHATTER_PURGE_KEY) or not chat.allowlisted_group(message, bot_data):
        log.info("catchup_refused", chat_id=message.chat_id, reason="not monitored")
        await reply(message, NOT_MONITORED)
        return
    try:
        span = catching.parse_span(" ".join(context.args or []))
    except ValueError:
        # Never echoed: it is a member's text.
        log.info("catchup_refused", chat_id=message.chat_id, reason="bad span")
        await reply(message, USAGE)
        return
    async with database.session() as db:
        watched = await preferences.watching(db, message.chat_id)
    if not watched:
        log.info("catchup_refused", chat_id=message.chat_id, reason="not monitored")
        await reply(message, NOT_MONITORED)
        return

    asker = message.from_user
    key = (message.chat_id, asker.id)
    cooling = _cooldowns(bot_data).get(key)
    if cooling is not None:
        log.info("catchup_refused", chat_id=message.chat_id, reason="cooldown")
        await reply(message, COOLING.format(wait=_wait(cooling - _clock())))
        return
    addressed = bot_data.get(chat.ADDRESSED_KEY)
    if isinstance(addressed, dict):
        # The bot is about to post here, so a chime in flight yields to it,
        # and none follows for a while, as after any answer.
        addressed[message.chat_id] = message.date
    if await chat.throttled(message, bot_data):
        return

    now = message.date.astimezone(dt.UTC)
    async with database.session() as db:
        spent = await usage.month_to_date_cost(db)
        rows = await chatter.recent(db, message.chat_id, limit=window.KEEP_ROWS)
        left_out = set(
            (
                await db.execute(
                    select(ChatOptOut.user_id).where(ChatOptOut.chat_id == message.chat_id)
                )
            ).scalars()
        )
        spoke = (
            None
            if span is not None
            else await history.last_from(
                db,
                message.chat_id,
                asker.id,
                since=now - window.KEEP_FOR,
                until=now - catching.SKIP_OWN,
            )
        )
        zone = await chat_zone(db, bot_data, message.chat_id)
    if Wall(spent=spent, limit=float(bot_data.get(chat.BUDGET_USD_KEY) or 0.0)).reached:
        log.info("catchup_refused", chat_id=message.chat_id, reason="budget")
        await reply(message, PAST_BUDGET)
        return

    chosen = catching.choose(
        rows, asker=asker.id, now=now, span=span, spoke_to_bot=spoke, left_out=left_out
    )
    if not chosen.from_others:
        log.info("catchup_empty", chat_id=message.chat_id, short=chosen.short)
        await reply(message, catching.nothing_since(chosen, now=now))
        return
    request = catching.request_for(
        chosen, asker=asker.id, asker_speaker=brief(asker), zone=zone, now=now
    )

    cooldowns = _cooldowns(bot_data)
    cooldowns[key] = _clock() + COOLDOWN.total_seconds()
    summariser = _summariser(bot_data).with_max_tokens(catching.MAX_TOKENS)
    bot = message.get_bot()
    error = ""
    async with TypingIndicator(
        lambda: bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
    ) as typing:
        try:
            completion = await summariser.complete(request.messages)
        except LLMError as exc:
            completion = None
            error = str(exc)[:200]
        except Exception:
            # Nothing was delivered: never a ten-minute lockout for a failure
            # the asker did not cause. The error handler says it failed.
            cooldowns.pop(key, None)
            raise
        await typing.stop()
    if completion is None:
        # Nothing was delivered or billed, so the asker may try again at once.
        cooldowns.pop(key, None)
        log.warning("catchup_failed", chat_id=message.chat_id, error=error)
        await reply(message, FAILED)
        return

    # Billed whether or not it can be shown, so counted either way, and the
    # cooldown stands: asking again would pay for the same answer again.
    async with database.session() as db:
        await usage.record(
            db,
            chat_id=message.chat_id,
            model=completion.model or summariser.primary,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cost=completion.cost,
            cached_tokens=completion.cached_tokens if completion.tokens else None,
            cache_write_tokens=completion.cache_write_tokens if completion.tokens else None,
            provider=completion.provider,
            streamed=False,
            kind=CATCHUP,
        )
    if not completion.text.strip() or textual_search(completion.text) is not None:
        # No tools are offered, so a search written as text has nothing to
        # run it: said, never shown raw.
        log.warning(
            "catchup_failed",
            chat_id=message.chat_id,
            error="no usable text",
            finish_reason=completion.finish_reason,
        )
        await reply(message, UNUSABLE.format(wait=_wait(COOLDOWN.total_seconds())))
        return
    # Stopped for length: what arrived is shown, marked, never as if whole.
    cut_short = completion.finish_reason == "length"
    shown = (
        catching.opening(chosen, request, now=now)
        + "\n\n"
        + completion.text.strip()
        + (catching.CUT_SHORT if cut_short else "")
        + model_tag(completion.model or summariser.primary)
    )
    try:
        for source_part, rendered_part in split_for_render(shown, to_html):
            await reply_html(message, rendered_part, source_part, link_preview_options=NO_PREVIEW)
    except TelegramError as exc:
        log.warning("catchup_send_failed", chat_id=message.chat_id, error=str(exc)[:200])
        return
    # Counts only: never who asked or what was said.
    log.info(
        "catchup_answered",
        chat_id=message.chat_id,
        model=completion.model,
        provider=completion.provider,
        since_spoke=chosen.since_spoke,
        short=chosen.short,
        messages=len(chosen.rows),
        lines_read=request.lines,
        finish_reason=completion.finish_reason,
        cut_short=cut_short,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        reasoning_tokens=completion.reasoning_tokens,
        cost_usd=completion.cost,
    )
