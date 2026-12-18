"""/chime, and the job that decides after a lull whether to join in.

Thin like every handler: the check lives in chat/chime.py and the reply in
handlers/chat.py (chime_in), which runs the ordinary turn.

Polled, never a timer per chat, the reminder rule: a timer dies with the
process. The job wakes every 20 seconds, finds each chiming group's messages
since it last looked, and asks only when there have been enough of them and
the chat has since gone quiet. A conversation in full flow is never
interrupted, and a burst of forty messages costs one check rather than forty.

Since Phase 31, with CHIME_REACTIONS on, a check may react instead: one emoji
on the kept message, set here at once with no completion behind it and no
turn stored. Only on a check the gates already let run, and at most
`Limits.reaction_cap` a day, counted from the check rows that chose it.

Since Phase 53, with CHIME_FOLLOW_MINUTES set, a message said soon after one
of the bot's own is looked at sooner: one is enough, after a few quiet seconds
rather than a lull, with no cooldown, so a conversation it is already in can go
on without anyone tagging it. The check answers only what was said back to it.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, cast

from sqlalchemy.exc import SQLAlchemyError
from telegram import Bot, ReactionTypeEmoji, Update
from telegram.constants import ChatType, ParseMode
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import chatter as window
from gptbot.chat import chime
from gptbot.chat.persona import voice_id
from gptbot.core.identity import CHAT_OWNER_ROLES
from gptbot.core.reply import reply
from gptbot.db import chatter, history, preferences, usage
from gptbot.db.models import CHIME, CHIME_CHECK, CHIME_FOLLOW, CHIME_REACT, REPLY, Chatter
from gptbot.db.reminders import utc
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers.chat import (
    ADDRESSED_KEY,
    ALLOWED_CHATS_KEY,
    BUDGET_USD_KEY,
    CHAIN_KEY,
    CHATTER_PURGE_KEY,
    DB_KEY,
    allowlisted_group,
)
from gptbot.handlers.commands import owner_or_role
from gptbot.llm.chain import ModelChain
from gptbot.llm.errors import LLMError
from gptbot.llm.spend import Wall
from gptbot.log import get_logger

log = get_logger(__name__)

# Short for a follow-up's sake (Phase 53), 20 until then: a pass with nothing
# new is one small read.
CHECK_INTERVAL_SECONDS = 5
# How long a follow-up waits for the person to finish typing, and the longest
# it waits in a chat that does not pause.
FOLLOW_QUIET = dt.timedelta(seconds=8)
FOLLOW_MAX_WAIT = dt.timedelta(seconds=30)
# The bot answering someone means it is already in the conversation.
QUIET_AFTER_DIRECT = dt.timedelta(minutes=10)

LIMITS_KEY = "chime_limits"
STATE_KEY = "chime_state"
# The check's own chain when CHIME_CHECK_MODEL names a model (Phase 17), from
# ModelChain.checked_by. Absent, the check runs on the chain's primary alone.
CHECK_CHAIN_KEY = "chime_check_chain"

CHIMING_OFF = (
    "<b>Chiming in is off</b>\n\n"
    "I reply only when I am mentioned or replied to. The bot's owner or the group's "
    "owner can turn it on with /chime on, once /monitor is on."
)
ALREADY_ON = "Chiming in is already on here. /chime shows what that means."
TURNED_OFF = "Chiming in is off. I will reply only when I am mentioned or replied to."
USAGE = "Send /chime on or /chime off, or just /chime to see what it does."
DIRECT_CHAT = "Chiming in is for groups. In a direct chat every message is already for me."
NOT_ALLOWLISTED = "I can only chime in on a group that is allowlisted as a whole."
NOT_ALLOWED = "Only the bot's owner or the group's owner can turn chiming in on or off."
NEEDS_MONITOR = "Turn /monitor on first: I can only chime in on what I have kept."


def chiming_on(limits: Limits) -> str:
    """What turning it on means, with the limits actually in force."""
    minutes = int(limits.cooldown.total_seconds() // 60)
    reacting = (
        f"Sometimes just an emoji reaction instead, at most {limits.reaction_cap} a day.\n\n"
        if limits.reactions and limits.reaction_cap > 0
        else ""
    )
    within = int(limits.follow.total_seconds() // 60)
    following = (
        f"For {within} minutes after I say something, I also look at what is said next and "
        "answer if it is meant for me, so you need not tag me again. At most "
        f"{limits.follow_cap} times a day.\n\n"
        if within and limits.follow_cap > 0
        else ""
    )
    return (
        "<b>Chiming in is on</b>\n\n"
        "Now and then I read what was just said and may join in unasked, the way a "
        "friend in the chat would: an answer, an idea, a correction, or a joke that "
        "fits.\n\n"
        f"{reacting}"
        f"{following}"
        f"{'Otherwise at' if following else 'At'} most once every {minutes} minutes and "
        f"{limits.daily_cap} times a day, never on anyone opted out, and never while I am "
        "already talking to someone.\n\n"
        "/chime off  stop (the bot's owner or the group's owner)"
    )


@dataclass(frozen=True)
class Limits:
    """The .env knobs, CHIME_*: when a lull counts, and how often anything may happen."""

    min_messages: int
    quiet: dt.timedelta
    cooldown: dt.timedelta
    daily_cap: int
    daily_checks: int
    # CHIME_REACTIONS and CHIME_REACTION_DAILY_CAP (Phase 31): whether a check
    # may react with an emoji instead of speaking, and how often a day.
    reactions: bool = False
    reaction_cap: int = 0
    # CHIME_FOLLOW_MINUTES and CHIME_FOLLOW_DAILY_CAP (Phase 53): how long after
    # the bot speaks a message may be answered as said back to it, zero for
    # never, and how often a day.
    follow: dt.timedelta = dt.timedelta(0)
    follow_cap: int = 0


@dataclass
class ChimeState:
    """What the job remembers between passes. Safe to lose.

    `seen` is, per chat, when the newest message it has already considered
    was sent: a time, not a row id, because SQLite reuses row ids once the
    purge empties the table. Lost on a restart, when the first pass simply
    starts from whatever is kept. `speaking` holds chats with a reply in
    flight, so a slow one is never joined by a second. `followed` is `seen`
    for follow-ups, apart so that looking at one message early does not take
    it out of the count towards the next lull.
    """

    seen: dict[int, dt.datetime] = field(default_factory=dict)
    followed: dict[int, dt.datetime] = field(default_factory=dict)
    speaking: set[int] = field(default_factory=set)


async def check_chats(context: object) -> None:
    """The job: look at every chiming group, and check the ones that have gone quiet."""
    application = getattr(context, "application", None)
    bot = getattr(context, "bot", None)
    if application is None or bot is None:
        return
    bot_data: dict[str, Any] = application.bot_data
    database = bot_data.get(DB_KEY)
    limits = bot_data.get(LIMITS_KEY)
    state = bot_data.get(STATE_KEY)
    if (
        not isinstance(database, Database)
        or not isinstance(limits, Limits)
        or not isinstance(state, ChimeState)
        or not bot_data.get(CHATTER_PURGE_KEY)
    ):
        return
    try:
        async with database.session() as db:
            chats = await preferences.chiming_chats(db)
    except SQLAlchemyError as exc:
        log.warning("chime_job_failed", error=str(exc)[:200])
        return
    now = dt.datetime.now(tz=dt.UTC)
    for chat_id in chats:
        try:
            await _consider(application, bot, bot_data, database, limits, state, chat_id, now)
        except SQLAlchemyError as exc:
            # One chat's failure is no reason to skip the rest.
            log.warning("chime_job_failed", chat_id=chat_id, error=str(exc)[:200])


async def _consider(
    application: Any,
    bot: Bot,
    bot_data: dict[str, Any],
    database: Database,
    limits: Limits,
    state: ChimeState,
    chat_id: int,
    now: dt.datetime,
) -> None:
    allowed = bot_data.get(ALLOWED_CHATS_KEY)
    if not isinstance(allowed, frozenset) or chat_id not in allowed or chat_id in state.speaking:
        return
    async with database.session() as db:
        rows = await chatter.recent(db, chat_id, limit=window.KEEP_ROWS)
    if not rows:
        return
    seen = state.seen.get(chat_id)
    if seen is None:
        # First look since startup. Whatever is kept came before it, and the
        # lull it belonged to, if any, has passed.
        state.seen[chat_id] = utc(rows[-1].created_at)
        return
    new = [row for row in rows if utc(row.created_at) > seen]
    after = max(seen, state.followed.get(chat_id, seen))
    unread = [row for row in rows if utc(row.created_at) > after]
    said_back = await _said_back(bot_data, database, limits, chat_id, unread, now)
    if said_back:
        state.followed[chat_id] = utc(said_back[-1].created_at)
        reason = await _follow_skip_reason(bot_data, database, limits, chat_id, now)
        if reason is None:
            await _ask(
                application,
                bot,
                bot_data,
                database,
                limits,
                state,
                chat_id,
                rows,
                said_back,
                now,
                following=True,
            )
        else:
            log.info(
                "chime_skipped", chat_id=chat_id, reason=reason, new=len(said_back), following=True
            )
        return
    if len(new) < limits.min_messages or now - utc(new[-1].created_at) < limits.quiet:
        return

    # A lull. Whatever happens next, these messages have been considered.
    state.seen[chat_id] = utc(new[-1].created_at)
    reason = await _skip_reason(bot_data, database, limits, chat_id, now)
    if reason is not None:
        log.info("chime_skipped", chat_id=chat_id, reason=reason, new=len(new))
        return
    await _ask(application, bot, bot_data, database, limits, state, chat_id, rows, new, now)


async def _ask(
    application: Any,
    bot: Bot,
    bot_data: dict[str, Any],
    database: Database,
    limits: Limits,
    state: ChimeState,
    chat_id: int,
    rows: list[Chatter],
    new: list[Chatter],
    now: dt.datetime,
    *,
    following: bool = False,
) -> None:
    """Run the check on messages the gates let through, and do what it chose."""
    react = await _may_react(database, limits, chat_id, now)
    decision = await _check(
        bot, bot_data, database, chat_id, rows, new, react=react, following=following
    )
    if decision is None:
        return
    lull = utc(new[-1].created_at)
    if decision.action == "react":
        # A reaction yields like a chime: the gates ran before the check, and
        # someone may have addressed the bot while it was being asked, which
        # would have the bot answering them and reacting unasked at once. The
        # check's row is already written and stays counted, as a refused
        # reaction's does.
        if chat_handler._addressed_since(bot_data, chat_id, lull):
            log.info("chime_yielded", chat_id=chat_id, stage="react")
            return
        await _react(bot, chat_id, decision)
        return
    if not decision.speak:
        return
    target = next(row for row in new if row.telegram_message_id == decision.message)
    state.speaking.add(chat_id)
    application.create_task(
        _speak(bot, bot_data, state, target, lull, following=following), name=f"chime:{chat_id}"
    )


async def _last_spoke(database: Database, chat_id: int) -> dt.datetime | None:
    """When the bot last finished saying something here, from its usage rows."""
    async with database.session() as db:
        times = [
            await usage.last_at(db, chat_id=chat_id, kind=kind)
            for kind in (REPLY, CHIME, CHIME_FOLLOW)
        ]
    return max((at for at in times if at is not None), default=None)


async def _said_back(
    bot_data: dict[str, Any],
    database: Database,
    limits: Limits,
    chat_id: int,
    unread: list[Chatter],
    now: dt.datetime,
) -> list[Chatter]:
    """The messages that came soon enough after the bot's last to be about it, or none.

    None yet while someone is still typing, and none while the bot has been
    asked something since it spoke: that answer is on its way.
    """
    if not unread or limits.follow <= dt.timedelta(0) or limits.follow_cap <= 0:
        return []
    spoke = await _last_spoke(database, chat_id)
    if spoke is None:
        return []
    # Telegram dates a message to the second.
    start = spoke.replace(microsecond=0)
    found = [row for row in unread if start <= utc(row.created_at) <= start + limits.follow]
    if not found:
        return []
    paused = now - utc(unread[-1].created_at) >= FOLLOW_QUIET
    if not paused and now - utc(found[0].created_at) < FOLLOW_MAX_WAIT:
        return []
    addressed = bot_data.get(ADDRESSED_KEY)
    started = addressed.get(chat_id) if isinstance(addressed, dict) else None
    return [] if started is not None and started > spoke else found


async def _follow_skip_reason(
    bot_data: dict[str, Any], database: Database, limits: Limits, chat_id: int, now: dt.datetime
) -> str | None:
    """Why a follow-up is not checked, or None. No cooldown: it is the same conversation."""
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    async with database.session() as db:
        spent = await usage.month_to_date_cost(db)
        checks = await usage.count_since(db, chat_id=chat_id, kind=CHIME_CHECK, since=day)
        checks += await usage.count_since(db, chat_id=chat_id, kind=CHIME_REACT, since=day)
        follows = await usage.count_since(db, chat_id=chat_id, kind=CHIME_FOLLOW, since=day)
    if Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0)).reached:
        return "budget"
    if follows >= limits.follow_cap:
        return "daily cap"
    if checks >= limits.daily_checks:
        return "daily checks"
    return None


async def _skip_reason(
    bot_data: dict[str, Any], database: Database, limits: Limits, chat_id: int, now: dt.datetime
) -> str | None:
    """Why this lull is not checked at all, or None. Costs no completion.

    Counted from usage rows, so a deploy resets none of it.
    """
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    async with database.session() as db:
        spent = await usage.month_to_date_cost(db)
        # A check that reacted is still a check.
        checks = await usage.count_since(db, chat_id=chat_id, kind=CHIME_CHECK, since=day)
        checks += await usage.count_since(db, chat_id=chat_id, kind=CHIME_REACT, since=day)
        chimes = await usage.count_since(db, chat_id=chat_id, kind=CHIME, since=day)
        last_chime = await usage.last_at(db, chat_id=chat_id, kind=CHIME)
        last_reply = await usage.last_at(db, chat_id=chat_id, kind=REPLY)
        last_follow = await usage.last_at(db, chat_id=chat_id, kind=CHIME_FOLLOW)
    addressed = bot_data.get(ADDRESSED_KEY)
    started = addressed.get(chat_id) if isinstance(addressed, dict) else None
    direct = max((t for t in (last_reply, last_follow, started) if t is not None), default=None)

    # Past the budget nothing runs, not even a free model: the free tier's
    # daily cap is account-wide, and replies somebody asked for need it.
    if Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0)).reached:
        return "budget"
    if direct is not None and now - direct < QUIET_AFTER_DIRECT:
        return "answered someone recently"
    if last_chime is not None and now - last_chime < limits.cooldown:
        return "cooldown"
    if chimes >= limits.daily_cap:
        return "daily cap"
    if checks >= limits.daily_checks:
        return "daily checks"
    return None


async def _may_react(database: Database, limits: Limits, chat_id: int, now: dt.datetime) -> bool:
    """Whether this check may offer a reaction: switched on, and some left today.

    Past the cap the check gets the prompt it had before reactions, so it
    chooses between speaking and staying quiet as it always did.
    """
    if not limits.reactions or limits.reaction_cap <= 0:
        return False
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    async with database.session() as db:
        reacted = await usage.count_since(db, chat_id=chat_id, kind=CHIME_REACT, since=day)
    return reacted < limits.reaction_cap


async def _check(
    bot: Bot,
    bot_data: dict[str, Any],
    database: Database,
    chat_id: int,
    rows: list[Chatter],
    new: list[Chatter],
    *,
    react: bool = False,
    following: bool = False,
) -> chime.Decision | None:
    """Ask whether to join in. What the check chose, or None when it failed.

    The check's own chain when one is configured; otherwise the configured
    primary alone, as before Phase 17: the free chain's cap is account-wide,
    and a check is the lowest priority traffic the bot sends. `react` offers
    reacting as a third answer (Phase 31).
    """
    chain = cast(ModelChain, bot_data[CHAIN_KEY])
    own = bot_data.get(CHECK_CHAIN_KEY)
    checker = own if isinstance(own, ModelChain) else chain.restricted_to([chain.primary])
    # Read only once a lull is being checked, never on every pass: the bot's
    # own last few exchanges, so the check sees what it already said and
    # answered, and the chat's voice, read the way a turn reads it.
    async with database.session() as db:
        exchanges = await history.recent(db, chat_id, limit=chime.HISTORY_ROWS)
        voice = await chat_handler.chat_voice(db, chat_id)
    check = chime.check_messages(
        rows,
        new={row.id for row in new},
        history=exchanges,
        preamble=chime.preamble(name=bot.first_name, username=bot.username, voice=voice),
        prompt=chime.prompt_for(checker.primary, reactions=react),
        following=following,
        voice=voice_id(voice),
    )
    try:
        completion = await checker.complete(
            check.payload, output_schema=chime.schema_for(checker.primary, reactions=react)
        )
    except LLMError as exc:
        log.warning("chime_check_failed", chat_id=chat_id, error=str(exc)[:200])
        return None
    decision = chime.interpret(completion.text, check.answerable, reactions=react)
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
            kind=CHIME_REACT if decision.action == "react" else CHIME_CHECK,
        )
    log.info(
        "chime_checked",
        chat_id=chat_id,
        action=decision.action,
        speak=decision.speak,
        reason=decision.reason,
        # Whether reacting was offered: on, and some left today.
        reactions=react,
        following=following,
        new=len(new),
        # Lines of the bot's own conversation the check saw beside the kept ones.
        history_lines=check.history_lines,
        served_by=completion.model,
        prompt_tokens=completion.prompt_tokens,
        # "Low" effort leaks here though it measures zero on ordinary replies:
        # 40 to 340 on this decision, median 69, measured 2026-09-24.
        reasoning_tokens=completion.reasoning_tokens,
        cost_usd=completion.cost,
    )
    return decision


async def _react(bot: Bot, chat_id: int, decision: chime.Decision) -> None:
    """Set the check's reaction on the kept message. Never raises, never says anything.

    One call, no completion and nothing stored. Any refusal is logged and
    dropped: a group can limit which reactions it allows, the message may be
    gone, and nobody is waiting on it either way. The check's row already
    counts it, so a refused reaction still uses one of the day's.
    """
    if decision.message is None or decision.emoji is None:
        return
    try:
        await bot.set_message_reaction(
            chat_id=chat_id,
            message_id=decision.message,
            reaction=[ReactionTypeEmoji(emoji=decision.emoji)],
        )
    except TelegramError as exc:
        log.warning(
            "chime_react_failed",
            chat_id=chat_id,
            message_id=decision.message,
            emoji=decision.emoji,
            error_type=type(exc).__name__,
            error=str(exc)[:200],
        )
        return
    log.info("chime_reacted", chat_id=chat_id, message_id=decision.message, emoji=decision.emoji)


async def _speak(
    bot: Bot,
    bot_data: dict[str, Any],
    state: ChimeState,
    row: Chatter,
    lull: dt.datetime,
    *,
    following: bool = False,
) -> None:
    try:
        await chat_handler.chime_in(bot, bot_data, row, yield_after=lull, following=following)
    finally:
        state.speaking.discard(row.chat_id)


async def chime_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show whether this group has chiming in on, or switch it: /chime on, /chime off.

    The same rules as /monitor, which it needs: anyone may ask, only the bot's
    owner or the group's owner may switch, and only in a group allowlisted as
    a whole.
    """
    message = update.effective_message
    if message is None:
        return
    if message.chat.type == ChatType.PRIVATE:
        await reply(message, DIRECT_CHAT)
        return

    bot_data = context.application.bot_data
    database = cast(Database, bot_data[DB_KEY])
    limits = cast(Limits, bot_data[LIMITS_KEY])
    argument = " ".join(context.args or []).strip().lower()
    if not argument:
        async with database.session() as db:
            on = await preferences.chiming(db, message.chat_id)
        await reply(message, chiming_on(limits) if on else CHIMING_OFF, parse_mode=ParseMode.HTML)
        return
    if argument not in ("on", "off"):
        await reply(message, USAGE)
        return
    if not allowlisted_group(message, bot_data):
        log.info("chime_refused", chat_id=message.chat_id, reason="chat not allowlisted")
        await reply(message, NOT_ALLOWLISTED)
        return
    if not await owner_or_role(update, context, CHAT_OWNER_ROLES):
        log.info("chime_refused", chat_id=message.chat_id, reason="not an owner")
        await reply(message, NOT_ALLOWED)
        return

    enabled = argument == "on"
    async with database.session() as db:
        if enabled and not await preferences.watching(db, message.chat_id):
            refused = True
        else:
            refused = False
            was_on = await preferences.chiming(db, message.chat_id)
            await preferences.set_chime(db, message.chat_id, enabled)
    if refused:
        log.info("chime_refused", chat_id=message.chat_id, reason="not monitoring")
        await reply(message, NEEDS_MONITOR)
        return
    log.info("chime_set", chat_id=message.chat_id, enabled=enabled)
    if not enabled:
        await reply(message, TURNED_OFF)
    elif was_on:
        await reply(message, ALREADY_ON)
    else:
        await reply(message, chiming_on(limits), parse_mode=ParseMode.HTML)
