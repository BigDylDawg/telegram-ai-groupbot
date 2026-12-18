"""Application construction and handler registration."""

from __future__ import annotations

import datetime as dt
from typing import Any, cast

from sqlalchemy.exc import SQLAlchemyError
from telegram import (
    BotCommand,
    BotCommandScope,
    BotCommandScopeAllChatAdministrators,
    BotCommandScopeChat,
    BotCommandScopeDefault,
    Update,
)
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    TypeHandler,
    filters,
)

from gptbot.auth import require_allowlist
from gptbot.chat import chime as chime_prompt
from gptbot.chat import rsvp as rsvp_prompt
from gptbot.config import Settings
from gptbot.core.identity import RoleCache
from gptbot.core.ratelimit import RateLimiter
from gptbot.core.traffic import CLOSE_MARGIN, TrafficCounter
from gptbot.db import preferences, traffic
from gptbot.db.failed_spend import FailedSpend
from gptbot.db.migrate import upgrade_to_head
from gptbot.db.session import Database
from gptbot.handlers import (
    announce,
    archive,
    birthdays,
    cache_warm,
    catchup,
    chat,
    chime,
    commands,
    compare,
    credit_notice,
    drawing,
    effort,
    errors,
    games,
    memories,
    monitor,
    notes,
    personas,
    quotes,
    reminders,
    rsvp,
    supergroup,
    weekly,
    wrapped,
)
from gptbot.health import HealthServer, HealthState
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import ClaudeClient
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.errors import CatalogueUnavailable, LLMError
from gptbot.llm.flex import FlexRoutes, read_routes
from gptbot.llm.image import ImageGeneration
from gptbot.llm.lookback import Reader
from gptbot.llm.pricewatch import watch as watch_prices
from gptbot.llm.pricewatch import watched
from gptbot.llm.search import WebSearch
from gptbot.log import get_logger

log = get_logger(__name__)

COMMANDS = [
    BotCommand("start", "What this bot does"),
    BotCommand("help", "What this bot does"),
    BotCommand("reset", "Forget this chat's conversation history"),
    BotCommand("model", "Show the model chain, or pin which model leads"),
    BotCommand("effort", "How hard Claude thinks before it answers here"),
    BotCommand("modellist", "Browse the most capable models, or pin any by ID"),
    BotCommand("compare", "Ask this chat's model and one more the same question"),
    BotCommand("poll", "Post a poll, like: Where tonight? | pizza | tacos"),
    BotCommand("roll", "Roll a die, or let it pick: pizza | tacos | curry"),
    BotCommand("rsvp", "Ask who's coming: Dinner Friday 7pm | Thursday 6pm"),
    BotCommand("birthday", "Set your birthday here, like: 14 March"),
    BotCommand("birthdays", "Everyone's birthday here, soonest first"),
    BotCommand("search", "Turn web search on or off for this chat"),
    BotCommand("persona", "Change how the bot talks in this chat"),
    BotCommand("retry", "Redo the last reply, on a different model"),
    BotCommand("remind", "Set a reminder, like: tomorrow at 5pm call mum"),
    BotCommand("reminders", "List and cancel reminders in this chat"),
    BotCommand("timezone", "Show or set the timezone reminders here use"),
    BotCommand("remember", "Keep a fact for this chat, like: I'm vegetarian"),
    BotCommand("memory", "See and delete the facts the bot keeps in this chat"),
    BotCommand("quote", "Reply to save a line, or post one from the quote book"),
    BotCommand("forgetme", "Delete your facts, quotes, birthday and kept messages here"),
    BotCommand("monitor", "Keep this group's recent messages as context, or see if it does"),
    BotCommand("chime", "Let the bot join in unasked now and then, or see if it does"),
    BotCommand("catchup", "What was said in a monitored group since you last spoke, or: 6h"),
    BotCommand("stats", "Show usage for this chat"),
    BotCommand("wrapped", "A look back at this chat's last few months"),
    BotCommand("changelog", "What changed in the bot lately"),
]
# Shown only where they can be used (Phase 41): opting someone out is the
# group's owner's or the bot's owner's, so group admins see it rather than
# every member, and the owner's two commands appear in the owner's own direct
# chat alone. /help lists every command in these menus, the owner's two only
# for the owner in a direct chat (`commands.OWNER_ONLY_HELP`).
ADMIN_COMMANDS = [
    BotCommand("optout", "Owners: reply to someone to stop keeping their messages"),
    BotCommand("optin", "Owners: reply to someone to keep their messages again"),
]
OWNER_COMMANDS = [
    BotCommand("report", "The last 7 days across every chat"),
    BotCommand("announce", "Post the newest changelog release to the groups"),
]


def menus(owner_id: int | None) -> list[tuple[list[BotCommand], BotCommandScope]]:
    """Each command menu and where it shows, most general first.

    Telegram shows a chat the narrowest scope that has commands: the owner's
    direct chat its own list, a group admin the administrators' list, and
    everyone else the default.
    """
    scoped: list[tuple[list[BotCommand], BotCommandScope]] = [
        (COMMANDS, BotCommandScopeDefault()),
        (COMMANDS + ADMIN_COMMANDS, BotCommandScopeAllChatAdministrators()),
    ]
    if owner_id is not None:
        scoped.append((COMMANDS + OWNER_COMMANDS, BotCommandScopeChat(chat_id=owner_id)))
    return scoped


async def set_menus(application: Application) -> None:  # type: ignore[type-arg]
    """Set every menu. A refused one is logged, never a failed startup."""
    owner = application.bot_data.get(chat.OWNER_KEY)
    for commands_shown, scope in menus(owner if isinstance(owner, int) else None):
        try:
            await application.bot.set_my_commands(commands_shown, scope=scope)
        except TelegramError as exc:
            log.warning("command_menu_failed", scope=scope.type, error=str(exc)[:200])


DB_URL_KEY = "database_url"
FAILED_SPEND_KEY = "failed_spend"
HEALTH_KEY = "health_server"
HEALTH_STATE_KEY = "health_state"

# Buckets for users who have stopped talking are pruned on this cadence. A full
# bucket carries no information, so dropping it loses nothing.
PRUNE_INTERVAL_SECONDS = 900
PRUNE_IDLE_SECONDS = 3600.0


async def _prune_buckets(context: object) -> None:
    """Drop rate limit buckets for users who have gone quiet."""
    application = getattr(context, "application", None)
    bot_data = application.bot_data if application else {}
    limiter = bot_data.get(chat.LIMITER_KEY)
    if isinstance(limiter, RateLimiter):
        dropped = limiter.prune(older_than=PRUNE_IDLE_SECONDS)
        if dropped:
            log.info("rate_limit_buckets_pruned", dropped=dropped, remaining=limiter.tracked_users)

    roles = bot_data.get(chat.ROLES_KEY)
    if isinstance(roles, RoleCache):
        dropped = roles.prune()
        if dropped:
            log.info("role_cache_pruned", dropped=dropped, remaining=roles.tracked)


# How often the set of models that can call tools is re-read. Search is offered
# only to those. A listing is free and the set barely moves, so hourly is
# plenty, and it never runs on a turn: a reply must not wait on a catalogue read.
TOOL_MODELS_REFRESH_SECONDS = 3600


async def _refresh_flex_routes(context: object) -> None:
    """Re-read which models the bot can reach have a same-quality flex tier.

    The configured chain and every pinned model, one free endpoint listing
    each. A model whose read fails keeps what was known about it. A new pin
    is read when it lands (flex.read_soon); this keeps every pin current.
    """
    application = getattr(context, "application", None)
    bot_data = application.bot_data if application else {}
    catalogue = bot_data.get(chat.CATALOGUE_KEY)
    flex = bot_data.get(chat.FLEX_KEY)
    chain = bot_data.get(chat.CHAIN_KEY)
    database = bot_data.get(chat.DB_KEY)
    if not isinstance(catalogue, Catalogue) or not isinstance(flex, FlexRoutes):
        return
    models = set(chain.chain) if isinstance(chain, ModelChain) else set()
    if isinstance(database, Database):
        try:
            async with database.session() as db:
                models |= await preferences.pinned_models(db)
        except SQLAlchemyError as exc:
            log.warning("flex_pins_unreadable", error=str(exc)[:200])
    read, failed = await read_routes(catalogue, flex, models)
    log.info(
        "flex_routes_read",
        read=read,
        failed=failed,
        # Model IDs and endpoint tags: configuration, never anything a person said.
        flex={model: list(order) for model, order in flex.known().items()},
    )


async def _refresh_tool_models(context: object) -> None:
    """Re-read which models can call tools. A failure keeps the last answer."""
    application = getattr(context, "application", None)
    bot_data = application.bot_data if application else {}
    catalogue = bot_data.get(chat.CATALOGUE_KEY)
    if not isinstance(catalogue, Catalogue):
        return
    try:
        await catalogue.refresh_tool_models()
    except CatalogueUnavailable as exc:
        # Reported, never fatal. An empty set only means nothing searches, and
        # every chat keeps working; `kept` is what applies until the next try.
        log.warning(
            "tool_models_unavailable",
            error=str(exc)[:200],
            kept=len(catalogue.tool_models()),
        )
        return
    await _watch_prices(bot_data, catalogue)


async def _refresh_claude_models(context: object) -> None:
    """Re-read which Claude models the key can call. A failure keeps the last answer."""
    application = getattr(context, "application", None)
    claude = application.bot_data.get(chat.CLAUDE_KEY) if application else None
    if not isinstance(claude, ClaudeClient):
        return
    try:
        await claude.refresh_models()
    except LLMError as exc:
        # Until a read lands /model offers the configured entries alone, and a
        # chat already pinned to another Claude model keeps its pin.
        log.warning("claude_models_unavailable", error=str(exc)[:200], read=claude.models_read)
        return
    log.info(
        "claude_models_read",
        offered=[model.entry for model in claude.offered()],
        # Listed but never offered: without a price it would count as $0.
        unpriced=claude.unpriced(),
    )


async def _watch_prices(bot_data: dict[str, Any], catalogue: Catalogue) -> None:
    """Compare the listing just read with the last one (llm/pricewatch.py). Never raises.

    Only after a read that landed: a failed one says nothing about any model.
    """
    database, chain = bot_data.get(chat.DB_KEY), bot_data.get(chat.CHAIN_KEY)
    if not isinstance(database, Database) or not isinstance(chain, ModelChain):
        return
    try:
        async with database.session() as db:
            pins = await preferences.pinned_models(db)
    except SQLAlchemyError as exc:
        log.warning("price_watch_failed", error=str(exc)[:200])
        return
    await watch_prices(
        database,
        catalogue.listing(),
        watched(chain.chain, pins),
        dt.datetime.now(tz=dt.UTC),
    )


# Counted group traffic reaches the database this often, so a crash loses at
# most this much and /stats is at most this far behind.
TRAFFIC_FLUSH_SECONDS = 60


async def _write_traffic(bot_data: dict[str, Any], *, margin: dt.timedelta) -> None:
    """Close quiet runs, then write everything counted since the last flush.

    Counts that fail to write go back into the counter for the next flush, so a
    locked database costs a minute of delay rather than the counts.
    """
    counter = bot_data.get(chat.TRAFFIC_KEY)
    database = bot_data.get(chat.DB_KEY)
    if not isinstance(counter, TrafficCounter) or not isinstance(database, Database):
        return
    counter.close_quiet(dt.datetime.now(tz=dt.UTC), margin=margin)
    drained = counter.drain()
    if not drained:
        return
    try:
        async with database.session() as db:
            for (chat_id, day), counts in drained.items():
                await traffic.add(
                    db,
                    chat_id=chat_id,
                    day=day,
                    messages=counts.messages,
                    characters=counts.characters,
                    lulls=counts.lulls,
                )
    except SQLAlchemyError as exc:
        counter.restore(drained)
        log.warning("traffic_flush_failed", error=str(exc)[:200], kept=len(drained))
        return
    log.debug(
        "traffic_flushed",
        rows=len(drained),
        messages=sum(counts.messages for counts in drained.values()),
        lulls=sum(counts.lulls for counts in drained.values()),
    )


async def _flush_traffic(context: object) -> None:
    """The job: write counted group traffic, leaving a margin for queued messages."""
    application = getattr(context, "application", None)
    await _write_traffic(application.bot_data if application else {}, margin=CLOSE_MARGIN)


async def _record_update(update: object, context: object) -> None:
    """Note that Telegram is still talking to us, for the health endpoint."""
    del update
    application = getattr(context, "application", None)
    state = application.bot_data.get(HEALTH_STATE_KEY) if application else None
    if isinstance(state, HealthState):
        state.record_update()


async def _on_startup(application: Application) -> None:  # type: ignore[type-arg]
    """Populate the command menu and ready the database, once, at startup."""
    await _prepare_database(application)
    # Before the first update: a group that became a supergroup is allowed
    # under its new ID while ALLOWED_CHAT_IDS still names the old one (5.19).
    await supergroup.follow_recorded(application.bot_data)

    health = application.bot_data.get(HEALTH_KEY)
    if isinstance(health, HealthServer):
        await health.start()
    await set_menus(application)
    me = await application.bot.get_me()
    log.info("bot_ready", username=me.username, bot_id=me.id)


async def _prepare_database(application: Application) -> None:  # type: ignore[type-arg]
    """Bring the schema to head before the first message arrives.

    Migrations rather than create_all: create_all would build the schema
    without stamping alembic_version, and the next real migration would then
    fail trying to create a table that already exists.
    """
    url = application.bot_data.get(DB_URL_KEY)
    if isinstance(url, str):
        await upgrade_to_head(url)


async def _close_resources(application: Application) -> None:  # type: ignore[type-arg]
    """Release the health server, the HTTP pool, and the database engine."""
    health = application.bot_data.get(HEALTH_KEY)
    if isinstance(health, HealthServer):
        await health.stop()
    # While Claude, to delete their files, and the database are still open.
    await drawing.stop(application.bot_data)

    client = application.bot_data.get(chat.CLIENT_KEY)
    if isinstance(client, OpenRouterClient):
        await client.aclose()
        log.info("llm_client_closed")
    claude = application.bot_data.get(chat.CLAUDE_KEY)
    if isinstance(claude, ClaudeClient):
        await claude.aclose()
        log.info("claude_client_closed")

    # Before the database closes. Nothing more can arrive, so no margin: a run
    # already quiet long enough is a lull now or never.
    await _write_traffic(application.bot_data, margin=dt.timedelta(0))

    failed_spend = application.bot_data.get(FAILED_SPEND_KEY)
    if isinstance(failed_spend, FailedSpend):
        await failed_spend.drain()

    database = application.bot_data.get(chat.DB_KEY)
    if isinstance(database, Database):
        await database.aclose()


def build(settings: Settings) -> Application:  # type: ignore[type-arg]
    """Wire the bot. Every handler is wrapped in the allowlist, without exception."""
    if not settings.has_allowlist:
        log.warning(
            "empty_allowlist",
            detail=(
                "ALLOWED_USER_IDS and ALLOWED_CHAT_IDS are both empty, so every "
                "update will be refused. Set at least one to use the bot."
            ),
        )

    guard = require_allowlist(settings)

    application = (
        ApplicationBuilder()
        .token(settings.telegram_bot_token.get_secret_value())
        # python-telegram-bot defaults to 5s read/write/connect and a 1s
        # pool timeout. Long polling, the paced stream edits and getChatMember
        # all share one pool, so waiting more than a second for a free
        # connection is ordinary here, and it surfaced as telegram TimedOut
        # killing a turn whose answer was already generated.
        .read_timeout(20.0)
        .write_timeout(20.0)
        .connect_timeout(10.0)
        .pool_timeout(10.0)
        .post_init(_on_startup)
        .post_shutdown(_close_resources)
        .build()
    )

    # One client, and so one connection pool, for the life of the process.
    # A client per request would pay a TLS handshake on every message.
    client = OpenRouterClient(
        settings.openrouter_api_key.get_secret_value(),
        timeout=settings.llm_timeout_seconds,
    )
    application.bot_data[chat.CLIENT_KEY] = client
    # Only when something is configured to call it (Phase 17). Settings have
    # already refused to start with a Claude entry and no key.
    claude: ClaudeClient | None = None
    if settings.uses_claude and settings.anthropic_api_key is not None:
        claude = ClaudeClient(
            settings.anthropic_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
            web_fetch=settings.llm_web_fetch,
            code_execution=settings.llm_code_execution,
            cache_ttl=settings.llm_claude_cache_ttl,
            search_location=settings.search_location,
            blocked_domains=settings.llm_web_search_blocked_domains,
            warm_pings=settings.llm_claude_cache_warm_pings,
        )
        application.bot_data[chat.CLAUDE_KEY] = claude
    application.bot_data[chat.CREDIT_USD_KEY] = settings.llm_claude_monthly_credit_usd
    application.bot_data[chat.CREDIT_RESET_DAY_KEY] = settings.llm_claude_credit_reset_day
    application.bot_data[chat.DB_KEY] = Database(settings.database_url)
    application.bot_data[DB_URL_KEY] = settings.database_url
    application.bot_data[chat.BUDGET_KEY] = settings.llm_history_token_budget
    application.bot_data[chat.STREAM_KEY] = settings.stream_replies
    application.bot_data[chat.FOLD_KEY] = settings.reply_fold
    application.bot_data[chat.RICH_KEY] = settings.rich_math
    application.bot_data[chat.RICH_REPLIES_KEY] = settings.rich_replies
    application.bot_data[chat.PROGRESS_KEY] = settings.progress_lines
    application.bot_data[chat.THINK_HARD_KEY] = settings.llm_think_hard_effort
    application.bot_data[chat.MARKS_KEY] = settings.mark_photos
    application.bot_data[chat.BESIDE_KEY] = settings.sources_beside
    application.bot_data[chat.VISION_KEY] = settings.vision_chain
    application.bot_data[chat.BUDGET_USD_KEY] = settings.llm_monthly_budget_usd
    application.bot_data[chat.OWNER_KEY] = settings.owner_user_id
    application.bot_data[commands.HISTORY_KEEP_KEY] = dt.timedelta(days=settings.history_keep_days)
    application.bot_data[chat.RECALL_KEY] = settings.history_recall_tokens
    application.bot_data[chat.CHIME_HISTORY_KEY] = settings.chime_history_tokens
    application.bot_data[notes.NOTES_MIN_KEY] = settings.history_notes_min_messages
    application.bot_data[commands.NOTES_ON_KEY] = settings.history_daily_notes
    application.bot_data[reminders.ZONE_KEY] = settings.reminder_timezone
    # Shares nothing with the completions client on purpose: a catalogue read
    # is not a generation, and a listing waiting behind a stalled completion
    # for a connection would make the menu hostage to the chain.
    application.bot_data[chat.CATALOGUE_KEY] = Catalogue(
        settings.openrouter_api_key.get_secret_value(),
        max_input_price=settings.llm_max_input_price,
        max_output_price=settings.llm_max_output_price,
    )
    application.bot_data[chat.LIMITER_KEY] = RateLimiter(
        capacity=settings.rate_limit_burst, per_minute=settings.rate_limit_per_minute
    )
    application.bot_data[chat.ROLES_KEY] = RoleCache()
    application.bot_data[chat.TRAFFIC_KEY] = TrafficCounter()
    application.bot_data[chat.ALLOWED_CHATS_KEY] = frozenset(settings.allowed_chat_ids)
    application.bot_data[archive.ARCHIVE_CHATS_KEY] = frozenset(settings.archive_chat_ids)
    # The guard reads this object's allowlist, which a supergroup move widens.
    application.bot_data[supergroup.SETTINGS_KEY] = settings
    application.bot_data[chat.ADDRESSED_KEY] = {}
    application.bot_data[chime.LIMITS_KEY] = chime.Limits(
        min_messages=settings.chime_min_messages,
        quiet=dt.timedelta(seconds=settings.chime_quiet_seconds),
        cooldown=dt.timedelta(minutes=settings.chime_cooldown_minutes),
        daily_cap=settings.chime_daily_cap,
        daily_checks=settings.chime_daily_checks,
        reactions=settings.chime_reactions,
        reaction_cap=settings.chime_reaction_daily_cap,
        follow=dt.timedelta(minutes=settings.chime_follow_minutes),
        follow_cap=settings.chime_follow_daily_cap,
    )
    application.bot_data[chime.STATE_KEY] = chime.ChimeState()

    database = cast(Database, application.bot_data[chat.DB_KEY])
    state = HealthState()
    application.bot_data[HEALTH_STATE_KEY] = state
    application.bot_data[HEALTH_KEY] = HealthServer(
        state, port=settings.health_port, database_probe=database.healthy
    )
    # Each model's flex tier, read by a job and shared by every view of the
    # chain. Off unless LLM_PREFER_FLEX: then nothing is read or sent.
    flex = FlexRoutes(enabled=settings.llm_prefer_flex)
    application.bot_data[chat.FLEX_KEY] = flex
    failed_spend = FailedSpend(application.bot_data[chat.DB_KEY])
    application.bot_data[FAILED_SPEND_KEY] = failed_spend
    chain = ModelChain(
        client,
        chain=settings.model_chain,
        max_tokens=settings.llm_max_tokens,
        reasoning_effort=settings.llm_reasoning_effort,
        claude=claude,
        claude_effort=settings.llm_claude_effort,
        claude_max_tokens=settings.llm_claude_max_tokens,
        answer_history_tokens=settings.llm_tool_answer_history_tokens,
        flex=flex,
        spend=failed_spend,
    )
    application.bot_data[chat.CHAIN_KEY] = chain
    if settings.archive_reader_model:
        application.bot_data[archive.READER_KEY] = Reader(chain, settings.archive_reader_model)
    if settings.chime_check_model:
        # Built from the reply chain, so it shares the client and the credit
        # wall: a reply that finds the credit spent stops the check trying too.
        application.bot_data[chime.CHECK_CHAIN_KEY] = chain.checked_by(
            settings.chime_check_model,
            effort=settings.chime_check_effort,
            max_tokens=chime_prompt.CHECK_MAX_TOKENS,
        )

    # New messages only, for every command and for chat. Telegram delivers an
    # edit as an update of its own: CommandHandler accepts one by default and
    # filters.TEXT matches it like a new message, so until 2026-09-22 an edited
    # question was answered and billed a second time, and an edited /remind set
    # a second reminder. Edits go to chat.on_edited, which answers nothing.
    new_only = filters.UpdateType.MESSAGE
    not_edited = ~filters.UpdateType.EDITED
    application.add_handler(CommandHandler("start", guard(commands.start), filters=new_only))
    application.add_handler(CommandHandler("help", guard(commands.help_command), filters=new_only))
    application.add_handler(CommandHandler("reset", guard(commands.reset), filters=new_only))
    application.add_handler(CommandHandler("model", guard(commands.model), filters=new_only))
    application.add_handler(CommandHandler("effort", guard(effort.effort), filters=new_only))
    application.add_handler(
        CommandHandler("modellist", guard(commands.modellist), filters=new_only)
    )
    application.add_handler(CommandHandler("search", guard(commands.search), filters=new_only))
    application.add_handler(CommandHandler("persona", guard(personas.persona), filters=new_only))
    # A character sent as a file, the command in its caption, which a
    # CommandHandler does not read. Before the attachments handler below.
    application.add_handler(
        MessageHandler(
            filters.Document.ALL & filters.CaptionRegex(personas.CAPTION) & new_only,
            guard(personas.from_caption),
        )
    )
    # In handlers/chat.py rather than commands.py: a retry is a whole turn, and
    # it runs through the same pipeline as a message.
    application.add_handler(CommandHandler("retry", guard(chat.retry), filters=new_only))
    application.add_handler(CommandHandler("remind", guard(reminders.remind), filters=new_only))
    application.add_handler(
        CommandHandler("reminders", guard(reminders.list_reminders), filters=new_only)
    )
    application.add_handler(
        CommandHandler("timezone", guard(reminders.timezone_command), filters=new_only)
    )
    application.add_handler(CommandHandler("remember", guard(memories.remember), filters=new_only))
    application.add_handler(
        CommandHandler("memory", guard(memories.list_memories), filters=new_only)
    )
    application.add_handler(CommandHandler("quote", guard(quotes.quote), filters=new_only))
    application.add_handler(CommandHandler("forgetme", guard(memories.forget_me), filters=new_only))
    application.add_handler(
        CommandHandler("monitor", guard(monitor.monitor_command), filters=new_only)
    )
    application.add_handler(CommandHandler("chime", guard(chime.chime_command), filters=new_only))
    application.add_handler(CommandHandler("catchup", guard(catchup.catchup), filters=new_only))
    application.add_handler(CommandHandler("optout", guard(monitor.opt_out), filters=new_only))
    application.add_handler(CommandHandler("optin", guard(monitor.opt_in), filters=new_only))
    application.add_handler(CommandHandler("stats", guard(commands.stats), filters=new_only))
    application.add_handler(CommandHandler("compare", guard(compare.compare), filters=new_only))
    # Telegram's own poll and die (Phase 28): no model, nothing stored.
    application.add_handler(CommandHandler("poll", guard(games.poll), filters=new_only))
    application.add_handler(CommandHandler("roll", guard(games.roll), filters=new_only))
    # Who's coming, with buttons (Phase 37): no model unless a deadline is read.
    application.add_handler(CommandHandler("rsvp", guard(rsvp.rsvp), filters=new_only))
    # Birthdays (Phase 38): set in code, greeted on the day by the job below.
    application.add_handler(CommandHandler("birthday", guard(birthdays.birthday), filters=new_only))
    application.add_handler(
        CommandHandler("birthdays", guard(birthdays.birthdays), filters=new_only)
    )
    application.add_handler(CommandHandler("wrapped", guard(wrapped.wrapped), filters=new_only))
    # What changed in the bot (Phase 36): read from the packaged changelog, no model.
    application.add_handler(
        CommandHandler("changelog", guard(commands.changelog), filters=new_only)
    )
    # The owner's usage summary on demand (Phase 35): refused to anyone else.
    application.add_handler(CommandHandler("report", guard(weekly.report), filters=new_only))
    # The owner posts the newest changelog release to the groups (Phase 41).
    application.add_handler(CommandHandler("announce", guard(announce.announce), filters=new_only))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND & not_edited, guard(chat.respond))
    )
    # Attachments arrive as photos or documents, with the prompt in the caption
    # rather than the text, so filters.TEXT does not match them.
    application.add_handler(
        MessageHandler((filters.PHOTO | filters.Document.ALL) & not_edited, guard(chat.respond))
    )
    application.add_handler(MessageHandler(filters.UpdateType.EDITED, guard(chat.on_edited)))
    # A join arrives as a service message with no text, so neither handler
    # above sees it. Only a monitored group does anything with one.
    application.add_handler(
        MessageHandler(filters.StatusUpdate.NEW_CHAT_MEMBERS, guard(monitor.on_new_members))
    )
    # A group upgraded to a supergroup, announced in both chats (5.19). Guarded
    # by the group it was: the supergroup's own ID is allowed by nothing yet.
    guard_by_old_chat = require_allowlist(settings, chat_of=supergroup.old_chat_of)
    application.add_handler(
        MessageHandler(filters.StatusUpdate.MIGRATE, guard_by_old_chat(supergroup.on_migrated))
    )
    # A callback query is a handler type of its own: neither MessageHandler
    # above matches one, so this line is the whole of what makes the /model
    # keyboard work. Guarded like everything else, because an inline button
    # persists in chat history and stays tappable long after it was sent,
    # including by someone who is not allowlisted.
    application.add_handler(
        CallbackQueryHandler(guard(commands.on_model_selected), pattern=f"^{commands.PIN_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(guard(effort.on_effort_selected), pattern=f"^{effort.EFFORT_PREFIX}")
    )
    # Its own prefix and its own handler: one pattern must not claim the
    # other's buttons, and both keyboards can be on screen at once.
    application.add_handler(
        CallbackQueryHandler(
            guard(commands.on_modellist_action), pattern=f"^{commands.LIST_PREFIX}"
        )
    )
    # The /search button. Registered whether or not LLM_WEB_SEARCH is on, so a
    # button left over from before it was switched off is answered, not dropped.
    application.add_handler(
        CallbackQueryHandler(
            guard(commands.on_search_toggled), pattern=f"^{commands.SEARCH_PREFIX}"
        )
    )
    application.add_handler(
        CallbackQueryHandler(
            guard(personas.on_persona_selected), pattern=f"^{personas.PERSONA_PREFIX}"
        )
    )
    # Cancel buttons on a /remind confirmation and on the /reminders list.
    application.add_handler(
        CallbackQueryHandler(
            guard(reminders.on_reminder_action), pattern=f"^{reminders.REMIND_PREFIX}"
        )
    )
    # The second-model buttons on a /compare.
    application.add_handler(
        CallbackQueryHandler(guard(compare.on_compare_choice), pattern=f"^{compare.COMPARE_PREFIX}")
    )
    # Delete buttons on the /memory list.
    application.add_handler(
        CallbackQueryHandler(guard(memories.on_memory_action), pattern=f"^{memories.MEMORY_PREFIX}")
    )
    # In, Maybe and Out under an /rsvp.
    application.add_handler(
        CallbackQueryHandler(guard(rsvp.on_rsvp_tap), pattern=f"^{rsvp_prompt.RSVP_PREFIX}")
    )
    # Post and Cancel under an /announce preview.
    application.add_handler(
        CallbackQueryHandler(
            guard(announce.on_announce_tap), pattern=f"^{announce.ANNOUNCE_PREFIX}"
        )
    )
    # Delete buttons under a quote.
    application.add_handler(
        CallbackQueryHandler(guard(quotes.on_quote_action), pattern=f"^{quotes.QUOTE_PREFIX}")
    )
    application.add_error_handler(errors.on_error)

    # Group -1 runs before the real handlers and never consumes an update, so
    # health tracking sees everything Telegram sends, including messages the
    # bot goes on to ignore.
    application.add_handler(TypeHandler(Update, _record_update), group=-1)

    # Search is two pieces wired together here: how the bot searches, which the
    # handler hands to the chain, and the job that keeps the set of models that
    # can call tools fresh. Switched off, neither exists.
    application.bot_data[chat.SEARCH_KEY] = (
        WebSearch(
            engine=settings.llm_web_search_engine,
            max_results=settings.llm_web_search_results,
            blocked_domains=tuple(settings.llm_web_search_blocked_domains),
        )
        if settings.llm_web_search
        else None
    )
    # Pictures likewise: how the bot draws, and the day's cap per chat. They
    # share the tool listing with search, which the job below keeps fresh.
    image_model = settings.llm_image_model.strip()
    application.bot_data[chat.IMAGES_KEY] = (
        # With no image model the function is still offered when Claude can draw.
        ImageGeneration(model=image_model) if image_model or settings.llm_drawing_model else None
    )
    application.bot_data[chat.IMAGE_CAP_KEY] = settings.llm_image_daily_cap
    application.bot_data[drawing.MODEL_KEY] = settings.llm_drawing_model
    application.bot_data[drawing.CAP_KEY] = settings.llm_drawing_daily_cap

    if application.job_queue is not None:
        application.job_queue.run_repeating(
            _prune_buckets, interval=PRUNE_INTERVAL_SECONDS, first=PRUNE_INTERVAL_SECONDS
        )
        # Polls the reminders table rather than scheduling one timer per
        # reminder, so a deploy loses nothing and cancelling is a row delete.
        application.job_queue.run_repeating(
            reminders.deliver_due,
            interval=reminders.DELIVERY_INTERVAL_SECONDS,
            first=reminders.DELIVERY_INTERVAL_SECONDS,
        )
        # Wishes happy birthday on the day, once, by polling the table.
        application.job_queue.run_repeating(
            birthdays.greet_due,
            interval=birthdays.GREET_INTERVAL_SECONDS,
            first=birthdays.GREET_INTERVAL_SECONDS,
        )
        # Closes RSVPs at their deadline, by polling the table like reminders.
        application.job_queue.run_repeating(
            rsvp.close_due,
            interval=rsvp.CLOSE_INTERVAL_SECONDS,
            first=rsvp.CLOSE_INTERVAL_SECONDS,
        )
        application.job_queue.run_repeating(
            _flush_traffic, interval=TRAFFIC_FLUSH_SECONDS, first=TRAFFIC_FLUSH_SECONDS
        )
        # First run at once: a deploy that was down a while may have kept
        # messages already past the window.
        application.job_queue.run_repeating(
            monitor.purge_chatter, interval=monitor.PURGE_INTERVAL_SECONDS, first=1
        )
        # Set here and only here, so without the purge nothing is ever kept.
        application.bot_data[chat.CHATTER_PURGE_KEY] = True
        # Soon after startup, like the chatter purge: a bot that was down a
        # while may hold conversation already past HISTORY_KEEP_DAYS.
        application.job_queue.run_repeating(
            commands.purge_history, interval=commands.HISTORY_PURGE_SECONDS, first=60
        )
        # Polled, like reminders: a timer per chat would die with the process.
        application.job_queue.run_repeating(
            chime.check_chats,
            interval=chime.CHECK_INTERVAL_SECONDS,
            first=chime.CHECK_INTERVAL_SECONDS,
        )
        # Polled too, and it does nothing unless a Claude entry is in the chain.
        application.job_queue.run_repeating(
            credit_notice.post_credit_notices,
            interval=credit_notice.CHECK_INTERVAL_SECONDS,
            first=credit_notice.CHECK_INTERVAL_SECONDS,
        )
        if settings.history_daily_notes:
            # Hourly, so a bot that was down still writes yesterday's notes.
            application.job_queue.run_repeating(
                notes.write_daily_notes, interval=notes.INTERVAL_SECONDS, first=120
            )
        if settings.owner_weekly_summary and settings.owner_user_id is not None:
            # Hourly, never a timer per week: the recorded week is what stops a
            # deploy sending twice, and a bot down on Monday sends at its next
            # pass that week.
            application.job_queue.run_repeating(
                weekly.send_weekly_summary, interval=weekly.INTERVAL_SECONDS, first=60
            )
        elif settings.owner_weekly_summary:
            log.warning("weekly_summary_unscheduled", reason="OWNER_USER_ID is not set")
        if claude is not None:
            # Within seconds of startup, then hourly: which models /model may
            # offer, and what each one accepts. Counted from here, not from when
            # the scheduler starts: at 1 second the time had passed by then on
            # 2026-12-15, and the first read was silently an hour away.
            application.job_queue.run_repeating(
                _refresh_claude_models, interval=TOOL_MODELS_REFRESH_SECONDS, first=5
            )
            if settings.llm_claude_cache_warm_pings:
                # Each minute, so a cache entry is renewed inside its hour.
                application.job_queue.run_repeating(
                    cache_warm.keep_warm,
                    interval=cache_warm.INTERVAL_SECONDS,
                    first=cache_warm.INTERVAL_SECONDS,
                )
        if settings.llm_prefer_flex:
            # Within seconds of startup, then hourly: until the first read
            # lands every request routes as OpenRouter chooses.
            application.job_queue.run_repeating(
                _refresh_flex_routes, interval=TOOL_MODELS_REFRESH_SECONDS, first=5
            )
        pictures = application.bot_data[chat.IMAGES_KEY] is not None
        if settings.llm_web_search or pictures or settings.history_recall_tokens:
            # First run within seconds, so search and pictures are available
            # shortly after startup rather than an hour into it.
            application.job_queue.run_repeating(
                _refresh_tool_models, interval=TOOL_MODELS_REFRESH_SECONDS, first=5
            )
    else:
        # job-queue is an installed extra, so this should not happen. Say so
        # rather than leaking buckets quietly.
        log.warning(
            "job_queue_unavailable",
            detail=(
                "rate limit buckets will not be pruned, web search and pictures stay off, "
                "reminders will not be sent, group traffic is written only at shutdown, "
                "and /monitor keeps nothing, so nothing chimes in"
            ),
        )

    log.info(
        "handlers_registered",
        allowlisted_users=len(settings.allowed_user_ids),
        allowlisted_chats=len(settings.allowed_chat_ids),
        model_chain=settings.model_chain,
        batches=len(settings.model_batches),
        vision_models=settings.vision_chain,
        reasoning_effort=settings.llm_reasoning_effort,
        claude=settings.uses_claude,
        claude_effort=settings.llm_claude_effort if settings.uses_claude else None,
        claude_credit_usd=settings.llm_claude_monthly_credit_usd or None,
        claude_cache_ttl=settings.llm_claude_cache_ttl if settings.uses_claude else None,
        web_fetch=settings.llm_web_fetch if settings.uses_claude else None,
        code_execution=settings.llm_code_execution if settings.uses_claude else None,
        # Which parts are set, not where: enough to tell a location is sent.
        search_location=sorted(settings.search_location) if settings.uses_claude else None,
        chime_check_model=settings.chime_check_model or None,
        chime_reactions=settings.chime_reactions,
        chime_follow_minutes=settings.chime_follow_minutes,
        monthly_budget_usd=settings.llm_monthly_budget_usd,
        max_input_price=settings.llm_max_input_price,
        max_output_price=settings.llm_max_output_price,
        web_search=settings.llm_web_search,
        web_search_engine=settings.llm_web_search_engine,
        web_search_results=settings.llm_web_search_results,
        image_model=image_model or None,
        image_daily_cap=settings.llm_image_daily_cap,
        drawing_model=settings.llm_drawing_model or None,
        archive_reader_model=settings.archive_reader_model or None,
        drawing_daily_cap=settings.llm_drawing_daily_cap,
    )
    return application
