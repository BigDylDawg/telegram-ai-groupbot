"""Command handlers. Thin by rule: parse, delegate, format, reply."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.constants import ChatAction, ChatType, ParseMode
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from gptbot.chat import changelog as changes
from gptbot.chat.persona import (
    CUSTOM_KEY,
    CUSTOM_LABEL,
    CUSTOM_USAGE,
    DEFAULT_LABEL,
    DEFAULT_SUMMARY,
    PERSONAS,
    VOICE_KEYS,
    clean_custom,
    custom_refusal,
)
from gptbot.chat.persona import find as find_persona
from gptbot.config import Settings
from gptbot.core.formatting import (
    TELEGRAM_MAX_MESSAGE,
    TIME_LOCAL,
    escape,
    split_for_render,
    time_tag,
)
from gptbot.core.identity import ADMIN_ROLES, RoleCache
from gptbot.core.markdown import to_html
from gptbot.core.reply import reply, reply_html
from gptbot.core.traffic import LULL_MIN_MESSAGES, LULL_QUIET
from gptbot.core.typing_indicator import TypingIndicator
from gptbot.db import history, notes, preferences, rsvps, traffic, usage, workspaces
from gptbot.db.models import SMOKE
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import drawing
from gptbot.handlers.archive import archived
from gptbot.handlers.chat import (
    BUDGET_USD_KEY,
    CATALOGUE_KEY,
    CHAIN_KEY,
    CLIENT_KEY,
    DB_KEY,
    FLEX_KEY,
    OWNER_KEY,
    SEARCH_KEY,
    VISION_KEY,
)
from gptbot.llm.catalogue import (
    Catalogue,
    CatalogueModel,
    Smoke,
    smoke_test,
    smoke_test_claude,
)
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import CODE_TOOL_NAME, ClaudeClient
from gptbot.llm.claude_models import CHAT_EFFORTS, ClaudeModel, matching, named
from gptbot.llm.client import OpenRouterClient
from gptbot.llm.errors import CatalogueUnavailable
from gptbot.llm.flex import FlexRoutes, read_soon
from gptbot.llm.image import ImageGeneration
from gptbot.llm.providers import CLAUDE_PREFIX, is_claude
from gptbot.llm.search import WebSearch
from gptbot.llm.spend import Wall, credit_cycle_start, free_entries, next_credit_refresh
from gptbot.log import get_logger

log = get_logger(__name__)

HELP = """<b>GPTBot</b> {version}

Send a message and the bot answers. No command needed.

/start  this message
/help   this message
/reset  forget this chat's conversation history
/model  show the chain, and pin which model leads for this chat, any Claude model included
/effort  how hard Claude thinks before it answers here, like /effort high
/modellist  browse the most capable models within the price limits, and pin one
/modellist ID  pin any model in the catalogue by its ID, even one too new to be listed
/compare  ask this chat's model and one more the same question, side by side
/poll  post a poll: /poll Where tonight? | pizza | tacos, ending | multi shuffle blind 2h if wanted
/rsvp  ask who's coming, with buttons; /rsvp Dinner Fri 7pm | Thu 6pm closes it with a count
/birthday  set yours here, like /birthday 14 March; /birthdays lists who's next
/roll  roll a die, or let it pick: /roll pizza | tacos | curry
/search  turn web search on or off for this chat
/persona  change how the bot talks here, or describe one: /persona talk like a pirate
/retry  redo the last reply, on a different model; /retry shorter steers it
/remind  set a reminder, like /remind tomorrow at 5pm to call mum, or every 2 hours until 6pm
/reminders  list and cancel reminders in this chat
/timezone  the timezone reminders here read times in, like /timezone Europe/London
/remember  keep a fact for this chat, like /remember I'm vegetarian
/memory  see and delete the facts the bot keeps in this chat
/quote  as a reply, save that line; alone, post a saved one; /quote word or /quote @name finds one
/forgetme  delete your facts, quotes, birthday, RSVP answers and kept messages here
/monitor  in a group, keep its recent messages as context (off unless an owner turns it on)
/chime  in a monitored group, let the bot join in unasked now and then (owners only)
/catchup  in a monitored group, what was said since you last spoke, or /catchup 6h
/optout  owners only, as a reply to someone: stop keeping their messages here, and delete them
/optin  owners only, as a reply to someone: keep their messages again
{owner}/stats  this chat's replies and tokens, and what the bot has spent this month
/wrapped  a look back at this chat's last few months, in numbers and a paragraph
/changelog  what changed in the bot lately; /changelog all lists every release

The bot remembers the recent conversation in each chat, so you can ask a
follow-up without repeating yourself. Reply to a message to point at it
directly: whatever you quote is used as context, and a photo, PDF or text file
is read, whoever posted it. An album of photos is read whole. What is said to the bot is
deleted after {days} days, and /reset deletes a chat's at once.{notes}{archive}

Anything you /remember stays until someone deletes it, and /reset does not
touch it. It is kept per chat, so something you tell the bot privately never
comes up in a group.

An /rsvp shows each person's name under their answer, and is deleted with
its answers after {days} days. A birthday is kept until you remove it
(/birthday off or /forgetme), and on the day the bot wishes you happy
birthday in the group.

Lines saved with /quote stay in the chat's quote book until someone deletes
them, longer than the {days} days conversation is kept, and /reset does not
touch them. /forgetme deletes the ones of you.

Questions about current events, prices or anything recent can be looked up on
the web, and a searched reply names its sources. /search off stops
that in this chat.
{pictures}{marks}{files}{harder}
Replies come from a chain of models on OpenRouter. When the pool is busy a
reply can take a few seconds longer than usual, or fall back to another model.
/model pins which one leads here; the rest of the chain still catches a
failure. Start a message with a model's short name and a comma or colon to
have that model answer just that message."""


# Shown only while LLM_IMAGE_MODEL is set, so /help never offers what is off.
PICTURES = """
Ask for a picture and the bot draws one. Reply to a picture, its own or anyone's,
with what to change, or send a photo with it. Each chat can have {cap} a day.
"""

# Added to it while Claude can draw (Phase 45).
DRAWINGS = """\
When that is not possible, a Claude model draws one instead, which comes a few
minutes after the reply. Each chat can have {cap} of those a day.
"""


# Shown only while Claude can run code (Phase 43), which is what opens them.
FILES = """
Send a spreadsheet, a Word or PowerPoint file, a zip or a long CSV with your
question, or reply to one anyone posted, and a Claude model opens it. Ask for
a change to a file or chart from the last day, or reply to one, and that file
is changed. Those files stay in
Anthropic's sandbox for up to 30 days and cannot be deleted sooner: /reset or
/forgetme only makes the bot lose its way back to them.
"""


# Shown only while photos can be marked up (Phase 49).
MARKS = """
Send a photo, or reply to one, and ask for something in it to be circled, boxed,
labelled or pointed at, and the bot sends it back marked.
"""


# Shown only while "think hard" does something (Phase 48).
HARDER = """
For a tricky question, start or end your message with "think hard" and Claude
puts more thought into that one reply. It takes longer.
"""


# Whether daily notes are on (Phase 23), so /help says what is kept only when it is.
NOTES_ON_KEY = "daily_notes_on"
NOTES = (
    " The bot also keeps a few lines a day on what each chat talked about, topics "
    "only, deleted on the same schedule; /forgetme removes those from days you "
    "were in the conversation."
)


# Shown only in a group whose messages are kept for good (Phase 51).
ARCHIVE = """

This group's messages are also kept for good, with the ones not sent to the
bot and any older history that was loaded. Ask about something from long ago
and a Claude model can look it up. /reset and the {days} days leave them alone;
/forgetme deletes yours, and an owner's /optout stops any more being kept."""


# The lines only the bot's owner can use, put into /help's command list for
# the owner alone (Phase 41): everyone else's menu leaves them out too. One
# line per entry of `bot.OWNER_COMMANDS`, which a test holds equal. They fill
# a slot in the list, so no other line of /help is ever matched or dropped.
OWNER_ONLY_HELP = """\
/report  the bot's owner only, in a direct chat: the last 7 days of use across every chat
/announce  the bot's owner only, in a direct chat: post the newest changelog release to the groups
"""


def help_text(bot_data: dict[str, Any], *, owner: bool = False, chat_id: int | None = None) -> str:
    """/help as this deployment runs: its retention, and pictures only if they are on.

    The owner-only commands appear only for `owner`, the bot's owner asking
    in a direct chat, as the command menus do (`bot.menus`).
    """
    pictures = ""
    if isinstance(bot_data.get(chat_handler.IMAGES_KEY), ImageGeneration):
        pictures = PICTURES.format(cap=bot_data.get(chat_handler.IMAGE_CAP_KEY))
        if bot_data.get(drawing.MODEL_KEY):
            pictures += DRAWINGS.format(cap=bot_data.get(drawing.CAP_KEY))
    claude = bot_data.get(chat_handler.CLAUDE_KEY)
    opens = isinstance(claude, ClaudeClient) and CODE_TOOL_NAME in claude.server_tools()
    noted = NOTES if bot_data.get(NOTES_ON_KEY) else ""
    kept = (
        ARCHIVE.format(days=keep_days(bot_data))
        if chat_id is not None and archived(bot_data, chat_id)
        else ""
    )
    return HELP.format(
        version=escape(changes.VERSION),
        days=keep_days(bot_data),
        pictures=pictures,
        files=FILES if opens else "",
        marks=MARKS if bot_data.get(chat_handler.MARKS_KEY) else "",
        harder=HARDER if bot_data.get(chat_handler.THINK_HARD_KEY) else "",
        notes=noted,
        archive=kept,
        owner=OWNER_ONLY_HELP if owner else "",
    )


def help_parts(text: str, limit: int = TELEGRAM_MAX_MESSAGE) -> list[str]:
    """/help in messages that each fit, split only at a paragraph break.

    The text is HTML whose only tags sit inside one paragraph, so a cut
    between paragraphs never splits a tag pair. Passed 4,096 characters with
    every feature on in Phase 41; split rather than trimmed, so nothing has
    to be left out to fit.
    """
    parts: list[str] = []
    current = ""
    for paragraph in text.split("\n\n"):
        joined = f"{current}\n\n{paragraph}" if current else paragraph
        if current and len(joined) > limit:
            parts.append(current)
            current = paragraph
        else:
            current = joined
    parts.append(current)
    return parts


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return
    owner = is_bot_owner(update, context) and message.chat.type == ChatType.PRIVATE
    text = help_text(context.application.bot_data, owner=owner, chat_id=message.chat_id)
    for part in help_parts(text):
        await reply(message, part, parse_mode=ParseMode.HTML)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await start(update, context)


async def changelog(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """What changed in the bot (Phase 36): the latest releases, every one, or one by version.

    No model and no rate limit: it reads the file shipped in the package.
    Split by rendered length, since /changelog all grows with every release.
    """
    message = update.effective_message
    if message is None:
        return
    argument = " ".join(context.args or [])
    text = changes.command_text(argument)
    for source, html in split_for_render(text, to_html):
        await reply_html(message, html, source)
    log.info("changelog_shown", chat_id=message.chat_id, all=argument.strip().lower() == "all")


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Forget this chat's history.

    Scoped to the chat it is run in, so /reset in a group clears the shared
    conversation for everyone rather than one person's view of it.
    """
    message = update.effective_message
    if message is None:
        return

    database = cast(Database, context.application.bot_data[DB_KEY])
    async with database.session() as db:
        removed = await history.clear(db, message.chat_id)
        # The daily notes summarise that conversation, so they go with it.
        noted = await notes.clear(db, message.chat_id)
        # So does the way back to files made in it (Phase 43).
        await workspaces.clear(db, message.chat_id)
    claude = context.application.bot_data.get(chat_handler.CLAUDE_KEY)
    if isinstance(claude, ClaudeClient):
        # Or the next ping would send the conversation just cleared (Phase 44).
        claude.forget_chat(message.chat_id)
    chat_handler.albums_of(context.application.bot_data).forget_chat(message.chat_id)

    log.info("history_cleared", chat_id=message.chat_id, removed=removed, notes=noted)
    await reply(
        message, "Forgotten. Starting fresh." if removed else "There was nothing to forget."
    )


# How long conversation is kept, as a timedelta, from HISTORY_KEEP_DAYS.
HISTORY_KEEP_KEY = "history_keep"
HISTORY_PURGE_SECONDS = 3600


def keep_days(bot_data: dict[str, Any]) -> int:
    """HISTORY_KEEP_DAYS as the job applies it, for what the bot tells people."""
    keep = bot_data.get(HISTORY_KEEP_KEY)
    if isinstance(keep, dt.timedelta):
        return keep.days
    default: int = Settings.model_fields["history_keep_days"].default
    return default


async def purge_history(context: object) -> None:
    """The job: delete conversation older than HISTORY_KEEP_DAYS, in every chat."""
    application = getattr(context, "application", None)
    bot_data = application.bot_data if application else {}
    database = bot_data.get(DB_KEY)
    keep = bot_data.get(HISTORY_KEEP_KEY)
    if not isinstance(database, Database) or not isinstance(keep, dt.timedelta):
        return
    try:
        async with database.session() as db:
            cutoff = dt.datetime.now(tz=dt.UTC) - keep
            removed = await history.purge(db, before=cutoff)
            # A note goes with the conversation it summarises.
            noted = await notes.purge(db, before=cutoff.date())
            # RSVPs and their answers, which carry names (Phase 37).
            asked = await rsvps.purge(db, before=cutoff)
            # Sandboxes the API is about to let go of (Phase 43).
            await workspaces.purge(db, now=dt.datetime.now(tz=dt.UTC))
    except SQLAlchemyError as exc:
        # Retried on the next pass; logged, because a purge that keeps failing
        # is a promise to every chat quietly broken.
        log.warning("history_purge_failed", error=str(exc)[:200])
        return
    if removed or noted or asked:
        log.info("history_purged", removed=removed, notes=noted, rsvps=asked)


def build_status(settings: Settings) -> str:
    """A short, safe description of how the bot is configured.

    Never includes a token, a key, or a chat ID.
    """
    return (
        f"Models in chain: {len(settings.model_chain)} "
        f"across {len(settings.model_batches)} batch(es)\n"
        f"Primary: {escape(settings.llm_primary_model)}\n"
        f"Streaming: {'on' if settings.stream_replies else 'off'}"
    )


# Callback data is capped at 64 bytes by Telegram. The model ID goes in it
# rather than an index into the chain, deliberately: an index in a keyboard
# from before a .env change would silently pin whatever now sits at that
# position, while a name that has left the chain is caught and refused.
PIN_PREFIX = "pin:"
AUTO = "auto"
CALLBACK_DATA_LIMIT = 64

# Telegram has no disabled inline button, so "unclickable" is a button whose
# callback is answered and then ignored. Answered, not dropped: an unanswered
# callback leaves a spinner turning on the button forever.
NOOP = "noop"
NOOP_DATA = f"{PIN_PREFIX}{NOOP}"

# Between the chain's buttons and the Claude models' own list. Neither chooses
# anything, and neither can be a model: a chain entry has a slash or a colon.
CLAUDE_MENU = "claude"
CHAIN_MENU = "chain"

# What a typed /model argument may say to mean "no pin".
AUTO_WORDS = frozenset({"auto", "off", "clear", "none", "default"})


@dataclass(frozen=True)
class Choice:
    """What a typed /model argument resolved to.

    `model` None with `error` None means auto. Check `error` first: an
    unresolvable argument also leaves `model` None.
    """

    model: str | None = None
    error: str | None = None


def resolve_choice(chain: list[str], argument: str, claude: Sequence[ClaudeModel] = ()) -> Choice:
    """Turn "2", "gemma", "sonnet 5.5" or "auto" into a model, or an error.

    The chain first, then the `claude` models it does not list, except that a
    Claude model's whole name always means that model: "opus-5" is also a
    fragment of "claude-opus-5-5".

    A number is a position in the chain as /model prints it, one based. A
    fragment matches case insensitively and must match exactly one entry:
    "google" spans two models in the shipped chain, and guessing which one was
    meant is worse than asking.
    """
    argument = argument.strip()
    if argument.lower() in AUTO_WORDS:
        return Choice()

    if argument.isdigit():
        position = int(argument)
        if 1 <= position <= len(chain):
            return Choice(model=chain[position - 1])
        return Choice(
            error=f"There is no model {position}. The chain has {len(chain)}, or say auto."
        )

    whole = named(claude, argument)
    if whole is not None:
        return Choice(model=whole.entry)

    matches = [entry for entry in chain if argument.lower() in entry.lower()]
    if len(matches) == 1:
        return Choice(model=matches[0])
    if not matches:
        several = matching(claude, argument)
        if len(several) == 1:
            return Choice(model=several[0].entry)
        if several:
            return Choice(
                error="Which one? " + ", ".join(model.short_name for model in several) + "."
            )
        # Where a newly released model's ID usually ends up typed first.
        return Choice(
            error=(
                "Nothing in the chain matches that. Send /model to see the list, or "
                "/modellist followed by a model's ID to pin any model in the catalogue."
            )
        )
    return Choice(
        error=(
            "That matches "
            + str(len(matches))
            + " models. Be more specific, or use the number from /model."
        )
    )


def pin_keyboard(
    chain: list[str], pinned: str | None, claude: Sequence[ClaudeModel] = ()
) -> InlineKeyboardMarkup:
    """One button per chain entry, plus Auto, with the current choice marked.

    Built from the configured chain, so nothing outside it is selectable here;
    the `claude` models have a list of their own behind one more button. The
    model IDs on the buttons are inside the deliberate /model exception to "no
    model ID reaches a chat": which model answers is what the chain decides and
    is otherwise invisible.
    """
    rows = []
    for position, name in enumerate(chain, start=1):
        data = f"{PIN_PREFIX}{name}"
        if len(data.encode()) > CALLBACK_DATA_LIMIT:
            # Never silently: a model that cannot be a button is still
            # pinnable by name, and the log is the only place that says so.
            log.warning("model_button_skipped", model=name, reason="callback data too long")
            continue
        mark = "\u2713 " if name == pinned else ""
        rows.append([InlineKeyboardButton(f"{mark}{position}. {name}", callback_data=data)])

    if claude:
        chosen = next((m for m in claude if m.entry == pinned and pinned not in chain), None)
        label = "Claude models..." if chosen is None else f"\u2713 {chosen.name}"
        rows.append([InlineKeyboardButton(label, callback_data=PIN_PREFIX + CLAUDE_MENU)])

    mark = "\u2713 " if pinned is None else ""
    rows.append(
        [InlineKeyboardButton(f"{mark}Auto (chain order)", callback_data=PIN_PREFIX + AUTO)]
    )
    return InlineKeyboardMarkup(rows)


def claude_keyboard(claude: Sequence[ClaudeModel], pinned: str | None) -> InlineKeyboardMarkup:
    """Every Claude model that can be chosen, two to a row, and the way back."""
    buttons = [
        InlineKeyboardButton(
            ("\u2713 " if model.entry == pinned else "") + model.short_name,
            callback_data=f"{PIN_PREFIX}{model.entry}",
        )
        for model in claude
        if len(f"{PIN_PREFIX}{model.entry}".encode()) <= CALLBACK_DATA_LIMIT
    ]
    rows = [buttons[i : i + COLUMNS] for i in range(0, len(buttons), COLUMNS)]
    rows.append([InlineKeyboardButton("Back", callback_data=PIN_PREFIX + CHAIN_MENU)])
    return InlineKeyboardMarkup(rows)


def render_claude_models(pinned: str | None) -> str:
    """What the list of Claude models says above its buttons."""
    lines = ["<b>Claude models</b>", ""]
    if pinned is not None and is_claude(pinned):
        lines += [f"<code>{escape(pinned)}</code> leads this chat.", ""]
    lines += [
        "Tap one to have it lead this chat. The configured chain stays underneath and "
        "still catches a failure.",
        "",
        "Only the bot's owner or a group admin can choose one, since it is paid for. "
        "/effort sets how hard it thinks here.",
    ]
    return "\n".join(lines)


def selection_keyboard(pinned: str | None) -> InlineKeyboardMarkup:
    """The collapsed view's one button, which does nothing on purpose.

    A choice made is not a choice offered, so once something is selected there
    is no list left to show. The button names what is selected rather than
    saying "selected", because the state is the only thing worth reading here.
    """
    label = "Auto" if pinned is None else pinned.split("/")[-1]
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton(f"\u2713 {label} selected", callback_data=NOOP_DATA)]]
    )


def render_choice(chain: ModelChain, served: str | None, pinned: str | None) -> str:
    """What a chat sees after choosing: no list, just what will answer.

    The keyboard is a dead end by design, so this has to say how to get back to
    choosing. Shown only when a choice is actually made; sending /model or
    /modellist still opens the full list, because sending the command is a
    request to browse.
    """
    if pinned is None:
        lines = ["<b>Auto</b>", "", "The configured chain answers, in order:"]
        for position, name in enumerate(chain.chain, start=1):
            suffix = "  <i>(primary, retried before any fallback)</i>" if position == 1 else ""
            lines.append(f"{position}. <code>{escape(name)}</code>{suffix}")
    elif pinned in chain.chain:
        lines = ["<b>Pinned</b>", "", "This chat tries them in this order:"]
        for position, name in enumerate(chain.led_by(pinned).chain, start=1):
            suffix = "  <i>(pinned, tried first)</i>" if position == 1 else ""
            lines.append(f"{position}. <code>{escape(name)}</code>{suffix}")
    elif is_claude(pinned):
        lines = [
            "<b>Pinned</b>",
            "",
            f"<code>{escape(pinned)}</code> leads this chat's chain.",
            "",
            "The configured chain sits underneath it and still catches a failure.",
        ]
    else:
        # A catalogue pin. Which entries sit beneath it is decided per turn
        # from the free ones, and working that out here would mean a listing
        # request to draw a menu, so this says the shape rather than the list.
        lines = [
            "<b>Pinned</b>",
            "",
            f"<code>{escape(pinned)}</code> leads this chat's chain.",
            "",
            "It is not one of the configured models, so the free chain sits "
            "underneath it and still catches a failure.",
        ]

    lines.append("")
    if served:
        lines.append(f"Last reply here came from <code>{escape(served)}</code>.")
    lines.append("Send /model or /modellist to choose again.")
    return "\n".join(lines)


def render_chain(
    chain: ModelChain, vision: list[str], served: str | None, pinned: str | None
) -> str:
    """The /model message body: the chain in the order it is actually tried."""
    order = chain.led_by(pinned).chain if pinned else chain.chain
    # A pin from /modellist is in no configured chain, so led_by leaves the
    # order alone. It still leads every turn, over the free entries only, and
    # a list that did not say so would show a primary this chat is not using.
    catalogue_pin = pinned if pinned is not None and pinned not in chain.chain else None

    lines = ["<b>Model chain</b>", ""]
    if catalogue_pin is not None and is_claude(catalogue_pin):
        lines += [
            f"<code>{escape(catalogue_pin)}</code> is pinned here and is tried first, "
            "over the whole chain below.",
            "",
        ]
    elif catalogue_pin is not None:
        lines += [
            f"<code>{escape(catalogue_pin)}</code> is pinned here from /modellist and is "
            "tried first. It is not in the configured chain below, so only that chain's "
            "free entries sit underneath it.",
            "",
        ]
    for position, name in enumerate(order, start=1):
        marks = []
        if position == 1 and catalogue_pin is None:
            marks.append("primary, retried before any fallback")
        if name == pinned:
            marks.append("pinned here")
        if name in vision:
            marks.append("images")
        suffix = f"  <i>({', '.join(marks)})</i>" if marks else ""
        lines.append(f"{position}. <code>{escape(name)}</code>{suffix}")

    lines.append("")
    if any(is_claude(entry) for entry in (*chain.chain, pinned or "")):
        lines.append(
            f"Effort: <code>{escape(chain.claude_effort)}</code> for Claude, "
            f"<code>{escape(chain.reasoning_effort)}</code> for the rest. "
            "/effort changes Claude's here."
        )
    else:
        lines.append(
            f"Reasoning effort: <code>{escape(chain.reasoning_effort)}</code> "
            "(always on, it cannot be disabled on the primary)"
        )
    lines.append(f"Output budget: {chain.max_tokens} tokens, shared with the reasoning above")

    lines.append("")
    lines.append(
        f"Last reply here came from <code>{escape(served)}</code>."
        if served
        else "Nothing has been answered in this chat yet."
    )

    lines.append("")
    lines.append(
        "Tap to change which model leads for this chat. Auto uses the "
        "configured order. A pin only changes what is tried first: the rest of "
        "the chain still catches a failure."
    )
    return "\n".join(lines)


async def _spends(context: ContextTypes.DEFAULT_TYPE, chain: ModelChain, model: str | None) -> bool:
    """Whether leading this chat with `model` spends what the configured order would not.

    Auto and the configured primary never do: they are the order the operator
    set. A Claude entry always does, since it spends the subscription's
    credit. Any other entry does unless free_entries counts it free, which
    asks the catalogue and, when it cannot, assumes what it always has.
    Until 2026-10-26 neither /model path asked at all, though README promised
    owner or admin for paid models; harmless while the only paid entry was
    already the head, and not once a Claude head sat over a paid OpenRouter
    model (Phase 17).
    """
    if model is None or model == chain.primary:
        return False
    if is_claude(model):
        return True
    catalogue = context.application.bot_data.get(CATALOGUE_KEY)
    if isinstance(catalogue, Catalogue):
        free, _ = await free_entries(chain.chain, catalogue)
    else:
        free = chain.chain[1:]
    return model not in free


async def model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show the chain and what answered last, with buttons to re-head it.

    `/model 2`, `/model gemma`, `/model sonnet 5.5` and `/model auto` do the
    same thing without the keyboard, for anyone who would rather not hunt for
    a button. A Claude model need not be in the chain (Phase 42).
    """
    message = update.effective_message
    if message is None:
        return

    bot_data = context.application.bot_data
    chain = cast(ModelChain, bot_data[CHAIN_KEY])
    vision = cast(list[str], bot_data.get(VISION_KEY) or [])
    database = cast(Database, bot_data[DB_KEY])

    argument = " ".join(context.args or [])
    claude = chat_handler.claude_models(bot_data)
    chose = False
    if argument:
        choice = resolve_choice(chain.chain, argument, claude)
        if choice.error is not None:
            # Logged, or a pin that was asked for and refused leaves no trace,
            # and there is no telling afterwards which model someone wanted.
            log.info(
                "model_pin_rejected",
                chat_id=message.chat_id,
                model=argument[:100],
                reason="no single match in the chain",
                via="command",
            )
            await reply(message, choice.error)
            return
        if await _spends(context, chain, choice.model) and not await owner_or_admin(
            update, context
        ):
            log.info(
                "model_pin_refused",
                chat_id=message.chat_id,
                model=choice.model,
                reason="not owner",
                via="command",
            )
            await reply(message, NOT_ALLOWED_TO_SPEND)
            return
        chose = True
        if choice.model is not None and choice.model not in chain.chain:
            failure = await _typed_claude_pin(context, message.chat_id, choice.model, "command")
            if failure is not None:
                await reply(message, f"Not pinned: {failure}.")
                return
        else:
            async with database.session() as db:
                await _apply_pin(db, message.chat_id, choice.model, via="command")

    async with database.session() as db:
        served = await usage.last_model(db, message.chat_id)
        pinned = await chat_handler.current_pin(db, bot_data, message.chat_id, chain.chain)
        chain = await _at_chat_effort(db, message.chat_id, chain)

    # `/model 2` and `/model auto` are the same explicit choice as tapping a
    # button, so they get the same collapsed answer. A bare `/model` is a
    # request to browse and always opens the list, or the command would be
    # useless in whatever state the chat is already in.
    if chose:
        await reply(
            message,
            render_choice(chain, served, pinned),
            parse_mode=ParseMode.HTML,
            reply_markup=selection_keyboard(pinned),
        )
        return

    await reply(
        message,
        render_chain(chain, vision, served, pinned),
        parse_mode=ParseMode.HTML,
        reply_markup=pin_keyboard(chain.chain, pinned, claude),
    )


async def _at_chat_effort(db: AsyncSession, chat_id: int, chain: ModelChain) -> ModelChain:
    """`chain` at the chat's own /effort, so /model says what is really sent."""
    effort = await preferences.effective_claude_effort(db, chat_id, CHAT_EFFORTS)
    return chain if effort is None else chain.with_claude_effort(effort)


async def _typed_claude_pin(
    context: ContextTypes.DEFAULT_TYPE, chat_id: int, entry: str, via: str
) -> str | None:
    """Check and pin a Claude model someone typed, showing the bot at work. None once pinned."""
    async with TypingIndicator(
        lambda: context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    ):
        return await _smoke_and_pin_claude(context.application.bot_data, chat_id, entry, via=via)


async def _apply_pin(db: AsyncSession, chat_id: int, model_id: str | None, *, via: str) -> None:
    """Write the choice. `model_id` None means auto."""
    if model_id is None:
        cleared = await preferences.clear_pin(db, chat_id)
        log.info("model_pin_cleared", chat_id=chat_id, via=via, had_pin=cleared)
        return
    await preferences.pin_model(db, chat_id, model_id)
    log.info("model_pinned", chat_id=chat_id, model=model_id, via=via)


async def on_model_selected(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on the /model keyboard. Writes the choice and moves the check mark.

    Editing one message per tap is not the hazard CLAUDE.md's "never call
    edit_message_text directly from a handler" guards against. That rule is
    about streaming, where an answer arrives as roughly 130 fragments and one
    edit each is rate limited inside a second.
    """
    query = update.callback_query
    chat = update.effective_chat
    if query is None or query.data is None or chat is None:
        return

    bot_data = context.application.bot_data
    chain = cast(ModelChain, bot_data[CHAIN_KEY])
    vision = cast(list[str], bot_data.get(VISION_KEY) or [])
    database = cast(Database, bot_data[DB_KEY])

    selected = query.data.removeprefix(PIN_PREFIX)
    if selected == NOOP:
        # The collapsed view's dead button. Answered so no spinner is left
        # turning, and nothing else: there is no state to change.
        await query.answer()
        return

    claude = chat_handler.claude_models(bot_data)
    extra = next((m for m in claude if m.entry == selected and selected not in chain.chain), None)
    known = selected == AUTO or selected in chain.chain or extra is not None
    choice = None if selected == AUTO else selected
    # Which list to show when nothing was chosen: the one the tap came from.
    listing = extra is not None or selected == CLAUDE_MENU
    refused: str | None = None

    if selected in (CLAUDE_MENU, CHAIN_MENU):
        await query.answer()
    elif not known:
        # A keyboard from before the chain changed in .env. Say so, then
        # redraw it from current truth rather than leaving a dead button.
        log.info("model_pin_rejected", chat_id=chat.id, model=selected, reason="not in the chain")
        await query.answer(
            "That model has left the chain. Showing the current one.", show_alert=True
        )
    elif await _spends(context, chain, choice) and not await owner_or_admin(update, context):
        log.info(
            "model_pin_refused", chat_id=chat.id, model=selected, reason="not owner", via="button"
        )
        await query.answer(NOT_ALLOWED_TO_SPEND, show_alert=True)
        # Nothing was chosen, so the list stays, as for any refused tap.
        known = False
    elif extra is not None:
        # Answered before the check, which takes seconds and leaves the button
        # spinning; Telegram takes one answer per tap, so a failure is said in
        # the message instead.
        await query.answer(f"Checking {extra.name}...")
        refused = await _smoke_and_pin_claude(bot_data, chat.id, extra.entry, via="button")
        known = refused is None
    else:
        async with database.session() as db:
            await _apply_pin(db, chat.id, choice, via="button")
        await query.answer("Now on auto." if selected == AUTO else f"Pinned {selected}.")

    async with database.session() as db:
        served = await usage.last_model(db, chat.id)
        pinned = await chat_handler.current_pin(db, bot_data, chat.id, chain.chain)
        chain = await _at_chat_effort(db, chat.id, chain)

    # Any choice collapses the list. There is nothing left to choose from, and
    # a ticked entry among the others reads as one option rather than as the
    # current state. A refused tap keeps the list, because nothing was chosen.
    if known:
        body, markup = render_choice(chain, served, pinned), selection_keyboard(pinned)
    elif listing and claude:
        body, markup = render_claude_models(pinned), claude_keyboard(claude, pinned)
        if refused is not None:
            body = f"Not pinned: {escape(refused)}.\n\n{body}"
    else:
        body = render_chain(chain, vision, served, pinned)
        markup = pin_keyboard(chain.chain, pinned, claude)

    try:
        await query.edit_message_text(
            body,
            parse_mode=ParseMode.HTML,
            reply_markup=markup,
        )
    except BadRequest as exc:
        # Tapping the model that is already pinned produces an identical
        # message, which Telegram rejects. Nothing is wrong and the callback
        # has already been answered, so there is nothing to tell the user.
        if "not modified" not in str(exc).lower():
            raise


NO_REPLIES = "No replies in this chat yet."
# How /stats marks the time the Claude credit wall comes down (Phase 40b).
CREDIT_WALL_TIME_FORMAT = TIME_LOCAL

# Group traffic shown to the owner in /stats, most recent day last.
TRAFFIC_DAYS = 7


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}" if count == 1 else f"{count:,} {word}s"


def render_traffic(
    days: dict[dt.date, traffic.DayTraffic], today: dt.date, *, every_group: bool
) -> list[str]:
    """The last week of counted group traffic, one line a day, empty days included.

    Counts only, so there is nothing here to escape and no chat ID to leak:
    a direct chat sums every group rather than naming them.
    """
    title = f"Group traffic, last {TRAFFIC_DAYS} days" + (", every group" if every_group else "")
    lines = [f"<b>{title}</b>"]
    for offset in range(TRAFFIC_DAYS - 1, -1, -1):
        day = today - dt.timedelta(days=offset)
        counts = days.get(day)
        if counts is None or not (counts.messages or counts.lulls):
            lines.append(f"{day:%a %d %b}: none")
            continue
        lines.append(
            f"{day:%a %d %b}: {_plural(counts.messages, 'message')}, "
            f"{_plural(counts.characters, 'character')}, {_plural(counts.lulls, 'lull')}"
        )
    lines.append(
        "<i>Messages not addressed to me, counted and never kept: no text, no names. "
        f"A lull is {LULL_MIN_MESSAGES} or more of them followed by "
        f"{int(LULL_QUIET.total_seconds())} quiet seconds, and shows a few minutes "
        "after it ends. Nothing is counted while I am offline.</i>"
    )
    return lines


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Usage for this chat. Survives /reset, which only clears the conversation.

    The bot's owner also sees a week of counted group traffic: this group's in
    a group, every group's summed in a direct chat. Nobody else does, because
    it describes how much a group talks among itself.
    """
    message = update.effective_message
    if message is None:
        return

    bot_data = context.application.bot_data
    database = cast(Database, bot_data[DB_KEY])
    private = message.chat.type == ChatType.PRIVATE
    today = dt.datetime.now(tz=dt.UTC).date()
    # The Claude credit (Phase 17), shown only when something calls Claude.
    claude_on = isinstance(bot_data.get(chat_handler.CLAUDE_KEY), ClaudeClient)
    reset_day = int(bot_data.get(chat_handler.CREDIT_RESET_DAY_KEY) or 1)
    async with database.session() as db:
        summary = await usage.summarise(db, message.chat_id)
        spent = await usage.month_to_date_cost(db)
        credit_spent = (
            await usage.credit_spent_since(db, credit_cycle_start(reset_day)) if claude_on else 0.0
        )
        days = (
            await traffic.by_day(
                db,
                since=today - dt.timedelta(days=TRAFFIC_DAYS - 1),
                chat_id=None if private else message.chat_id,
            )
            if is_bot_owner(update, context)
            else None
        )

    if not summary.replies and days is None:
        await reply(message, NO_REPLIES)
        return

    if summary.replies:
        lines = [
            "<b>Usage for this chat</b>",
            "",
            f"Replies: {summary.replies:,}",
            f"Tokens in: {summary.prompt_tokens:,}",
            f"Tokens out: {summary.completion_tokens:,}",
            f"Total: {summary.total_tokens:,}",
        ]
        if summary.cache_rate is not None and summary.cache_since is not None:
            # Dated, because it covers only replies since cache reads were stored.
            lines.append(
                f"Tokens in from cache: {summary.cache_rate:.0%} "
                f"since {summary.cache_since:%Y-%m-%d}"
            )
        if summary.since:
            lines.append(f"Since: {summary.since:%Y-%m-%d}")

        lines += ["", "<b>Served by</b>"]
        lines += [
            f"<code>{escape(name)}</code>: {count:,} {'reply' if count == 1 else 'replies'}"
            for name, count in summary.models.items()
        ]
        lines += [
            "",
            "<i>Token counts for streamed replies are estimated, since a stream "
            "does not always report usage.</i>",
        ]
    else:
        # The owner, in a group the bot has never answered: its traffic is
        # still worth seeing, which is why this is not an early return.
        lines = [NO_REPLIES]

    if days is not None:
        lines += ["", *render_traffic(days, today, every_group=private)]

    if claude_on:
        lines += ["", *render_credit(bot_data, credit_spent, reset_day)]

    # The primary has been paid since 2026-08-26, so this section replaces the
    # line that used to claim nothing had been spent. Spend is global rather
    # than per chat because the budget is: one account, one card, one number.
    # Cash only since Phase 17: Claude spends the credit above.
    wall = Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0))
    heading = "OpenRouter this month" if claude_on else "This month"
    lines += ["", f"<b>{heading}, across every chat</b>"]
    if wall.enabled:
        lines.append(f"Spent: ${wall.spent:.2f} of ${wall.limit:.2f}")
        lines.append(
            f"Left: ${wall.remaining:.2f}. {wall.describe_reset()}"
            if not wall.reached
            else f"Budget spent, so replies come from free models. {wall.describe_reset()}"
        )
    else:
        lines.append(f"Spent: ${wall.spent:.2f}. No monthly budget is set.")
    if private and is_bot_owner(update, context):
        lines += render_unfunded(bot_data)
    await reply(message, "\n".join(lines), parse_mode=ParseMode.HTML)


def render_credit(bot_data: dict[str, Any], spent: float, reset_day: int) -> list[str]:
    """The Claude credit's lines in /stats: this cycle's spend, and the wall if it stands.

    Estimated, because the Claude API returns tokens and the bot prices them
    from a rate table (llm/claude.py), checked against the Console's own bill.
    The API refusing once the credit is gone is the real limit, not this.
    """
    amount = float(bot_data.get(chat_handler.CREDIT_USD_KEY) or 0.0)
    refresh = next_credit_refresh(reset_day)
    lines = ["<b>Claude credit this cycle, across every chat</b>"]
    if amount > 0:
        lines.append(f"Used: about ${spent:.2f} of ${amount:.2f}")
    else:
        lines.append(f"Used: about ${spent:.2f}")
    lines.append(f"Refreshes {refresh:%d %B}.")
    chain = bot_data.get(CHAIN_KEY)
    if isinstance(chain, ModelChain) and chain.credit.stands() and chain.credit.until:
        until = chain.credit.until.astimezone(dt.UTC)
        # Drawn in each reader's own zone (Phase 40b), UTC as the fallback.
        again = time_tag(until, f"{until:%d %B %H:%M} UTC", CREDIT_WALL_TIME_FORMAT)
        instead = ", so OpenRouter answers" if chain.has_backup else ""
        lines.append(f"Spent for now{instead}. Claude is tried again after {again}.")
    return lines


def render_unfunded(bot_data: dict[str, Any]) -> list[str]:
    """The owner's own line in /stats: what OpenRouter last refused to pay for, if anything.

    That it was refused and when it is tried again, never the balance, which
    belongs to the weekly summary and /report alone.
    """
    chain = bot_data.get(CHAIN_KEY)
    standing = chain.funds.standing() if isinstance(chain, ModelChain) else {}
    if not standing:
        return []
    until = max(standing.values()).astimezone(dt.UTC)
    again = time_tag(until, f"{until:%d %B %H:%M} UTC", CREDIT_WALL_TIME_FORMAT)
    models = ", ".join(f"<code>{escape(model)}</code>" for model in sorted(standing))
    return [f"Refused for lack of funds: {models}. Tried again after {again}."]


# /modellist callback data. Separate prefix from the /model keyboard's "pin:"
# so one CallbackQueryHandler pattern cannot claim the other's buttons.
LIST_PREFIX = "ml:"
PAGE_PREFIX = f"{LIST_PREFIX}page:"
ADOPT_PREFIX = f"{LIST_PREFIX}pin:"
LIST_AUTO_DATA = f"{LIST_PREFIX}{AUTO}"

# Models per page, at two to a row, so a page is six rows plus navigation.
# About the height eight single-column buttons took, and it gets the fifty
# down to five pages rather than seven.
PAGE_SIZE = 12

# Two columns. Measured against the live catalogue: full labels ran 24 to 51
# characters while a phone gives roughly 18 to 20 per button at two-up, so the
# price came off the button. It is still in the message body, same order.
COLUMNS = 2

CATALOGUE_DOWN = (
    "I could not read the model catalogue just now. Here is the configured chain instead."
)
NOT_ALLOWED_TO_SPEND = (
    "Only the bot's owner, or an admin of this group, can pin a model that costs money."
)


def _page_of(models: list[CatalogueModel], page: int) -> tuple[list[CatalogueModel], int]:
    """One page, and how many there are. Clamped, never an index error."""
    pages = max((len(models) + PAGE_SIZE - 1) // PAGE_SIZE, 1)
    page = max(0, min(page, pages - 1))
    return models[page * PAGE_SIZE : (page + 1) * PAGE_SIZE], pages


def short_label(model: CatalogueModel, page: list[CatalogueModel]) -> str:
    """The vendor prefix dropped, unless dropping it would create a twin.

    "deepseek/deepseek-v4-flash" and "deepseek-v4-flash" identify the model
    equally well to a reader, and the prefix is the part that eats the width
    at two columns. But two vendors can ship the same short name, and two
    identical buttons on one page are unusable even though the callback data
    behind them still differs, so those keep their full id.
    """
    short = model.id.split("/")[-1]
    twins = sum(1 for other in page if other.id.split("/")[-1] == short)
    return short if twins == 1 else model.id


def modellist_keyboard(
    models: list[CatalogueModel], page: int, pinned: str | None
) -> InlineKeyboardMarkup:
    """A page of catalogue models, two to a row, with the current pin marked."""
    shown, pages = _page_of(models, page)
    page = max(0, min(page, pages - 1))

    buttons = []
    for model in shown:
        data = f"{ADOPT_PREFIX}{model.id}"
        if len(data.encode()) > CALLBACK_DATA_LIMIT:
            log.warning("model_button_skipped", model=model.id, reason="callback data too long")
            continue
        mark = "\u2713 " if model.id == pinned else ""
        buttons.append(
            InlineKeyboardButton(f"{mark}{short_label(model, shown)}", callback_data=data)
        )

    rows = [buttons[i : i + COLUMNS] for i in range(0, len(buttons), COLUMNS)]

    if pages > 1:
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton("< Back", callback_data=f"{PAGE_PREFIX}{page - 1}"))
        nav.append(
            InlineKeyboardButton(f"{page + 1}/{pages}", callback_data=f"{PAGE_PREFIX}{page}")
        )
        if page < pages - 1:
            nav.append(InlineKeyboardButton("Next >", callback_data=f"{PAGE_PREFIX}{page + 1}"))
        rows.append(nav)

    # LIST_PREFIX, not PIN_PREFIX: with pin: this button matched the /model
    # handler's pattern, which cleared the pin and then redrew this message as
    # the chain view, so tapping Auto here silently changed which menu you
    # were looking at.
    rows.append([InlineKeyboardButton("Auto (chain order)", callback_data=LIST_AUTO_DATA)])
    return InlineKeyboardMarkup(rows)


def render_modellist(models: list[CatalogueModel], page: int, pinned: str | None) -> str:
    """The message body. Prices are per million tokens, as everyone quotes them."""
    shown, pages = _page_of(models, page)
    page = max(0, min(page, pages - 1))

    lines = [f"<b>Most capable, within the price limits</b>  (page {page + 1} of {pages})", ""]
    if pinned is not None and all(model.id != pinned for model in models):
        # Pinned by ID, or from /model. Either way nothing below is ticked,
        # which without this line reads as having no pin at all.
        lines += [f"Pinned here: <code>{escape(pinned)}</code>, which this list does not show.", ""]
    for model in shown:
        marks = []
        if model.id == pinned:
            marks.append("pinned here")
        if model.accepts_images:
            marks.append("images")
        suffix = f"  <i>({', '.join(marks)})</i>" if marks else ""
        lines.append(f"<code>{escape(model.id)}</code>  {escape(model.price_label())}{suffix}")

    lines.append("")
    lines.append(
        "Prices are per million tokens, input/output. The buttons below are in "
        "this order, named without the vendor prefix. Tapping one makes it lead "
        "this chat's chain; the configured free chain still catches a failure. "
        "Paid models are owner and admin only."
    )
    lines.append("")
    lines.append(
        "A model too new to have been ranked is not listed here. To pin one anyway, "
        "send /modellist followed by its ID, like /modellist vendor/model."
    )
    return "\n".join(lines)


async def _offerable_models(context: ContextTypes.DEFAULT_TYPE) -> list[CatalogueModel]:
    catalogue = cast(Catalogue, context.application.bot_data[CATALOGUE_KEY])
    return await catalogue.offerings()


async def owner_or_admin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Owner, or an admin of this group."""
    return await owner_or_role(update, context, ADMIN_ROLES)


def is_bot_owner(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Whether this person operates the bot (OWNER_USER_ID). Never true when unset."""
    user = update.effective_user
    owner_id = context.application.bot_data.get(OWNER_KEY)
    return user is not None and owner_id is not None and user.id == owner_id


async def owner_or_role(
    update: Update, context: ContextTypes.DEFAULT_TYPE, roles: frozenset[str]
) -> bool:
    """Owner, or someone holding one of `roles` in this group.

    Two different questions: Settings.is_owner asks whether this person
    operates the bot, RoleCache.role_for asks whether they run this room. A
    direct chat has no roles, so there only the owner qualifies.
    """
    user = update.effective_user
    chat = update.effective_chat
    if user is None or chat is None:
        return False
    if is_bot_owner(update, context):
        return True
    if chat.type == ChatType.PRIVATE:
        return False

    cache = context.application.bot_data.get(chat_handler.ROLES_KEY)
    if not isinstance(cache, RoleCache):
        return False
    role = await cache.role_for(context.bot, chat.id, user.id)
    return role in roles


async def modellist(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The most capable models this bot may offer, paged, tap to pin.

    `/modellist vendor/model` pins a model by its ID instead, for the ones
    this list cannot show. See `_pin_by_id`.
    """
    message = update.effective_message
    if message is None:
        return

    argument = " ".join(context.args or []).strip()
    if argument:
        await _pin_by_id(update, context, argument)
        return

    chain = cast(ModelChain, context.application.bot_data[CHAIN_KEY])
    database = cast(Database, context.application.bot_data[DB_KEY])

    try:
        models = await _offerable_models(context)
    except CatalogueUnavailable:
        # The command's job is to help someone choose, and the configured
        # chain is always a valid answer to that. Degrade, do not error.
        log.warning("modellist_catalogue_unavailable", chat_id=message.chat_id)
        async with database.session() as db:
            pinned = await chat_handler.current_pin(
                db, context.application.bot_data, message.chat_id, chain.chain
            )
        await reply(
            message,
            CATALOGUE_DOWN,
            reply_markup=pin_keyboard(
                chain.chain, pinned, chat_handler.claude_models(context.application.bot_data)
            ),
        )
        return

    async with database.session() as db:
        pinned = await chat_handler.current_pin(
            db, context.application.bot_data, message.chat_id, chain.chain
        )

    await reply(
        message,
        render_modellist(models, 0, pinned),
        parse_mode=ParseMode.HTML,
        reply_markup=modellist_keyboard(models, 0, pinned),
    )


async def on_modellist_action(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on /modellist: turn a page, or adopt a model from the catalogue."""
    query = update.callback_query
    chat = update.effective_chat
    if query is None or query.data is None or chat is None:
        return

    chain = cast(ModelChain, context.application.bot_data[CHAIN_KEY])
    database = cast(Database, context.application.bot_data[DB_KEY])

    page = 0
    if query.data == LIST_AUTO_DATA:
        database_ = cast(Database, context.application.bot_data[DB_KEY])
        async with database_.session() as db:
            await _apply_pin(db, chat.id, None, via="modellist")
            served = await usage.last_model(db, chat.id)
        await query.answer("Now on auto.")
        try:
            await query.edit_message_text(
                render_choice(chain, served, None),
                parse_mode=ParseMode.HTML,
                reply_markup=selection_keyboard(None),
            )
        except BadRequest as exc:
            if "not modified" not in str(exc).lower():
                raise
        return

    # Only now, because everything below needs the listing and choosing Auto
    # does not: going back to the configured chain must not depend on an
    # endpoint being up.
    try:
        models = await _offerable_models(context)
    except CatalogueUnavailable:
        await query.answer("The catalogue is unavailable right now.", show_alert=True)
        return

    adopted = False
    # Why a tapped model was not pinned, shown above the list that stays.
    notice: str | None = None
    if query.data.startswith(PAGE_PREFIX):
        raw = query.data.removeprefix(PAGE_PREFIX)
        page = int(raw) if raw.isdigit() else 0
        await query.answer()
    else:
        selected = query.data.removeprefix(ADOPT_PREFIX)
        chosen = next((m for m in models if m.id == selected), None)
        if chosen is None:
            # A keyboard from before the catalogue moved under it.
            log.info(
                "modellist_pin_rejected", chat_id=chat.id, model=selected, reason="not offered"
            )
            await query.answer("That model is no longer on offer.", show_alert=True)
        elif not chosen.is_free and not await owner_or_admin(update, context):
            log.info("modellist_pin_refused", chat_id=chat.id, model=selected, reason="not owner")
            await query.answer(NOT_ALLOWED_TO_SPEND, show_alert=True)
        else:
            failure = await _adopt(update, context, chosen)
            adopted = failure is None
            if failure is not None:
                notice = f"Not pinned <code>{escape(chosen.id)}</code>: {escape(failure)}."

    async with database.session() as db:
        served = await usage.last_model(db, chat.id)
        pinned = await chat_handler.current_pin(
            db, context.application.bot_data, chat.id, chain.chain
        )

    # Collapse only on a real choice. A rejected tap, a refused paid pin and a
    # failed smoke test all changed nothing, so the list stays: hiding it
    # would leave the user on a dead button with the same pin as before.
    body, markup = (
        (render_choice(chain, served, pinned), selection_keyboard(pinned))
        if adopted
        else (
            render_modellist(models, page, pinned),
            modellist_keyboard(models, page, pinned),
        )
    )
    if notice is not None:
        body = f"{notice}\n\n{body}"

    try:
        await query.edit_message_text(
            body,
            parse_mode=ParseMode.HTML,
            reply_markup=markup,
        )
    except BadRequest as exc:
        if "not modified" not in str(exc).lower():
            raise


async def _adopt(
    update: Update, context: ContextTypes.DEFAULT_TYPE, chosen: CatalogueModel
) -> str | None:
    """None if the model was pinned, otherwise why not, in a clause for the chat.

    The caller collapses the list on a real choice and keeps it otherwise: a
    model that failed its smoke test was not chosen, and hiding the list would
    strand the user on a dead button having changed nothing.

    The callback is answered once, here, before the smoke test, because the
    test can take seconds and the button spins until it is answered. Telegram
    accepts one answer per callback, so the reason for a failure cannot be a
    second answer: until 2026-09-22 it was, the second call failed, and the
    user got the generic apology instead. The caller puts it in the message.
    """
    query = update.callback_query
    chat = update.effective_chat
    if query is None or chat is None:
        return "this bot could not tell which chat the tap came from"

    await query.answer(f"Checking {chosen.id}...")
    return await _smoke_and_pin(context.application.bot_data, chat.id, chosen, via="modellist")


async def _smoke_and_pin(
    bot_data: dict[str, Any], chat_id: int, chosen: CatalogueModel, *, via: str
) -> str | None:
    """Pin `chosen` for this chat if it answers. None once pinned, else why not.

    Shared by a tap and a typed ID, so neither can skip the check: being
    listed, priced and inside the ceilings does not make a model callable.
    """
    client = cast(OpenRouterClient, bot_data[CLIENT_KEY])
    smoke = await smoke_test(client, chosen.id)
    failure = await _pin_if_answered(
        bot_data, chat_id, chosen.id, smoke, via=via, paid=not chosen.is_free
    )
    if failure is not None:
        return failure
    flex = bot_data.get(FLEX_KEY)
    catalogue = bot_data.get(CATALOGUE_KEY)
    if isinstance(flex, FlexRoutes) and isinstance(catalogue, Catalogue):
        # So its first reply can go flex, rather than an hour later.
        read_soon(catalogue, flex, chosen.id)
    return None


async def _smoke_and_pin_claude(
    bot_data: dict[str, Any], chat_id: int, entry: str, *, via: str
) -> str | None:
    """Pin a Claude model the chain does not list, if it answers. None once pinned, else why not."""
    client = bot_data.get(chat_handler.CLAUDE_KEY)
    if not isinstance(client, ClaudeClient):
        return "this bot has no Claude API key"
    smoke = await smoke_test_claude(client, entry)
    return await _pin_if_answered(bot_data, chat_id, entry, smoke, via=via, paid=True)


async def _pin_if_answered(
    bot_data: dict[str, Any], chat_id: int, model_id: str, smoke: Smoke, *, via: str, paid: bool
) -> str | None:
    """Record what the smoke test cost and store the pin, or say why not."""
    if smoke.failure is not None:
        log.info(
            "modellist_smoke_failed",
            chat_id=chat_id,
            model=model_id,
            reason=smoke.failure,
            via=via,
        )
        return smoke.failure

    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        if smoke.completion is not None:
            # Billed, so counted: the budget would otherwise never see it.
            await usage.record(
                db,
                chat_id=chat_id,
                model=smoke.completion.model or model_id,
                prompt_tokens=smoke.completion.prompt_tokens,
                completion_tokens=smoke.completion.completion_tokens,
                cost=smoke.completion.cost,
                cached_tokens=smoke.completion.cached_tokens,
                provider=smoke.completion.provider,
                streamed=False,
                kind=SMOKE,
            )
        await preferences.pin_model(db, chat_id, model_id)
    log.info("model_pinned", chat_id=chat_id, model=model_id, via=via, paid=paid)
    return None


CATALOGUE_DOWN_FOR_ID = (
    "I could not read the model catalogue just now, so I could not check that model. "
    "Nothing has changed. Try again in a minute."
)


async def _pin_by_id(update: Update, context: ContextTypes.DEFAULT_TYPE, argument: str) -> None:
    """`/modellist vendor/model`: pin a model by its ID, including ones the menu cannot show.

    The menu ranks by Artificial Analysis' intelligence index, and a model
    with no score sorts below every model with one, so a release too new to
    have been benchmarked is never among the fifty however capable it is.
    Nothing a tap would refuse gets in this way instead: the same gates, the
    same owner-or-admin rule for a paid model, and the same smoke test.
    """
    message = update.effective_message
    if message is None:
        return

    bot_data = context.application.bot_data
    chain = cast(ModelChain, bot_data[CHAIN_KEY])
    database = cast(Database, bot_data[DB_KEY])

    configured = next((m for m in chain.chain if m.casefold() == argument.casefold()), None)
    if configured is not None:
        # Already in the chain and covered by make probe, so this is /model's
        # choice made from here, with /model's rules: no gate, no smoke test,
        # and the owner or an admin for anything that spends. Until 2026-12-15
        # that last one was missing here, so anyone could pin a Claude entry.
        if await _spends(context, chain, configured) and not await owner_or_admin(update, context):
            log.info(
                "modellist_pin_refused",
                chat_id=message.chat_id,
                model=configured,
                reason="not owner",
            )
            await reply(message, NOT_ALLOWED_TO_SPEND)
            return
        async with database.session() as db:
            await _apply_pin(db, message.chat_id, configured, via="modellist_id")
        pinned: str | None = configured
    elif argument.casefold().startswith(CLAUDE_PREFIX):
        # Not OpenRouter's to look up: its own anthropic/ models have a slash.
        pinned = await _pin_claude_by_id(update, context, argument)
        if pinned is None:
            return
    else:
        pinned = await _pin_from_catalogue(update, context, argument)
        if pinned is None:
            return

    async with database.session() as db:
        served = await usage.last_model(db, message.chat_id)
    await reply(
        message,
        render_choice(chain, served, pinned),
        parse_mode=ParseMode.HTML,
        reply_markup=selection_keyboard(pinned),
    )


async def _pin_claude_by_id(
    update: Update, context: ContextTypes.DEFAULT_TYPE, argument: str
) -> str | None:
    """The chain entry for the Claude model once pinned, or None having said why not."""
    message = update.effective_message
    if message is None:
        return None
    chosen = named(chat_handler.claude_models(context.application.bot_data), argument)
    if chosen is None:
        log.info(
            "modellist_pin_rejected",
            chat_id=message.chat_id,
            model=argument[:100],
            reason="not a Claude model on offer",
            via="modellist_id",
        )
        await reply(message, "There is no Claude model by that name. /model lists them.")
        return None
    if not await owner_or_admin(update, context):
        log.info(
            "modellist_pin_refused",
            chat_id=message.chat_id,
            model=chosen.entry,
            reason="not owner",
        )
        await reply(message, NOT_ALLOWED_TO_SPEND)
        return None
    failure = await _typed_claude_pin(context, message.chat_id, chosen.entry, "modellist_id")
    if failure is not None:
        await reply(message, f"Not pinned: {failure}.")
        return None
    return chosen.entry


async def _pin_from_catalogue(
    update: Update, context: ContextTypes.DEFAULT_TYPE, argument: str
) -> str | None:
    """The catalogue's ID for the model once pinned, or None having said why not."""
    message = update.effective_message
    if message is None:
        return None
    chat_id = message.chat_id
    catalogue = cast(Catalogue, context.application.bot_data[CATALOGUE_KEY])

    try:
        found = await catalogue.lookup(argument)
    except CatalogueUnavailable:
        log.warning("modellist_catalogue_unavailable", chat_id=chat_id, via="modellist_id")
        await reply(message, CATALOGUE_DOWN_FOR_ID)
        return None

    chosen = found.model
    if chosen is None:
        # Logged with what was typed, so a pin that did not happen can be told
        # apart from one nobody asked for, and the model named afterwards.
        log.info(
            "modellist_pin_rejected",
            chat_id=chat_id,
            model=argument[:100],
            reason=found.refused or "not listed",
            via="modellist_id",
        )
        shown = f"<code>{escape(argument)}</code>"
        await reply(
            message,
            f"{shown} cannot be pinned here: {escape(found.refused)}."
            if found.refused is not None
            else f"The catalogue lists no model called {shown}. Check the ID: it looks like "
            "vendor/model, the way /modellist prints them.",
            parse_mode=ParseMode.HTML,
        )
        return None

    if not chosen.is_free and not await owner_or_admin(update, context):
        log.info("modellist_pin_refused", chat_id=chat_id, model=chosen.id, reason="not owner")
        await reply(message, NOT_ALLOWED_TO_SPEND)
        return None

    # A smoke test is a real completion, a few seconds on a good day and up to
    # the client timeout on a bad one, with no button spinner to show for it.
    async with TypingIndicator(
        lambda: context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    ):
        failure = await _smoke_and_pin(
            context.application.bot_data, chat_id, chosen, via="modellist_id"
        )
    if failure is not None:
        await reply(message, f"Not pinned: {failure}.")
        return None
    return chosen.id


# /search callback data. Each button carries the state it sets, never "toggle":
# a keyboard sent before someone else changed the setting would otherwise flip
# it back, and in a group two people tapping the same button would cancel out.
SEARCH_PREFIX = "search:"
SEARCH_ON = "on"
SEARCH_OFF = "off"

SEARCH_ON_WORDS = frozenset({"on", "enable", "yes"})
SEARCH_OFF_WORDS = frozenset({"off", "disable", "no"})

SEARCH_UNAVAILABLE = (
    "Web search is switched off for the whole bot, so there is nothing to change here."
)
# "/search cats" is a reasonable thing to try, so it gets an explanation rather
# than being read as a setting or ignored.
SEARCH_USAGE = (
    "/search only turns web search on or off for this chat: send /search on or "
    "/search off. To look something up, just ask, and the model searches when "
    "a question needs it."
)


def render_search(enabled: bool, wall: Wall) -> str:
    """The /search message body: this chat's setting, and what it means."""
    if enabled:
        lines = [
            "<b>Web search: on</b>",
            "",
            "The model looks things up when a question needs it, and a searched "
            "reply names its sources. A search adds a little to what "
            "the reply costs.",
        ]
        if wall.reached:
            # On, but not in force. "On" alone would be true and misleading.
            lines += [
                "",
                f"This month's budget is spent, so nothing searches for now. "
                f"{wall.describe_reset()}",
            ]
    else:
        lines = [
            "<b>Web search: off</b>",
            "",
            "Replies in this chat come from what the model already knows, so "
            "anything recent may be out of date.",
        ]
    lines += ["", "This is set per chat, for everyone in it."]
    return "\n".join(lines)


def search_keyboard(enabled: bool) -> InlineKeyboardMarkup:
    """One button, offering the opposite of what is in force."""
    label, state = ("Turn search off", SEARCH_OFF) if enabled else ("Turn search on", SEARCH_ON)
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton(label, callback_data=f"{SEARCH_PREFIX}{state}")]]
    )


async def _apply_search(db: AsyncSession, chat_id: int, enabled: bool, *, via: str) -> None:
    await preferences.set_search(db, chat_id, enabled)
    log.info("web_search_toggled", chat_id=chat_id, enabled=enabled, via=via)


async def search(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show whether this chat searches the web, with a button to change it.

    `/search on` and `/search off` set it without the button. Open to anyone
    allowlisted, like a free pin or Auto: on is what the operator configured,
    and the monthly budget, not this command, is what bounds the spend.
    """
    message = update.effective_message
    if message is None:
        return

    bot_data = context.application.bot_data
    if not isinstance(bot_data.get(SEARCH_KEY), WebSearch):
        # LLM_WEB_SEARCH is off. A chat can narrow that setting, never widen it.
        await reply(message, SEARCH_UNAVAILABLE)
        return
    database = cast(Database, bot_data[DB_KEY])

    argument = " ".join(context.args or []).strip().lower()
    if argument:
        if argument not in SEARCH_ON_WORDS | SEARCH_OFF_WORDS:
            await reply(message, SEARCH_USAGE)
            return
        async with database.session() as db:
            await _apply_search(db, message.chat_id, argument in SEARCH_ON_WORDS, via="command")

    async with database.session() as db:
        enabled = await preferences.search_enabled(db, message.chat_id)
        spent = await usage.month_to_date_cost(db)

    wall = Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0))
    await reply(
        message,
        render_search(enabled, wall),
        parse_mode=ParseMode.HTML,
        reply_markup=search_keyboard(enabled),
    )


async def on_search_toggled(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on the /search button. Stores the state the button names.

    One edit per tap, outside the streaming pacing rule for the same reason as
    the /model keyboard: a person pressing a button is not a stream arriving.
    """
    query = update.callback_query
    chat = update.effective_chat
    if query is None or query.data is None or chat is None:
        return

    bot_data = context.application.bot_data
    if not isinstance(bot_data.get(SEARCH_KEY), WebSearch):
        # A button from before LLM_WEB_SEARCH was turned off.
        await query.answer(SEARCH_UNAVAILABLE, show_alert=True)
        return

    wanted = query.data.removeprefix(SEARCH_PREFIX)
    if wanted not in (SEARCH_ON, SEARCH_OFF):
        # Answered so no spinner is left turning, and logged so an ignored tap
        # does not read like one that never arrived.
        log.info("web_search_toggle_rejected", chat_id=chat.id, data=query.data)
        await query.answer()
        return

    enabled = wanted == SEARCH_ON
    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        await _apply_search(db, chat.id, enabled, via="button")
        spent = await usage.month_to_date_cost(db)
    await query.answer("Web search is on here." if enabled else "Web search is off here.")

    wall = Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0))
    try:
        await query.edit_message_text(
            render_search(enabled, wall),
            parse_mode=ParseMode.HTML,
            reply_markup=search_keyboard(enabled),
        )
    except BadRequest as exc:
        # A stale button naming the state already in force redraws an identical
        # message, which Telegram rejects. The callback is already answered.
        if "not modified" not in str(exc).lower():
            raise


# /persona callback data carries the preset's key, never a position, for the
# same reason the /model keyboard carries a model ID: a stale keyboard pointing
# at a position would silently choose whatever now sits there.
PERSONA_PREFIX = "persona:"
DEFAULT_PERSONA = "default"
DEFAULT_PERSONA_WORDS = frozenset({"default", "normal", "off", "none", "auto", "reset"})


@dataclass(frozen=True)
class VoiceChoice:
    """What a typed /persona argument resolved to.

    `key` None with `error` None means the default voice. `written` is set
    when the argument describes the chat's own voice rather than naming one:
    empty for a bare "custom", which switches back to a voice already written.
    Check `error` first.
    """

    key: str | None = None
    error: str | None = None
    written: str | None = None


CUSTOM_WORD = "custom"
_COMMAND = re.compile(r"\S+\s*(.*)", re.DOTALL)
_CUSTOM = re.compile(rf"{CUSTOM_WORD}(?:\s+(.*))?", re.DOTALL | re.IGNORECASE)
NO_CUSTOM_YET = "No custom voice here yet. Describe one with /persona and how it should talk."


def command_argument(text: str) -> str:
    """Everything after the command, as typed.

    The raw message rather than the split arguments, so the line breaks in a
    described voice survive, and "/persona@botname" in a group reads the same.
    """
    after = _COMMAND.match(text.strip())
    return after.group(1).strip() if after else ""


def resolve_persona(argument: str) -> VoiceChoice:
    """A preset, the default, or the chat's own voice, from what followed /persona.

    A key matches exactly and a label matches on any fragment, case
    insensitively, as long as exactly one preset matches. A fragment of more
    than one is asked about rather than guessed. Anything else describes the
    chat's own voice, with or without "custom" in front: until 2026-09-23 it
    was refused as "no persona called that", and the owner's first try at a
    voice of their own failed that way.
    """
    text = argument.strip()
    explicit = _CUSTOM.fullmatch(text)
    if explicit is not None:
        return VoiceChoice(key=CUSTOM_KEY, written=explicit.group(1) or "")
    wanted = text.casefold()
    if wanted in DEFAULT_PERSONA_WORDS:
        return VoiceChoice()
    matches = [p for p in PERSONAS if wanted == p.key or wanted in p.label.casefold()]
    if len(matches) == 1:
        return VoiceChoice(key=matches[0].key)
    if matches:
        names = ", ".join(p.key for p in PERSONAS)
        return VoiceChoice(
            error=f"That matches more than one persona. Try {names}, default, "
            "or describe a voice of your own in a few words."
        )
    return VoiceChoice(key=CUSTOM_KEY, written=text)


def render_persona(current: str | None, written: str | None = None) -> str:
    """The /persona message body: every voice, with the chat's marked.

    On the chat's own voice, just that voice: every preset's description is
    for choosing one, and the owner found the list a wall of text under a
    voice already chosen (2026-09-23). The buttons still switch.

    A voice written here is shown whole, escaped: it is what anyone in the
    chat put into the prompt, and everyone here should be able to read it.
    """
    if current == CUSTOM_KEY and written:
        return "\n".join(
            [
                f"<b>Persona: {escape(CUSTOM_LABEL)}</b>",
                "",
                escape(written),
                "",
                "Send /persona and a new description to change it, or tap to switch.",
            ]
        )
    lines = ["<b>Persona</b>", ""]
    options = [
        (None, DEFAULT_LABEL, DEFAULT_SUMMARY),
        *((p.key, p.label, p.summary) for p in PERSONAS),
    ]
    if written:
        options.append((CUSTOM_KEY, CUSTOM_LABEL, written))
    for key, label, summary in options:
        mark = "✓ " if key == current else ""
        lines.append(f"{mark}<b>{escape(label)}</b>: {escape(summary)}")
    lines += [
        "",
        "Tap to change how the bot talks in this chat. It applies to everyone here. "
        "Asked in a message to act like something else, the bot plays along lightly "
        "for that reply and keeps to this voice.",
        "",
        "Or describe your own: /persona and how it should talk, like /persona talk like a pirate.",
    ]
    return "\n".join(lines)


def render_confirmation(current: str | None, written: str | None = None) -> str:
    """What a typed /persona says back: the voice now in force, and nothing else."""
    if current == CUSTOM_KEY and written:
        label, about = CUSTOM_LABEL, written
    else:
        chosen = find_persona(current)
        label, about = (
            (chosen.label, chosen.summary) if chosen else (DEFAULT_LABEL, DEFAULT_SUMMARY)
        )
    return "\n".join(
        [
            f"<b>Persona: {escape(label)}</b>",
            "",
            escape(about),
            "",
            "Send /persona to see every voice.",
        ]
    )


def persona_keyboard(current: str | None, *, written: bool = False) -> InlineKeyboardMarkup:
    """One button per voice plus Default, two to a row, the chat's ticked.

    Custom only when a voice has been written here to switch back to.
    """
    options = [(DEFAULT_PERSONA, DEFAULT_LABEL), *((p.key, p.label) for p in PERSONAS)]
    if written:
        options.append((CUSTOM_KEY, CUSTOM_LABEL))
    buttons = []
    for key, label in options:
        chosen = current is None if key == DEFAULT_PERSONA else key == current
        mark = "✓ " if chosen else ""
        buttons.append(
            InlineKeyboardButton(f"{mark}{label}", callback_data=f"{PERSONA_PREFIX}{key}")
        )
    return InlineKeyboardMarkup([buttons[i : i + COLUMNS] for i in range(0, len(buttons), COLUMNS)])


async def _apply_persona(db: AsyncSession, chat_id: int, key: str | None, *, via: str) -> None:
    await preferences.set_persona(db, chat_id, key)
    log.info("persona_set", chat_id=chat_id, persona=key, via=via)


async def persona(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show this chat's voice with buttons to change it.

    `/persona roast` and `/persona default` set it without the buttons. Open to
    anyone allowlisted, like a free pin: it changes how the bot talks, not what
    it spends.
    """
    message = update.effective_message
    if message is None:
        return

    database = cast(Database, context.application.bot_data[DB_KEY])
    argument = command_argument(message.text or "")
    if argument:
        choice = resolve_persona(argument)
        if choice.error is not None:
            # Logged, so a refusal does not read in the log like a command
            # that never arrived.
            log.info("persona_rejected", chat_id=message.chat_id, reason="ambiguous")
            await reply(message, choice.error)
            return
        if choice.written is not None:
            if not await _apply_written(database, message, choice.written):
                return
        else:
            async with database.session() as db:
                await _apply_persona(db, message.chat_id, choice.key, via="command")

    async with database.session() as db:
        current = await preferences.effective_persona(
            db, message.chat_id, VOICE_KEYS, custom_key=CUSTOM_KEY
        )
        stored = await preferences.custom_voice(db, message.chat_id)

    if argument:
        # Set by typing: a confirmation, no buttons. The owner found the
        # keyboard clutter under a voice just chosen (2026-09-23); a bare
        # /persona is where the list and the buttons are.
        await reply(message, render_confirmation(current, stored), parse_mode=ParseMode.HTML)
        return
    await reply(
        message,
        render_persona(current, stored),
        parse_mode=ParseMode.HTML,
        reply_markup=persona_keyboard(current, written=bool(stored)),
    )


async def _apply_written(database: Database, message: Message, written: str) -> bool:
    """Set a written voice, or switch back to one. False when refused, having said why.

    Open to anyone allowlisted, the owner's choice on 2026-09-23, like the
    presets. Logged by length, never the text.
    """
    text = clean_custom(written)
    async with database.session() as db:
        if not text:
            if not await preferences.custom_voice(db, message.chat_id):
                log.info("persona_rejected", chat_id=message.chat_id, reason="nothing written")
                await reply(message, CUSTOM_USAGE)
                return False
            await _apply_persona(db, message.chat_id, CUSTOM_KEY, via="command")
            return True
        refusal = custom_refusal(text)
        if refusal is not None:
            log.info(
                "persona_rejected", chat_id=message.chat_id, reason="too long", chars=len(text)
            )
            await reply(message, refusal)
            return False
        await preferences.set_custom_voice(db, message.chat_id, CUSTOM_KEY, text)
    log.info(
        "persona_set", chat_id=message.chat_id, persona=CUSTOM_KEY, via="written", chars=len(text)
    )
    return True


async def on_persona_selected(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on the /persona keyboard. Stores the voice and moves the tick.

    The list stays rather than collapsing as /model's does: trying the voices
    out is the point, and a dead end after each tap would get in the way.
    """
    query = update.callback_query
    chat = update.effective_chat
    if query is None or query.data is None or chat is None:
        return

    database = cast(Database, context.application.bot_data[DB_KEY])
    selected = query.data.removeprefix(PERSONA_PREFIX)
    key = None if selected == DEFAULT_PERSONA else selected

    async with database.session() as db:
        stored = await preferences.custom_voice(db, chat.id)

    if key is not None and key not in VOICE_KEYS:
        # A keyboard from before a preset was renamed or removed.
        log.info("persona_rejected", chat_id=chat.id, persona=selected, reason="not defined")
        await query.answer(
            "That persona no longer exists. Showing the current list.", show_alert=True
        )
    elif key == CUSTOM_KEY and not stored:
        await query.answer(NO_CUSTOM_YET, show_alert=True)
    else:
        async with database.session() as db:
            await _apply_persona(db, chat.id, key, via="button")
        chosen = find_persona(key)
        label = CUSTOM_LABEL if key == CUSTOM_KEY else chosen.label if chosen else DEFAULT_LABEL
        await query.answer(f"Now talking as {label}.")

    async with database.session() as db:
        current = await preferences.effective_persona(
            db, chat.id, VOICE_KEYS, custom_key=CUSTOM_KEY
        )

    try:
        await query.edit_message_text(
            render_persona(current, stored),
            parse_mode=ParseMode.HTML,
            reply_markup=persona_keyboard(current, written=bool(stored)),
        )
    except BadRequest as exc:
        # Tapping the voice already in force redraws an identical message.
        if "not modified" not in str(exc).lower():
            raise
