"""/persona: how the bot talks in a chat. Thin by rule: parse, delegate, format, reply.

A preset, a voice described in the command, or a whole character saved from a
text file (Phase 52, PROJECT_PLAN.md 5.40). What each may be is chat/persona.py,
the saved ones' rows db/personas.py.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy.ext.asyncio import AsyncSession
from telegram import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    Update,
)
from telegram.constants import ChatAction, ChatType, KeyboardButtonStyle, ParseMode
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from gptbot.chat.persona import (
    CARD_MAX_TOKENS,
    CUSTOM_KEY,
    CUSTOM_LABEL,
    CUSTOM_USAGE,
    DEFAULT_LABEL,
    DEFAULT_SUMMARY,
    MAX_CHARACTER_CHARS,
    MAX_NAME_CHARS,
    MAX_SAVED,
    PERSONAS,
    SAVED_LOG,
    VOICE_KEYS,
    card_request,
    clean_card,
    clean_character,
    clean_custom,
    clean_name,
    custom_refusal,
    name_from_file,
    plain_card,
    saved_id,
    saved_key,
)
from gptbot.chat.persona import find as find_persona
from gptbot.core.attachments import Attachment, Kind
from gptbot.core.formatting import escape
from gptbot.core.identity import CHAT_OWNER_ROLES
from gptbot.core.reply import reply, reply_document
from gptbot.core.typing_indicator import TypingIndicator
from gptbot.db import personas as kept_rows
from gptbot.db import preferences, usage
from gptbot.db.models import PERSONA, SavedPersona
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers.chat import BUDGET_USD_KEY, CHAIN_KEY, DB_KEY
from gptbot.handlers.chime import CHECK_CHAIN_KEY
from gptbot.handlers.commands import owner_or_role
from gptbot.llm.chain import ModelChain
from gptbot.llm.errors import LLMError
from gptbot.llm.search import textual_search
from gptbot.llm.spend import Wall
from gptbot.log import get_logger

log = get_logger(__name__)

# Buttons to a row.
COLUMNS = 2
# How much of a description the list of voices shows. The one in force is
# shown at its full length.
LISTED_CHARS = 150

# /persona callback data carries the preset's key, never a position, for the
# same reason the /model keyboard carries a model ID: a stale keyboard pointing
# at a position would silently choose whatever now sits there. A saved
# character's is its row ID, which is never given out twice.
PERSONA_PREFIX = "persona:"
TEXT_ACTION = "text:"
DELETE_ACTION = "del:"
DEFAULT_PERSONA = "default"
DEFAULT_PERSONA_WORDS = frozenset({"default", "normal", "off", "none", "auto", "reset"})

# The command opening a file's caption, and the bot it names, if it names one.
CAPTION = re.compile(r"^/persona(?:@(\w+))?(?=\s|$)", re.IGNORECASE)

NOT_TEXT = "I can only take a persona from a text file, like a .txt or .md."
NEEDS_NAME = (
    "Give it a name of its own: /persona and the name, as the file's caption or in a reply to it."
)
NAME_IN_USE = "{name} already means something to /persona. Pick another name for it."
NAME_TOO_LONG = f"That name is {{length}} characters. Keep it to {MAX_NAME_CHARS}."
NOT_YOURS_TO_REPLACE = (
    "There is already a persona called {name} here, and only whoever saved it, or an owner, "
    "can replace it. Pick another name."
)
FULL = f"This chat already has {MAX_SAVED} saved personas. Delete one under /persona first."
FILE_TOO_LONG = (
    f"That file is too long{{length}}. Keep a persona to {MAX_CHARACTER_CHARS:,} characters: it "
    "is sent with every message."
)
NOTHING_IN_IT = "There is nothing in that file to make a persona of."
OPTED_OUT = "Whoever posted that file has opted out of being kept here, so I can't save it."
GONE = "That persona no longer exists. Showing the current list."
NOT_YOURS = "Only whoever saved it, or an owner, can delete it."
TOO_OLD = "That message is too old. Send /persona again."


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

# What /persona already reads as something else, so no saved character may take it.
_RESERVED = DEFAULT_PERSONA_WORDS | {
    CUSTOM_WORD,
    *(word.casefold() for p in PERSONAS for word in (p.key, p.label)),
}


def command_argument(text: str) -> str:
    """Everything after the command, as typed.

    The raw message rather than the split arguments, so the line breaks in a
    described voice survive, and "/persona@botname" in a group reads the same.
    """
    after = _COMMAND.match(text.strip())
    return after.group(1).strip() if after else ""


def resolve_persona(argument: str, saved: Sequence[SavedPersona] = ()) -> VoiceChoice:
    """A preset, a saved character, the default, or the chat's own voice.

    Read from what followed /persona. A key or a saved name matches exactly,
    and a label or a name matches on any fragment, case insensitively, as long
    as exactly one does. A fragment of more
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
    for kept in saved:
        if wanted == kept.name.casefold():
            return VoiceChoice(key=saved_key(kept.id))
    matches = [p.key for p in PERSONAS if wanted == p.key or wanted in p.label.casefold()]
    matches += [saved_key(kept.id) for kept in saved if wanted in kept.name.casefold()]
    if len(matches) == 1:
        return VoiceChoice(key=matches[0])
    if matches:
        names = ", ".join([*(p.key for p in PERSONAS), *(kept.name for kept in saved)])
        return VoiceChoice(
            error=f"That matches more than one persona. Try {names}, default, "
            "or describe a voice of your own in a few words."
        )
    return VoiceChoice(key=CUSTOM_KEY, written=text)


def _listed(text: str) -> str:
    """A description at the length the list of voices has room for."""
    line = " ".join(text.split())
    return line if len(line) <= LISTED_CHARS else f"{line[: LISTED_CHARS - 3].rstrip()}..."


def render_persona(
    current: str | None, written: str | None = None, saved: Sequence[SavedPersona] = ()
) -> str:
    """The /persona message body: every voice, with the chat's marked.

    On the chat's own voice, just that voice: every preset's description is
    for choosing one, and the owner found the list a wall of text under a
    voice already chosen (2026-09-23). The buttons still switch.

    A voice written here is shown whole, escaped: it is what anyone in the
    chat put into the prompt, and everyone here should be able to read it. A
    saved character is past what one message holds, so its card is shown and
    the Full text button sends the rest.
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
    playing = _in_force(current, saved)
    if playing is not None:
        return "\n".join(
            [
                f"<b>Persona: {escape(playing.name)}</b>",
                "",
                escape(playing.card),
                "",
                "Tap Full text to read all of it, or another name to switch.",
            ]
        )
    lines = ["<b>Persona</b>", ""]
    options = [
        (None, DEFAULT_LABEL, DEFAULT_SUMMARY),
        *((p.key, p.label, p.summary) for p in PERSONAS),
    ]
    if written:
        options.append((CUSTOM_KEY, CUSTOM_LABEL, _listed(written)))
    options += [(saved_key(kept.id), kept.name, _listed(kept.card)) for kept in saved]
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
        "",
        "For a whole character, put it in a .txt or .md file and send it with /persona and a "
        "name as the caption, or reply to the file with that.",
    ]
    return "\n".join(lines)


def _in_force(current: str | None, saved: Sequence[SavedPersona]) -> SavedPersona | None:
    """The saved character the chat is on, or None when it is on something else."""
    return next((kept for kept in saved if saved_key(kept.id) == current), None)


def render_confirmation(
    current: str | None,
    written: str | None = None,
    saved: Sequence[SavedPersona] = (),
    *,
    closing: str = "Send /persona to see every voice.",
) -> str:
    """What a typed /persona says back: the voice now in force, and nothing else."""
    playing = _in_force(current, saved)
    if playing is not None:
        label, about = playing.name, playing.card
    elif current == CUSTOM_KEY and written:
        label, about = CUSTOM_LABEL, written
    else:
        chosen = find_persona(current)
        label, about = (
            (chosen.label, chosen.summary) if chosen else (DEFAULT_LABEL, DEFAULT_SUMMARY)
        )
    return "\n".join([f"<b>Persona: {escape(label)}</b>", "", escape(about), "", closing])


def persona_keyboard(
    current: str | None, *, written: bool = False, saved: Sequence[SavedPersona] = ()
) -> InlineKeyboardMarkup:
    """One button per voice plus Default, two to a row, the chat's ticked.

    Custom only when a voice has been written here to switch back to. On a
    saved character, a last row to read all of it or delete it.
    """
    options = [(DEFAULT_PERSONA, DEFAULT_LABEL), *((p.key, p.label) for p in PERSONAS)]
    if written:
        options.append((CUSTOM_KEY, CUSTOM_LABEL))
    options += [(saved_key(kept.id), kept.name) for kept in saved]
    buttons = []
    for key, label in options:
        chosen = current is None if key == DEFAULT_PERSONA else key == current
        mark = "✓ " if chosen else ""
        buttons.append(
            InlineKeyboardButton(f"{mark}{label}", callback_data=f"{PERSONA_PREFIX}{key}")
        )
    rows = [buttons[i : i + COLUMNS] for i in range(0, len(buttons), COLUMNS)]
    if _in_force(current, saved) is not None:
        rows.append(
            [
                InlineKeyboardButton(
                    "Full text", callback_data=f"{PERSONA_PREFIX}{TEXT_ACTION}{current}"
                ),
                InlineKeyboardButton(
                    "Delete",
                    callback_data=f"{PERSONA_PREFIX}{DELETE_ACTION}{current}",
                    style=KeyboardButtonStyle.DANGER,
                ),
            ]
        )
    return InlineKeyboardMarkup(rows)


@dataclass(frozen=True)
class _Voices:
    """What a chat can talk in, and what it does."""

    current: str | None
    written: str | None
    saved: list[SavedPersona]

    def keyboard(self) -> InlineKeyboardMarkup:
        return persona_keyboard(self.current, written=bool(self.written), saved=self.saved)

    def render(self) -> str:
        return render_persona(self.current, self.written, self.saved)


async def _voices(db: AsyncSession, chat_id: int) -> _Voices:
    saved = await kept_rows.for_chat(db, chat_id)
    known = VOICE_KEYS | {saved_key(kept.id) for kept in saved}
    current = await preferences.effective_persona(db, chat_id, known, custom_key=CUSTOM_KEY)
    return _Voices(current, await preferences.custom_voice(db, chat_id), saved)


async def _apply_persona(db: AsyncSession, chat_id: int, key: str | None, *, via: str) -> None:
    await preferences.set_persona(db, chat_id, key)
    log.info(
        "persona_set",
        chat_id=chat_id,
        persona=key if saved_id(key) is None else SAVED_LOG,
        via=via,
    )


async def from_caption(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A file sent with /persona as its caption, unless it names another bot."""
    message = update.effective_message
    if message is None:
        return
    named = CAPTION.match(message.caption or "")
    other = named.group(1) if named is not None else None
    if other is not None and other.lower() != (context.bot.username or "").lower():
        await chat_handler.respond(update, context)
        return
    await persona(update, context)


async def persona(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show this chat's voice with buttons to change it.

    `/persona roast` and `/persona default` set it without the buttons, and a
    file on the message or on the one it replies to is saved as a character.
    Open to anyone allowlisted, like a free pin: it changes how the bot talks,
    and a character adds a fraction of a cent to a reply.
    """
    message = update.effective_message
    if message is None:
        return

    database = cast(Database, context.application.bot_data[DB_KEY])
    argument = command_argument(message.text or message.caption or "")
    holding = _file_for(message, argument)
    if holding is not None:
        await _save_file(update, context, message, *holding, argument)
        return
    if argument:
        async with database.session() as db:
            saved = await kept_rows.for_chat(db, message.chat_id)
        choice = resolve_persona(argument, saved)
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
        voices = await _voices(db, message.chat_id)

    if argument:
        # Set by typing: a confirmation, no buttons. The owner found the
        # keyboard clutter under a voice just chosen (2026-09-23); a bare
        # /persona is where the list and the buttons are.
        await reply(
            message,
            render_confirmation(voices.current, voices.written, voices.saved),
            parse_mode=ParseMode.HTML,
        )
        return
    await reply(message, voices.render(), parse_mode=ParseMode.HTML, reply_markup=voices.keyboard())


def _file_for(message: Message, argument: str) -> tuple[Message, Attachment] | None:
    """The file a /persona is about, and the message holding it, if there is one.

    The message's own, whatever it is, or a document it replies to. A reply may
    have nothing to do with what it answers, so a preset's name still switches,
    and /persona alone still lists unless the file is one it could save.
    """
    own = chat_handler.detect_attachment(message)
    if own is not None:
        return message, own
    replied = chat_handler.replied_file(message)
    if replied is None or replied[1].kind is Kind.IMAGE:
        return None
    if argument.casefold() in _RESERVED or (not argument and replied[1].kind is not Kind.TEXT):
        return None
    return replied


async def _refuse(message: Message, reason: str, say: str) -> None:
    log.info("persona_rejected", chat_id=message.chat_id, reason=reason)
    await reply(message, say)


async def _may_change(
    update: Update, context: ContextTypes.DEFAULT_TYPE, kept: SavedPersona
) -> bool:
    """Whether this person may replace or delete a character: theirs, or they are an owner.

    In a direct chat, whoever is in it.
    """
    user, chat = update.effective_user, update.effective_chat
    if user is not None and user.id == kept.user_id:
        return True
    if chat is not None and chat.type == ChatType.PRIVATE:
        return True
    return await owner_or_role(update, context, CHAT_OWNER_ROLES)


async def _save_file(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    message: Message,
    holder: Message,
    attachment: Attachment,
    asked: str,
) -> None:
    """Save a text file as a character and put it in force, or say why not.

    Logged by length, never the name or the text: both are what someone wrote.
    """
    bot_data = context.application.bot_data
    chat_id = message.chat_id
    if attachment.kind is not Kind.TEXT:
        await _refuse(message, "not a text file", NOT_TEXT)
        return
    if holder.from_user != message.from_user and await chat_handler._opted_out(
        bot_data, chat_id, holder.from_user
    ):
        await _refuse(message, "opted out", OPTED_OUT)
        return
    name = clean_name(asked) or name_from_file(attachment.filename)
    if not name:
        await _refuse(message, "no name", NEEDS_NAME)
        return
    if name.casefold() in _RESERVED:
        say = NAME_IN_USE.format(name=name) if asked else NEEDS_NAME
        await _refuse(message, "name in use", say)
        return
    if len(name) > MAX_NAME_CHARS:
        await _refuse(message, "name too long", NAME_TOO_LONG.format(length=len(name)))
        return

    database = cast(Database, bot_data[DB_KEY])
    async with database.session() as db:
        saved = await kept_rows.for_chat(db, chat_id)
    over = next((kept for kept in saved if kept.name.casefold() == name.casefold()), None)
    if over is not None and not await _may_change(update, context, over):
        await _refuse(message, "not theirs", NOT_YOURS_TO_REPLACE.format(name=over.name))
        return
    if over is None and len(saved) >= MAX_SAVED:
        await _refuse(message, "full", FULL)
        return
    # Four bytes is the most a character takes, so past this it cannot fit.
    if (attachment.size or 0) > MAX_CHARACTER_CHARS * 4:
        await _refuse(message, "too long", FILE_TOO_LONG.format(length=""))
        return
    # Summing it up is a completion, so it counts against the same limit.
    if await chat_handler.throttled(message, bot_data):
        return

    bot = context.bot
    async with TypingIndicator(
        lambda: bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    ):
        read = await chat_handler._read_attachment(holder, attachment)
        if read.error is not None:
            await _refuse(message, "unreadable", f"{read.error[0].upper()}{read.error[1:]}.")
            return
        text = clean_character(read.text or "")
        if not text:
            await _refuse(message, "empty", NOTHING_IN_IT)
            return
        if read.truncated or len(text) > MAX_CHARACTER_CHARS:
            length = "" if read.truncated else f", at {len(text):,} characters"
            await _refuse(message, "too long", FILE_TOO_LONG.format(length=length))
            return
        card = await _card(bot_data, database, chat_id, text)

    sender = message.from_user
    async with database.session() as db:
        kept = await kept_rows.save(
            db,
            chat_id=chat_id,
            user_id=sender.id if sender is not None and not sender.is_bot else None,
            name=name,
            card=card or plain_card(text),
            text=text,
            over=await kept_rows.by_key(db, chat_id, saved_key(over.id)) if over else None,
        )
        await preferences.set_persona(db, chat_id, saved_key(kept.id))
    log.info(
        "persona_set",
        chat_id=chat_id,
        persona=SAVED_LOG,
        via="file",
        chars=len(text),
        summed_up=card is not None,
        replaced=over is not None,
    )
    await reply(
        message,
        render_confirmation(
            saved_key(kept.id),
            saved=[kept],
            closing="Saved, and how the bot talks here from now on. /persona shows all of it, "
            "switches or deletes it.",
        ),
        parse_mode=ParseMode.HTML,
    )


async def _card(
    bot_data: dict[str, Any], database: Database, chat_id: int, text: str
) -> str | None:
    """A character in a few lines, or None when no model could write them.

    On the chime check's chain when one is configured, else the configured
    primary alone, like the bot's other small jobs, and not past the budget.
    """
    async with database.session() as db:
        spent = await usage.month_to_date_cost(db)
    if Wall(spent=spent, limit=float(bot_data.get(BUDGET_USD_KEY) or 0.0)).reached:
        return None
    writer = bot_data.get(CHECK_CHAIN_KEY)
    if not isinstance(writer, ModelChain):
        chain = cast(ModelChain, bot_data[CHAIN_KEY])
        writer = chain.restricted_to([chain.primary])
    try:
        completion = await writer.with_max_tokens(CARD_MAX_TOKENS).complete(card_request(text))
    except LLMError as exc:
        log.warning("persona_card_failed", chat_id=chat_id, error=str(exc)[:200])
        return None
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
            kind=PERSONA,
            streamed=False,
        )
    card = clean_card(completion.text)
    if not card or completion.finish_reason == "length" or textual_search(card) is not None:
        log.warning("persona_card_failed", chat_id=chat_id, finish_reason=completion.finish_reason)
        return None
    return card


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
    if selected.startswith(TEXT_ACTION):
        if await _send_text(query, database, chat.id, selected.removeprefix(TEXT_ACTION)):
            return
    elif selected.startswith(DELETE_ACTION):
        key = selected.removeprefix(DELETE_ACTION)
        if not await _delete(update, context, query, database, chat.id, key):
            return
    else:
        await _select(query, database, chat.id, selected)

    async with database.session() as db:
        voices = await _voices(db, chat.id)
    try:
        await query.edit_message_text(
            voices.render(), parse_mode=ParseMode.HTML, reply_markup=voices.keyboard()
        )
    except BadRequest as exc:
        # Tapping the voice already in force redraws an identical message.
        if "not modified" not in str(exc).lower():
            raise


async def _select(query: CallbackQuery, database: Database, chat_id: int, selected: str) -> None:
    """Put the tapped voice in force, or say why it cannot be."""
    key = None if selected == DEFAULT_PERSONA else selected
    async with database.session() as db:
        written = await preferences.custom_voice(db, chat_id)
        saved = await kept_rows.by_key(db, chat_id, key)

    if key is not None and key not in VOICE_KEYS and saved is None:
        # A keyboard from before a voice was renamed, removed or deleted.
        log.info("persona_rejected", chat_id=chat_id, persona=selected, reason="not defined")
        await query.answer(GONE, show_alert=True)
        return
    if key == CUSTOM_KEY and not written:
        await query.answer(NO_CUSTOM_YET, show_alert=True)
        return
    async with database.session() as db:
        await _apply_persona(db, chat_id, key, via="button")
    chosen = find_persona(key)
    if saved is not None:
        label = saved.name
    else:
        label = CUSTOM_LABEL if key == CUSTOM_KEY else chosen.label if chosen else DEFAULT_LABEL
    await query.answer(f"Now talking as {label}.")


async def _send_text(query: CallbackQuery, database: Database, chat_id: int, key: str) -> bool:
    """Send all of a character as a file. False when it is gone and the list is out of date.

    Anyone here may read it, like a written voice: it is in the prompt of
    every reply they get.
    """
    async with database.session() as db:
        kept = await kept_rows.by_key(db, chat_id, key)
    if kept is None:
        await query.answer(GONE, show_alert=True)
        return False
    if not isinstance(query.message, Message):
        await query.answer(TOO_OLD, show_alert=True)
        return True
    await query.answer()
    stem = re.sub(r"[^\w -]", "", kept.name).strip() or "persona"
    await reply_document(query.message, kept.text.encode(), filename=f"{stem}.txt")
    return True


async def _delete(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    query: CallbackQuery,
    database: Database,
    chat_id: int,
    key: str,
) -> bool:
    """Delete a character. False when refused, with nothing to redraw."""
    async with database.session() as db:
        kept = await kept_rows.by_key(db, chat_id, key)
    if kept is None:
        await query.answer(GONE, show_alert=True)
        return True
    if not await _may_change(update, context, kept):
        log.info("persona_delete_refused", chat_id=chat_id)
        await query.answer(NOT_YOURS, show_alert=True)
        return False
    async with database.session() as db:
        found = await kept_rows.by_key(db, chat_id, key)
        if found is not None:
            await kept_rows.delete(db, found)
    log.info("persona_deleted", chat_id=chat_id)
    await query.answer(f"Deleted {kept.name}.")
    return True
