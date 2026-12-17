"""/compare: one question answered by the chat's model and a second one picked from buttons.

The owner's design (2026-11-24): the chat's current model, pinned or
configured, against one more chosen from a keyboard of the configured chain
and the catalogue's leaders, open to anyone allowlisted. Each answer is a
completion of its own and is billed as a usage row of kind `compare`, which
the budget counts and /stats does not show as a reply.

A comparison is a side by side, not conversation: neither answer is stored in
history, so the next turn does not inherit two answers to one question. Both
are asked exactly the turn a message would send (persona, history, the
speaker's name), through exactly the two models named and nothing else: no
fallback, which would compare something other than what the buttons said, and
no tools, so both answer from what they know. A model that fails is said to
have failed without being named (hard rule 2).

With RICH_REPLIES (Phase 40f), two answers both given go out as one rich
message, a heading naming each model over its answer, rather than two
messages with a slow mode wait between them. Anything else, a refusal
included, goes out as before.
"""

from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, cast

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from gptbot.chat import maths
from gptbot.chat import session as conversation
from gptbot.chat.defuse import defuse
from gptbot.core.buttons import disabled_button
from gptbot.core.formatting import model_tag, split_for_render
from gptbot.core.markdown import to_html
from gptbot.core.reply import NO_PREVIEW, reply, reply_html
from gptbot.core.rich import MAX_RICH_CHARS, reply_rich
from gptbot.core.typing_indicator import TypingIndicator
from gptbot.db import usage
from gptbot.db.models import COMPARE
from gptbot.db.session import Database
from gptbot.handlers import chat
from gptbot.llm.catalogue import Catalogue, CatalogueModel
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import Completion
from gptbot.llm.client import Message as ApiMessage
from gptbot.llm.errors import CatalogueUnavailable
from gptbot.llm.providers import claude_model_id, is_claude
from gptbot.llm.search import textual_search
from gptbot.log import get_logger

log = get_logger(__name__)

COMPARE_PREFIX = "cmp:"
PENDING_KEY = "compare_pending"
# Buttons offered for the second model: the configured chain first, then the
# catalogue's leaders, until this many.
MAX_CHOICES = 8
# A question waits this long for its second model, then the buttons expire.
PENDING_SECONDS = 15 * 60
# Before the picked model's button once the keyboard is greyed out.
CHOSEN_MARK = "✓"

USAGE = (
    "Ask a question after the command, like /compare what's the best pizza topping? "
    "Then pick a second model to answer it beside this chat's."
)
EXPIRED = "That comparison has expired. Send /compare again."
NOT_YOURS = "Only whoever asked can pick the second model."
FAILED_FIRST = "This chat's model did not answer, so there is nothing to compare."
FAILED_SECOND = "The second model did not answer."
SEARCHED = (
    "One of the models tried to look something up, which /compare does not do. "
    "Ask something that does not need current information."
)
PAST_BUDGET = "The monthly budget is spent, so only free models can be compared until it resets."


@dataclass(frozen=True)
class Answered:
    """One model's answer, ready to send either way."""

    model: str
    result: Completion
    # Source Markdown for the ordinary send: the answer, its footer, the tag.
    shown: str
    # Rich Markdown for the one-message send: a heading naming the model,
    # then the answer converted (prices stay prices) and its footer.
    section: str
    formulas: int


@dataclass
class Pending:
    """A question waiting for its second model."""

    message: Message
    question: str
    lead: str
    choices: list[str]
    asked_at: float = field(default_factory=time.monotonic)


def _pending(bot_data: dict[str, Any]) -> dict[str, Pending]:
    store = bot_data.setdefault(PENDING_KEY, {})
    now = time.monotonic()
    for token in [t for t, p in store.items() if now - p.asked_at > PENDING_SECONDS]:
        del store[token]
    return cast(dict[str, Pending], store)


def _label(model: str, among: list[str] | None = None) -> str:
    """A button's text: the vendor prefix and Claude's routing dropped, unless that makes a twin.

    As /modellist's short_label: two identical buttons are unusable, and a
    router's short name ("free", "auto") says nothing on its own.
    """
    short = model.removeprefix("anthropic:").split("/")[-1]
    others = [m.removeprefix("anthropic:").split("/")[-1] for m in among or []]
    if short in ("free", "auto") or others.count(short) > 1:
        return model.removeprefix("anthropic:")
    return short


def _is_free(model: str, listed: dict[str, CatalogueModel]) -> bool:
    entry = listed.get(model)
    return model.endswith(":free") or (entry is not None and entry.is_free)


def choices_for(
    lead: str, configured: list[str], listed: list[CatalogueModel], *, paid_allowed: bool
) -> list[str]:
    """The second models offered: the configured chain, then the catalogue's leaders.

    Never the lead itself, and past the budget only free models.
    """
    chosen: list[str] = []
    by_id = {model.id: model for model in listed}
    for model in [*configured, *by_id]:
        if model == lead or model in chosen:
            continue
        if not paid_allowed and (is_claude(model) or not _is_free(model, by_id)):
            continue
        chosen.append(model)
        if len(chosen) == MAX_CHOICES:
            break
    return chosen


async def _leaders(catalogue: object) -> list[CatalogueModel]:
    """The catalogue's leaders, as /modellist shows them: cached an hour, else read.

    A read that fails leaves the configured chain to offer alone, rather than
    failing the command.
    """
    if not isinstance(catalogue, Catalogue):
        return []
    try:
        return await catalogue.offerings()
    except CatalogueUnavailable as exc:
        log.warning("compare_catalogue_unavailable", error=str(exc)[:200])
        return catalogue.cached()


def keyboard(token: str, choices: list[str]) -> InlineKeyboardMarkup:
    buttons = [
        InlineKeyboardButton(
            _label(model, choices), callback_data=f"{COMPARE_PREFIX}{token}:{index}"
        )
        for index, model in enumerate(choices)
    ]
    return InlineKeyboardMarkup([buttons[i : i + 2] for i in range(0, len(buttons), 2)])


def used_keyboard(choices: list[str], chosen: int) -> InlineKeyboardMarkup:
    """The same buttons greyed out once the asker picked, the chosen one marked (Phase 40c)."""
    buttons = [
        disabled_button(
            f"{CHOSEN_MARK} {_label(model, choices)}" if index == chosen else _label(model, choices)
        )
        for index, model in enumerate(choices)
    ]
    return InlineKeyboardMarkup([buttons[i : i + 2] for i in range(0, len(buttons), 2)])


async def compare(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/compare <question>: offer the second model, keeping the question until it is picked."""
    message = update.effective_message
    if message is None:
        return
    # A member's words, never in the bot's labels (chat/defuse.py).
    question = defuse(" ".join(context.args or []).strip())
    if not question:
        await reply(message, USAGE)
        return
    bot_data = context.application.bot_data
    addressed = bot_data.get(chat.ADDRESSED_KEY)
    if isinstance(addressed, dict):
        # Someone is talking to the bot, so a chime in flight yields to it.
        addressed[message.chat_id] = message.date
    if await chat.throttled(message, bot_data):
        return
    turn = await chat._prepare(message, bot_data)  # noqa: SLF001
    if turn is None:
        return
    lead = turn.chain.primary
    configured = cast(ModelChain, bot_data[chat.CHAIN_KEY]).chain
    choices = choices_for(
        lead,
        configured,
        await _leaders(bot_data.get(chat.CATALOGUE_KEY)),
        paid_allowed=not turn.wall.reached,
    )
    if not choices:
        await reply(message, PAST_BUDGET if turn.wall.reached else FAILED_SECOND)
        return
    token = secrets.token_urlsafe(6)
    _pending(bot_data)[token] = Pending(
        message=message, question=question, lead=lead, choices=choices
    )
    log.info("compare_offered", chat_id=message.chat_id, lead=lead, choices=len(choices))
    await reply(
        message,
        f"Comparing {_label(lead)} with which model?",
        reply_markup=keyboard(token, choices),
    )


async def on_compare_choice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on a /compare keyboard: ask both models and send both answers."""
    query = update.callback_query
    if query is None or query.data is None:
        return
    bot_data = context.application.bot_data
    try:
        token, index = query.data.removeprefix(COMPARE_PREFIX).rsplit(":", 1)
        chosen = int(index)
        pending = _pending(bot_data).get(token)
        second = pending.choices[chosen] if pending is not None else None
    except ValueError, IndexError:
        pending, second, chosen = None, None, -1
    if pending is None or second is None:
        await query.answer(EXPIRED, show_alert=True)
        return
    asker = pending.message.from_user
    if query.from_user is None or asker is None or query.from_user.id != asker.id:
        await query.answer(NOT_YOURS, show_alert=True)
        return
    del _pending(bot_data)[token]
    await query.answer(f"Asking {_label(pending.lead)} and {_label(second)}...")
    if query.message is not None:
        # One edit per tap, like the /model keyboard: not the pacing hazard
        # core/streaming.py guards against. A failed edit costs the label,
        # never the comparison.
        try:
            await query.edit_message_text(
                f"Comparing {_label(pending.lead)} with {_label(second)}.",
                reply_markup=used_keyboard(pending.choices, chosen),
            )
        except TelegramError as exc:
            log.info("compare_edit_failed", error=str(exc)[:200])
    await _run(pending, second, bot_data)


async def _run(pending: Pending, second: str, bot_data: dict[str, Any]) -> None:
    message = pending.message
    turn = await chat._prepare(message, bot_data)  # noqa: SLF001
    if turn is None:
        return
    if turn.wall.reached:
        # Spent since the buttons were built: only free models from here.
        listed = {m.id: m for m in await _leaders(bot_data.get(chat.CATALOGUE_KEY))}
        if any(is_claude(m) or not _is_free(m, listed) for m in (pending.lead, second)):
            await reply(message, PAST_BUDGET)
            return
    speaker = await chat.speaker_label(message, bot_data)
    content = conversation.render_user_content(pending.question, speaker, None)
    chatter_note = chat._chatter_for(message, turn, before=message.message_id)  # noqa: SLF001
    composed = await chat._compose(  # noqa: SLF001
        message.chat_id,
        bot_data,
        turn,
        turn.past,
        content,
        question=pending.question,
        chatter_text=chatter_note.text,
    )
    # Exactly these two models: a fallback would compare something else.
    chains = [turn.chain.headed_by(model, []) for model in (pending.lead, second)]
    bot = message.get_bot()
    async with TypingIndicator(
        lambda: bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
    ) as typing:
        results = await asyncio.gather(
            *(_ask(chain, composed.payload) for chain in chains), return_exceptions=True
        )
        await typing.stop()
    database = cast(Database, bot_data[chat.DB_KEY])
    # Every answer is weighed and recorded before anything is sent, so both
    # can go out in one rich message; each outcome is an answer or a notice.
    outcomes: list[Answered | str] = []
    for model, result, failed in zip(
        (pending.lead, second), results, (FAILED_FIRST, FAILED_SECOND), strict=True
    ):
        # Each answer marks the same numbered exchanges, so each gets its own
        # registry; marks out, links in, as a reply's are (Phase 26).
        receipts = chat._receipts_for(message, composed)  # noqa: SLF001
        if isinstance(result, Completion) and textual_search(result.text) is not None:
            # No tools are offered here, so a search written as text has
            # nothing to run it: said, never shown raw.
            log.info("compare_wanted_search", chat_id=message.chat_id, model=model)
            outcomes.append(SEARCHED)
            continue
        if not isinstance(result, Completion) or not result.text:
            log.warning(
                "compare_failed",
                chat_id=message.chat_id,
                model=model,
                error=str(result)[:200] if isinstance(result, BaseException) else "empty",
            )
            outcomes.append(failed)
            continue
        async with database.session() as db:
            await usage.record(
                db,
                chat_id=message.chat_id,
                model=result.model or model,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                cost=result.cost,
                cached_tokens=result.cached_tokens if result.tokens else None,
                cache_write_tokens=result.cache_write_tokens if result.tokens else None,
                provider=result.provider,
                streamed=False,
                kind=COMPARE,
            )
        answer, footer = receipts.resolve(result.text), receipts.footer()
        # An answer its budget stopped is said to be one, as a reply's is.
        cut = chat.RAN_OUT if result.finish_reason == "length" else ""
        if cut:
            log.info("reply_ran_out", chat_id=message.chat_id, stage="compare", model=model)
        # Named as the tag names it: what answered, read from the response.
        served = result.model or model
        converted = maths.convert(answer)
        outcomes.append(
            Answered(
                model=model,
                result=result,
                shown=answer + cut + footer + model_tag(served),
                section=f"### `{claude_model_id(served)}`\n\n{converted.markdown}{cut}{footer}",
                formulas=converted.formulas,
            )
        )
    if chat._rich_replies(bot_data) and await _send_rich(message, outcomes):  # noqa: SLF001
        return
    for outcome in outcomes:
        if isinstance(outcome, str):
            await reply(message, outcome)
            continue
        try:
            for source_part, rendered_part in split_for_render(outcome.shown, to_html):
                await reply_html(
                    message, rendered_part, source_part, link_preview_options=NO_PREVIEW
                )
        except TelegramError as exc:
            # One answer Telegram would not take must not cost the other: the
            # second used to be lost whole to slow mode once the first was sent.
            log.warning(
                "compare_send_failed",
                chat_id=message.chat_id,
                model=outcome.model,
                error=str(exc)[:200],
            )
            continue
        _answered(message, outcome.result)


def _answered(message: Message, result: Completion) -> None:
    log.info(
        "compare_answered",
        chat_id=message.chat_id,
        model=result.model,
        chars=len(result.text),
        cost_usd=result.cost,
    )


async def _send_rich(message: Message, outcomes: list[Answered | str]) -> bool:
    """Both answers as one rich message, each under a heading naming its model (Phase 40f).

    Only when both models answered: a heading over a failure would name the
    model that failed. False when it was not sent, refusal included, so the
    caller sends them the ordinary way.
    """
    answered = [outcome for outcome in outcomes if isinstance(outcome, Answered)]
    if len(answered) != len(outcomes):
        return False
    markdown = "\n\n".join(outcome.section for outcome in answered)
    if len(markdown) > MAX_RICH_CHARS:
        log.info("rich_skipped", chat_id=message.chat_id, reason="too long", stage="compare")
        return False
    try:
        await reply_rich(message, markdown)
    except TelegramError as exc:
        log.warning("rich_rejected", chat_id=message.chat_id, stage="compare", error=str(exc)[:200])
        return False
    log.info(
        "rich_sent",
        chat_id=message.chat_id,
        reason="compare",
        streamed=False,
        formulas=sum(outcome.formulas for outcome in answered),
        chars=len(markdown),
    )
    for outcome in answered:
        _answered(message, outcome.result)
    return True


async def _ask(chain: ModelChain, payload: list[ApiMessage]) -> Completion:
    return await chain.complete(payload)
