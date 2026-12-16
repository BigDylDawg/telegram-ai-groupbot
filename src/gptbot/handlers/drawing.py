"""Sending the picture Claude draws with code, minutes after it was asked for.

Phase 45, PROJECT_PLAN.md 5.31; llm/drawing.py says why it exists. The chain
asks for a drawing and goes on to the reply; the drawing runs here as a task of
its own, since updates are handled one at a time, and is sent as a reply to the
message that asked. It lives in memory: a deploy ends it, and its note in
history then says it was not made.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any, cast

from sqlalchemy.exc import SQLAlchemyError
from telegram import Message
from telegram.error import TelegramError

from gptbot.core.reply import reply, reply_photo
from gptbot.db import history, usage
from gptbot.db.models import DRAWING
from gptbot.db.session import Database
from gptbot.handlers import chat
from gptbot.llm.chain import ModelChain
from gptbot.llm.claude import ClaudeClient
from gptbot.llm.drawing import DRAWING_NOTE, FAILED_NOTE, SENT_NOTE, Drawer, Order, Started
from gptbot.llm.errors import LLMCreditExhausted, LLMError
from gptbot.llm.image import ImageRequest
from gptbot.llm.workspace import Workspace
from gptbot.log import get_logger

log = get_logger(__name__)

MODEL_KEY = "drawing_model"
CAP_KEY = "drawing_daily_cap"
# The drawing running for each chat, one at a time.
RUNNING_KEY = "drawings_running"

COULD_NOT_DRAW = "Sorry, I couldn't finish that picture."


def drawer_for(
    message: Message,
    bot_data: dict[str, Any],
    order: Order,
    *,
    made_today: int,
    question_id: int | None,
) -> Drawer | None:
    """Starts a drawing for `message`, or None when Claude is not set up to draw.

    `question_id` is the Telegram ID of the stored question, which is not
    `message` on a /retry.
    """
    model, client = bot_data.get(MODEL_KEY), bot_data.get(chat.CLAUDE_KEY)
    if not isinstance(model, str) or not isinstance(client, ClaudeClient):
        return None
    if not model or not client.runs_code(model):
        return None
    running: dict[int, asyncio.Task[None]] = bot_data.setdefault(RUNNING_KEY, {})
    cap = bot_data.get(CAP_KEY)

    def start(request: ImageRequest) -> Started:
        chat_id = message.chat_id
        if chat_id in running:
            return "busy"
        if isinstance(cap, int) and made_today >= cap:
            return "limit"
        order.note = DRAWING_NOTE
        task = asyncio.create_task(
            _draw(message, bot_data, client, model, request, order, question_id),
            name=f"drawing:{chat_id}",
        )
        running[chat_id] = task
        task.add_done_callback(lambda _: running.pop(chat_id, None))
        return "started"

    return start


async def stop(bot_data: dict[str, Any]) -> None:
    """End every drawing, at shutdown, while the clients and the database are still open."""
    tasks = list(bot_data.get(RUNNING_KEY, {}).values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _draw(
    message: Message,
    bot_data: dict[str, Any],
    client: ClaudeClient,
    model: str,
    request: ImageRequest,
    order: Order,
    question_id: int | None,
) -> None:
    """Draw it, send it, and put what happened in history. Never raises but to be cancelled."""
    written: list[str] = []
    sent = False
    try:
        sent = await _make_and_send(message, bot_data, client, model, request, order, written)
        await order.answered.wait()
        if not sent:
            with contextlib.suppress(TelegramError):
                await reply(message, COULD_NOT_DRAW)
    finally:
        # Also when cancelled by a deploy, like a turn's files (chat._sandbox).
        await _settle(message, bot_data, question_id, SENT_NOTE if sent else FAILED_NOTE)
        await chat._delete_files(bot_data, message.chat_id, written)  # noqa: SLF001


async def _make_and_send(
    message: Message,
    bot_data: dict[str, Any],
    client: ClaudeClient,
    model: str,
    request: ImageRequest,
    order: Order,
    written: list[str],
) -> bool:
    """Whether the picture reached the chat. Every failure is logged here, none raised."""
    chat_id = message.chat_id
    began = time.monotonic()
    try:
        drawn = await client.draw(model, request, written=written)
    except LLMError as exc:
        if isinstance(exc, LLMCreditExhausted):
            cast(ModelChain, bot_data[chat.CHAIN_KEY]).credit.raise_until(exc.until)
        log.warning("drawing_failed", chat_id=chat_id, model=model, error=str(exc)[:200])
        return False
    log.info(
        "drawing_made",
        chat_id=chat_id,
        model=drawn.model,
        stop_reason=drawn.stopped,
        picture=drawn.file_id is not None,
        prompt_tokens=drawn.prompt_tokens,
        completion_tokens=drawn.completion_tokens,
        cost_usd=drawn.cost,
        elapsed_ms=round((time.monotonic() - began) * 1000),
    )
    try:
        # First, and with or without a picture: it was billed either way.
        async with cast(Database, bot_data[chat.DB_KEY]).session() as db:
            await usage.record(
                db,
                chat_id=chat_id,
                model=drawn.model,
                prompt_tokens=drawn.prompt_tokens,
                completion_tokens=drawn.completion_tokens,
                cached_tokens=drawn.cached_tokens,
                cache_write_tokens=drawn.cache_write_tokens,
                cost=drawn.cost,
                streamed=False,
                kind=DRAWING,
            )
    except SQLAlchemyError as exc:
        log.warning("drawing_not_recorded", chat_id=chat_id, error=str(exc)[:200])
    if drawn.file_id is None:
        return False
    try:
        made = await client.download(drawn.file_id)
        if not made.is_image:
            log.warning("drawing_failed", chat_id=chat_id, model=model, error="not an image")
            return False
        await order.answered.wait()
        posted = await reply_photo(message, made.data)
    except (LLMError, TelegramError) as exc:
        log.warning("drawing_not_sent", chat_id=chat_id, error=str(exc)[:200])
        return False
    log.info("drawing_sent", chat_id=chat_id, size_bytes=len(made.data))
    if drawn.container_id is not None:
        # So a reply to the picture changes it, as for any file code made.
        await chat._keep_workspace(  # noqa: SLF001
            message,
            bot_data,
            Workspace(drawn.container_id),
            None,
            [(made.name, posted.message_id)],
            chat._user_id(message),  # noqa: SLF001
        )
    return True


async def _settle(
    message: Message,
    bot_data: dict[str, Any],
    question_id: int | None,
    note: str,
) -> None:
    """Say on the stored question what became of the picture.

    Without this the next message would have the model ask for the same picture
    again, or say one was sent that never was.
    """
    if question_id is None:
        return
    try:
        async with cast(Database, bot_data[chat.DB_KEY]).session() as db:
            await history.settle_drawing(db, message.chat_id, question_id, note)
    except SQLAlchemyError as exc:
        log.warning("drawing_note_not_kept", chat_id=message.chat_id, error=str(exc)[:200])
