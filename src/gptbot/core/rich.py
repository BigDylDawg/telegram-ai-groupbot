"""Telegram rich messages, called directly (Phase 39, PROJECT_PLAN.md 5.24).

Bot API 10.1 (2026-06-11) added rich messages, which render LaTeX among much
else. python-telegram-bot 22.8, the newest release on 2026-11-30, covers Bot
API 10.0, so these go through its generic `do_api_request`. The one place
that does, so a release that wraps them changes only this file.

Probed 2026-11-30 by hand, in a direct chat and a group:
`sendRichMessage` with `rich_message.markdown` renders, and `editMessageText`
with `rich_message` turns a message sent as plain text into a rich one, which
is how a streamed answer is upgraded on its last edit.

Every call raises TelegramError on refusal; the caller falls back to the
ordinary send, so a rich message is never what decides whether an answer
arrives.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

from telegram import Message
from telegram.warnings import PTBUserWarning

from gptbot.core.reply import _flood_safe

# The documented ceiling: "Up to 32768 UTF-8 characters in the rich message
# text, including custom emoji alternative text and formula source." Kept
# under it, so a long answer is sent the ordinary way rather than refused.
MAX_RICH_CHARS = 30000


def _rich(markdown: str) -> str:
    return json.dumps({"markdown": markdown})


async def reply_rich(message: Message, markdown: str) -> int:
    """Send `markdown` as a rich message replying to `message`. Returns its ID.

    Waits out slow mode like every other send (core/reply.py).
    """
    bot = message.get_bot()
    kwargs: dict[str, Any] = {
        "chat_id": message.chat_id,
        "rich_message": _rich(markdown),
        "reply_parameters": json.dumps(
            {"message_id": message.message_id, "allow_sending_without_reply": True}
        ),
    }
    if message.is_topic_message and message.message_thread_id is not None:
        kwargs["message_thread_id"] = message.message_thread_id

    async def send() -> Any:
        return await bot.do_api_request("sendRichMessage", api_kwargs=kwargs)

    result = await _flood_safe(send, message.chat_id)
    return int(result["message_id"]) if isinstance(result, dict) else 0


async def edit_to_rich(bot: Any, chat_id: int, message_id: int, markdown: str) -> None:
    """Replace a sent message's content with `markdown` as a rich message."""
    with warnings.catch_warnings():
        # PTB wraps editMessageText, just not its rich_message parameter, and
        # says so on every direct call.
        warnings.simplefilter("ignore", PTBUserWarning)
        await bot.do_api_request(
            "editMessageText",
            api_kwargs={
                "chat_id": chat_id,
                "message_id": message_id,
                "rich_message": _rich(markdown),
            },
        )


def _inline(node: object) -> str:
    """Rich text as plain text, an inline formula as `$...$`."""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(_inline(part) for part in node)
    if isinstance(node, dict):
        if node.get("type") == "mathematical_expression":
            return f"${node.get('expression', '')}$"
        return _inline(node.get("text", ""))
    return ""


def _block(block: object) -> str:
    """One rich block as plain text: a formula block as `$$...$$`, a list item per line."""
    if not isinstance(block, dict):
        return ""
    kind = block.get("type")
    if kind == "mathematical_expression":
        return f"$${block.get('expression', '')}$$"
    if kind == "list":
        # The item field's name is not in the docs read so far: take the
        # block's first list of entries, whatever it is called.
        entries = next((v for k, v in block.items() if k != "type" and isinstance(v, list)), [])
        return "\n".join(f"- {_item(entry)}".rstrip() for entry in entries)
    if kind == "table":
        rows = block.get("cells", [])
        return "\n".join(
            " | ".join(
                _inline(cell.get("text", "")) if isinstance(cell, dict) else "" for cell in row
            )
            for row in rows
            if isinstance(row, list)
        )
    if "blocks" in block:
        return _blocks(block["blocks"])
    return _inline(block.get("text", ""))


def _item(entry: object) -> str:
    """A list item: its blocks if it has some, else its text."""
    if isinstance(entry, dict) and "blocks" in entry:
        return _blocks(entry["blocks"]).replace("\n\n", " ")
    if isinstance(entry, dict) and "text" in entry:
        return _inline(entry["text"])
    return _block(entry)


def _blocks(node: object) -> str:
    if isinstance(node, list):
        return "\n\n".join(part for part in (_block(block) for block in node) if part)
    return _inline(node)


def rich_text(message: Message) -> str | None:
    """A received rich message's content as plain text, or None if it is not one.

    A rich message carries no `text`: its content arrives as blocks, which
    python-telegram-bot 22.8 does not model and leaves in `api_kwargs`. Read
    so that a reply to the bot's own rich answer keeps what it replies to.
    Formulas come back as `$...$` and `$$...$$`, the way the model wrote them.
    """
    rich = message.api_kwargs.get("rich_message") if message.api_kwargs else None
    blocks = rich.get("blocks") if isinstance(rich, dict) else None
    if not isinstance(blocks, list):
        return None
    flattened = _blocks(blocks).strip()
    return flattened or None
