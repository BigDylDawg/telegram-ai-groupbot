"""Drawing: the model asks, the bot draws, the model says something about it.

The same round trip as search (llm/search.py), and for the same reasons.
Measured 2026-10-06 by scripts/probe.py::check_image_generation, twice:

1. The model is offered an ordinary `generate_image` function. Asked to draw,
   or to change a photo it was shown, the primary called it, with no text
   beside the call. Asked a plain question it called nothing, and asked for
   news it called web_search.
2. The bot makes the image as a request of its own to OpenRouter's /images
   endpoint, with LLM_IMAGE_MODEL. On Nano Banana 2.1 a 1K image took 9.9s and
   cost $0.036 (1,120 image tokens), a JPEG of about 500 KB. An edit, the photo
   passed back as a data URL reference, took 11.2s and cost $0.037. Those are
   that model's figures: gemini-3.1-flash-image, live since 2026-10-19, cost
   about $0.068 a picture, edits alike, in 10 to 13s, as a PNG of 1.6 to 1.8 MB.
3. The model is asked again with a note on the current user turn saying the
   picture was sent, never a `tool` message (search.py, point 4), and with no
   tool offered. It wrote a line about the picture and did not ask again.

There is no fallback image model, by the owner's choice: a picture that fails
is answered in words, and so is one past the daily cap or the budget.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from gptbot.llm.search import ToolCall

IMAGE_TOOL_NAME = "generate_image"

ASPECT_RATIOS = ("1:1", "4:3", "3:4", "16:9", "9:16")
DEFAULT_ASPECT_RATIO = "1:1"
# Telegram shows a photo at about 1280 pixels on its longest side and
# recompresses anything larger, so 1K is all a chat ever sees. It is also the
# price measured above: 2K and 4K bill more tokens for detail nobody receives.
RESOLUTION = "1K"
# The primary wrote prompts of 340 to 560 characters in the probe. This bounds
# what a malformed call can send, not what a normal one does.
MAX_PROMPT_CHARS = 2000

# Byte-stable, like the system prompt and SEARCH_TOOL: it rides at the front of
# every request that offers it, so rewording it is a cache miss for every chat.
IMAGE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": IMAGE_TOOL_NAME,
        "description": (
            "Draw a picture from a description, or edit the picture attached to the "
            "latest message or the one it replies to. Use it only when someone asks "
            "for an image to be made or changed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": (
                        "A detailed description of the picture to make, or of the change "
                        "to make to the picture."
                    ),
                },
                "aspect_ratio": {
                    "type": "string",
                    "enum": list(ASPECT_RATIOS),
                    "description": "The shape of the picture. Square unless asked.",
                },
            },
            "required": ["prompt"],
        },
    },
}

# Why a picture asked for was not drawn. The first two are decided by the
# handler before the turn starts: past the budget nothing paid runs, and a
# picture is paid even when a free model asks for it, as a search is. "funds"
# is the chain's, while the account cannot pay for the image model.
Withheld = Literal["limit", "budget", "funds"]

# How the stored assistant turn records that a picture went with it. The
# picture itself is never stored, like a photo someone sends (IMAGE_MARKER).
SENT_MARKER = "[picture sent:"


@dataclass(frozen=True)
class ImageGeneration:
    """How the bot draws. One per process, built from settings."""

    model: str

    def tool(self) -> dict[str, Any]:
        return IMAGE_TOOL


@dataclass(frozen=True)
class ImageRequest:
    """What the model asked to be drawn."""

    prompt: str
    aspect_ratio: str = DEFAULT_ASPECT_RATIO


@dataclass(frozen=True)
class GeneratedImage:
    """A picture the image model made, and what it cost."""

    data: bytes
    media_type: str
    model: str
    prompt: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # USD as billed, or None when the response carried no cost. Recorded under
    # its own usage kind, which is what the daily cap counts.
    cost: float | None = None
    # Whether a photo from the chat went with the request, which makes it an edit.
    edited: bool = False
    # The chat's own photo with marks drawn on it (llm/markup.py): made here, by
    # no image model, so it costs nothing and uses up none of the day's pictures.
    marked: bool = False


@dataclass(frozen=True)
class ImageReady:
    """The picture a turn drew, yielded by the chain before the answer about it.

    An event rather than a field on the final frame, so the handler can send
    the picture the moment it exists and the text streams in under it. The
    chain never sends anything to a chat itself.
    """

    image: GeneratedImage


def image_request(calls: Sequence[ToolCall]) -> ImageRequest | None:
    """What to draw, or None if the model did not ask to draw.

    The first generate_image call wins, as the first web_search call does. An
    aspect ratio outside the offered set is read as square. Arguments that do
    not parse, or carry no prompt, give an empty prompt, which the chain treats
    as a picture that failed. Unlike search, there is no falling back to the
    user's turn: as built it carries the date, attribution and, in a monitored
    group, other people's messages, none of which belongs in an image prompt.
    """
    call = next((c for c in calls if c.name == IMAGE_TOOL_NAME), None)
    if call is None:
        return None
    try:
        parsed = json.loads(call.arguments) if call.arguments else None
    except ValueError:
        parsed = None
    arguments = parsed if isinstance(parsed, dict) else {}
    prompt = arguments.get("prompt")
    cleaned = " ".join(prompt.split())[:MAX_PROMPT_CHARS] if isinstance(prompt, str) else ""
    ratio = arguments.get("aspect_ratio")
    return ImageRequest(
        prompt=cleaned,
        aspect_ratio=ratio if ratio in ASPECT_RATIOS else DEFAULT_ASPECT_RATIO,
    )


def reference_from(messages: Sequence[dict[str, Any]]) -> str | None:
    """The image in the newest user turn, as the data URL the handler put there.

    That is the photo the turn was about: attached to the message, or the
    bot's own picture the message replied to. Passed to the image model as the
    picture to edit. None when the turn carried no image.
    """
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            return None
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                image = part.get("image_url")
                url = image.get("url") if isinstance(image, dict) else None
                if isinstance(url, str) and url.startswith("data:image/"):
                    return url
        return None
    return None


def made_block() -> str:
    """What the model is told once the picture it asked for is in the chat."""
    return (
        "[The picture was made and has been sent to the chat above this reply. "
        "Do not ask to make it again; say something short about it.]"
    )


def failed_block() -> str:
    """What the model is told when the picture could not be made.

    Says nothing about why: whatever this says, the model repeats, and an
    error from the image model can name a provider or a URL.
    """
    return (
        "[The picture could not be made this time. No picture was sent. Say so "
        "plainly and briefly, and do not describe one as if it had been made.]"
    )


def withheld_block(reason: Withheld) -> str:
    """What the model is told when no picture may be made at all."""
    if reason == "limit":
        why = "this chat has made as many pictures as it can today. More can be made tomorrow"
    elif reason == "budget":
        why = "picture making is paused until the monthly spending limit resets"
    else:
        why = "picture making is paused for now"
    return (
        f"[No picture was made: {why}. No picture was sent. Say so plainly and "
        "briefly, and do not describe one as if it had been made.]"
    )


def sent_note(image: GeneratedImage) -> str:
    """The line the stored assistant turn opens with, in place of the picture."""
    return f"{SENT_MARKER} {image.prompt}]"
