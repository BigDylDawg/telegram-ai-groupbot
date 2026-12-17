"""Marking up a photo: the model says where, the bot draws (Phase 49).

PROJECT_PLAN.md 5.36, MARK_PHOTOS. Claude is offered `mark_photo` beside the
other functions, and calls it with boxes in the photo's own pixels. The bot
draws them on this host with Pillow (core/markup.py) and sends the photo, so
it never goes to a sandbox that keeps it for 30 days, and no code of the
model's is run. The call carries the reply too, so nothing is asked after it.

Claude only: it is trained to answer in pixels of the picture as it sees it,
and other models count differently. Measured on Opus 5.5, 2026-12-17: four
things in an invented scene, at three sizes, each marked within 4 pixels of
its centre, for $0.01 to $0.04 a turn.
"""

from __future__ import annotations

import base64
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gptbot.llm.providers import claude_model_id
from gptbot.llm.search import ToolCall

MARK_TOOL_NAME = "mark_photo"
SHAPES = ("circle", "box", "arrow", "label")
COLORS = ("red", "yellow", "green", "blue", "white", "black")
# What a malformed call can ask for, not what a normal one does.
MAX_MARKS = 30
MAX_TEXT_CHARS = 40
MAX_CAPTION_CHARS = 4000

# Byte-stable: it rides at the front of every request that offers it.
MARK_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": MARK_TOOL_NAME,
        "description": (
            "Draw on a photo attached to the latest message or the one it replies to: circle, "
            "box, point at or label things in it, and send it back. Use it when someone asks for "
            "something in a photo to be marked, circled, labelled or pointed out. The photo is "
            "not changed otherwise."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "photo": {
                    "type": "integer",
                    "description": "Which photo, by its number. 1 unless there are several.",
                },
                "marks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "shape": {"type": "string", "enum": list(SHAPES)},
                            "box": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": (
                                    "What to mark, as [x1, y1, x2, y2] in pixel coordinates from "
                                    "the top left of the photo, drawn close around it."
                                ),
                            },
                            "text": {
                                "type": "string",
                                "description": "A word or two to write beside it, if any.",
                            },
                            "color": {
                                "type": "string",
                                "enum": list(COLORS),
                                "description": "Red unless asked.",
                            },
                        },
                        "required": ["shape", "box"],
                    },
                },
                "caption": {
                    "type": "string",
                    "description": (
                        "Your whole reply, sent with the picture. Nothing is added after it."
                    ),
                },
            },
            "required": ["marks", "caption"],
        },
    },
}

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Mark:
    """One thing to draw. `box` is in fractions of the photo's width and height."""

    shape: str
    box: Box
    text: str = ""
    color: str = "red"


@dataclass(frozen=True)
class MarkRequest:
    """What the model asked to have drawn, its boxes still in the pixels it saw."""

    photo: int
    marks: tuple[Mark, ...]
    caption: str


def mark_request(calls: Sequence[ToolCall]) -> MarkRequest | None:
    """The first mark_photo call, or None if there was none.

    A mark that cannot be read is left out. None left means nothing is drawn,
    which the chain answers as a photo that could not be marked.
    """
    call = next((c for c in calls if c.name == MARK_TOOL_NAME), None)
    if call is None:
        return None
    try:
        parsed = json.loads(call.arguments) if call.arguments else {}
    except ValueError:
        parsed = {}
    given = parsed if isinstance(parsed, dict) else {}
    raw = given.get("marks")
    marks = [_mark(one) for one in raw[:MAX_MARKS]] if isinstance(raw, list) else []
    photo = given.get("photo")
    caption = given.get("caption")
    return MarkRequest(
        photo=photo if isinstance(photo, int) and not isinstance(photo, bool) else 1,
        marks=tuple(mark for mark in marks if mark is not None),
        caption=caption.strip()[:MAX_CAPTION_CHARS] if isinstance(caption, str) else "",
    )


def _mark(raw: object) -> Mark | None:
    if not isinstance(raw, dict):
        return None
    box = raw.get("box")
    if not isinstance(box, list) or len(box) != 4:
        return None
    sides: list[float] = []
    for side in box:
        if isinstance(side, bool) or not isinstance(side, int | float) or not math.isfinite(side):
            return None
        sides.append(float(side))
    x1, x2 = sorted((sides[0], sides[2]))
    y1, y2 = sorted((sides[1], sides[3]))
    shape, color, text = raw.get("shape"), raw.get("color"), raw.get("text")
    return Mark(
        shape=shape if shape in SHAPES else "box",
        box=(x1, y1, x2, y2),
        text=" ".join(text.split())[:MAX_TEXT_CHARS] if isinstance(text, str) else "",
        color=color if color in COLORS else "red",
    )


_PHOTO_LABEL = re.compile(r"Photo (\d+)\b")


def photos_in(messages: Sequence[Mapping[str, Any]]) -> dict[int, str]:
    """The newest user turn's photos by number, as the data URLs the handler put there.

    By the `Photo N:` label before it where there is one, since an album's
    photos are not always in their own order (handlers/chat.py), and by place
    where there is none.
    """
    content = next(
        (one.get("content") for one in reversed(messages) if one.get("role") == "user"), None
    )
    found: dict[int, str] = {}
    label: int | None = None
    for part in content if isinstance(content, list) else []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            match = _PHOTO_LABEL.match(str(part.get("text", "")))
            label = int(match[1]) if match else None
        elif part.get("type") == "image_url":
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else None
            if isinstance(url, str) and url.startswith("data:image/"):
                found[label if label is not None else len(found) + 1] = url
            label = None
    return found


def photo_bytes(url: str) -> bytes:
    return base64.b64decode(url.partition(",")[2])


# Claude 4.7 and later see a photo at up to this size and the rest at less,
# after the API shrinks it: (longest side, 28-pixel patches).
_HIGH_RESOLUTION = (2576, 4784)
_STANDARD = (1568, 1568)
_STANDARD_MODELS = ("-4-5", "-4-6")


def seen_size(width: int, height: int, model: str) -> tuple[int, int]:
    """The size `model` saw a photo at, which is what its boxes are measured in.

    Anthropic's own reference implementation ("Coordinates and bounding
    boxes", read 2026-12-17). A Telegram photo is never shrunk on a current
    model; an image sent as a file can be.
    """
    old = any(part in claude_model_id(model) for part in _STANDARD_MODELS)
    edge, patches = _STANDARD if old else _HIGH_RESOLUTION

    def fits(w: int, h: int) -> bool:
        across, down = math.ceil(w / 28), math.ceil(h / 28)
        return across * 28 <= edge and down * 28 <= edge and across * down <= patches

    if fits(width, height):
        return width, height
    long, short = max(width, height), min(width, height)
    low, high = 1, long
    while low + 1 < high:
        middle = (low + high) // 2
        if fits(middle, max(round(middle * short / long), 1)):
            low = middle
        else:
            high = middle
    other = max(round(low * short / long), 1)
    return (low, other) if width >= height else (other, low)


def described(request: MarkRequest) -> str:
    """The marked photo as history names it, in place of the picture."""
    named = ", ".join(f"{one.shape} {one.text}".strip() for one in request.marks)
    return f"the photo with marks drawn on it ({named})"


def failed_block() -> str:
    """What the model is told when nothing was drawn. Never why: it would repeat it."""
    return (
        "[The photo could not be marked this time. No picture was sent. Say so plainly and "
        "briefly, and describe in words where the thing is if you can.]"
    )


def sent_block() -> str:
    """What the model is told when a marked photo went out with no words of its own."""
    return (
        "[The marked photo has been sent to the chat above this reply. Do not ask to mark it "
        "again; say something short about it.]"
    )
