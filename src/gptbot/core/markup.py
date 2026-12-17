"""Drawing marks on a photo (Phase 49). What to draw comes from llm/markup.py.

The photo is somebody's file, so it is opened as one of the four formats the
bot reads and no other, and refused past MAX_PIXELS before it is decoded.
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from typing import Protocol

from PIL import Image, ImageDraw, ImageFont, ImageOps

FORMATS = ("JPEG", "PNG", "WEBP", "GIF")
MAX_PIXELS = 50_000_000
# Telegram shows a photo at 1280 or 2560 pixels on its longest side and
# refuses one whose sides add up to more than 10,000.
MAX_SIDE = 2560
JPEG_QUALITY = 90

Box = tuple[float, float, float, float]
_RGB = {
    "red": (235, 30, 45),
    "yellow": (255, 214, 10),
    "green": (40, 190, 80),
    "blue": (30, 110, 245),
    "white": (255, 255, 255),
    "black": (20, 20, 20),
}


class Drawn(Protocol):
    @property
    def shape(self) -> str: ...
    @property
    def box(self) -> Box: ...
    @property
    def text(self) -> str: ...
    @property
    def color(self) -> str: ...


class MarkError(Exception):
    """The photo could not be opened, or is larger than is worth opening."""


def mark_up(
    data: bytes, marks: Sequence[Drawn], seen: Callable[[int, int], tuple[int, int]]
) -> bytes:
    """`data` with `marks` drawn on it, as a JPEG. Blocking: run it in a thread.

    `seen` gives the size the model saw a photo of some size at, which is what
    the boxes are measured in.
    """
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as opened:
            if opened.width * opened.height > MAX_PIXELS:
                raise MarkError("too large")
            # The way up the model saw it: a camera's rotation is only a tag.
            photo = ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise MarkError(str(exc)[:200]) from exc
    across, down = seen(photo.width, photo.height)
    photo.thumbnail((MAX_SIDE, MAX_SIDE))
    canvas = ImageDraw.Draw(photo)
    size = max(photo.width, photo.height)
    line = max(3, round(size / 220))
    font = ImageFont.load_default(max(14, round(size / 38)))
    taken: list[Box] = []
    tails: dict[int, tuple[float, float]] = {}
    scaled = [
        _inside(
            (
                one.box[0] * photo.width / across,
                one.box[1] * photo.height / down,
                one.box[2] * photo.width / across,
                one.box[3] * photo.height / down,
            ),
            photo.size,
        )
        for one in marks
    ]
    for place, (one, box) in enumerate(zip(marks, scaled, strict=True)):
        ink = _RGB.get(one.color, _RGB["red"])
        # A rim the other shade, so a mark shows on any background.
        rim = _RGB["white"] if sum(ink) < 450 else _RGB["black"]
        if one.shape == "arrow":
            others = [other for at, other in enumerate(scaled) if at != place and other != box]
            tails[place] = _arrow(canvas, box, others, photo.size, line, ink, rim)
        elif one.shape != "label":
            draw = canvas.ellipse if one.shape == "circle" else canvas.rectangle
            room = _around(box, line * 2, photo.size, round_it=one.shape == "circle")
            draw(_grown(room, line / 2), outline=rim, width=line * 2)
            draw(room, outline=ink, width=line)
    # Words last, so no mark is drawn over them.
    for place, (one, box) in enumerate(zip(marks, scaled, strict=True)):
        text = _drawable(one.text)
        if text:
            ink = _RGB.get(one.color, _RGB["red"])
            taken.append(
                _label(
                    canvas,
                    text,
                    box,
                    tails.get(place),
                    [*taken, *scaled],
                    photo.size,
                    font,
                    line,
                    ink,
                )
            )
    out = io.BytesIO()
    photo.save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def _inside(box: Box, size: tuple[int, int]) -> Box:
    """`box` kept within the photo and given some size, so it can always be drawn."""
    width, height = size
    x1, y1 = min(max(box[0], 0), width - 2), min(max(box[1], 0), height - 2)
    return (x1, y1, min(max(box[2], x1 + 1), width - 1), min(max(box[3], y1 + 1), height - 1))


def _grown(box: Box, by: float) -> Box:
    return (box[0] - by, box[1] - by, box[2] + by, box[3] + by)


def _around(box: Box, gap: float, size: tuple[int, int], *, round_it: bool) -> Box:
    """Where the outline goes: clear of the thing itself, and on the photo.

    An ellipse round a box of its own size cuts its corners off, so it gets
    some of them back.
    """
    wide, tall = box[2] - box[0], box[3] - box[1]
    extra = 0.06 if round_it else 0.0
    return _inside(
        (
            box[0] - wide * extra - gap,
            box[1] - tall * extra - gap,
            box[2] + wide * extra + gap,
            box[3] + tall * extra + gap,
        ),
        size,
    )


def _arrow(
    canvas: ImageDraw.ImageDraw,
    box: Box,
    others: Sequence[Box],
    size: tuple[int, int],
    line: int,
    ink: tuple[int, int, int],
    rim: tuple[int, int, int],
) -> tuple[float, float]:
    """An arrow to the thing, from whichever corner has the most open space. Its tail."""
    middle = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    length = max(size) * 0.13

    def ends(angle: float) -> tuple[tuple[float, float], tuple[float, float]]:
        # Just short of a small thing's middle, and well inside a large one.
        edge = math.hypot(
            math.cos(angle) * (box[2] - box[0]) / 2, math.sin(angle) * (box[3] - box[1]) / 2
        )
        off = min(edge * 0.8, max(size) * 0.04)
        along = (math.cos(angle), math.sin(angle))
        tip = (middle[0] + along[0] * off, middle[1] + along[1] * off)
        return tip, (tip[0] + along[0] * length, tip[1] + along[1] * length)

    def cost(angle: float) -> float:
        _, (x, y) = ends(angle)
        outside = not (0 <= x <= size[0] and 0 <= y <= size[1])
        on_others = sum(one[0] <= x <= one[2] and one[1] <= y <= one[3] for one in others)
        # Then towards the middle of the photo, where there is room.
        return (
            outside * 100
            + on_others * 10
            + math.dist((x, y), (size[0] / 2, size[1] / 2)) / (sum(size))
        )

    corners = [math.atan2(0.7 * down, across) for across in (1, -1) for down in (1, -1)]
    angle = min(corners, key=cost)
    tip, tail = ends(angle)
    head = line * 5
    for extra, color in ((line, rim), (0, ink)):
        reach = head + extra * 1.5
        back = (tip[0] + math.cos(angle) * head * 0.8, tip[1] + math.sin(angle) * head * 0.8)
        canvas.line([tail, back], fill=color, width=line * 2 + extra)
        start = (tip[0] - math.cos(angle) * extra, tip[1] - math.sin(angle) * extra)
        canvas.polygon(
            [
                start,
                *(
                    (
                        start[0] + math.cos(angle + turn) * reach,
                        start[1] + math.sin(angle + turn) * reach,
                    )
                    for turn in (0.5, -0.5)
                ),
            ],
            fill=color,
        )
    return tail


def _drawable(text: str) -> str:
    """What the built-in font has letters for. The image ships with no other."""
    return "".join(char for char in text if char.isprintable() and ord(char) < 0x180).strip()


def _label(
    canvas: ImageDraw.ImageDraw,
    text: str,
    box: Box,
    tail: tuple[float, float] | None,
    taken: Sequence[Box],
    size: tuple[int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    line: int,
    ink: tuple[int, int, int],
) -> Box:
    """Write `text` beside `box`, or at the end of its arrow, where it covers least."""
    left, top, right, bottom = canvas.textbbox((0, 0), text, font=font)
    pad = line * 2
    wide, tall = right - left + pad * 2, bottom - top + pad * 2
    gap = line * 4
    middle = (box[0] + box[2]) / 2 - wide / 2
    level = (box[1] + box[3]) / 2 - tall / 2
    spots = [
        (middle, box[1] - gap - tall),
        (middle, box[3] + gap),
        (box[2] + gap, level),
        (box[0] - gap - wide, level),
    ]

    def placed(x: float, y: float) -> Box:
        x = min(max(x, 0), max(size[0] - wide, 0))
        y = min(max(y, 0), max(size[1] - tall, 0))
        return (x, y, x + wide, y + tall)

    if tail is not None:
        # An arrow's words go at its tail, which was put in open space.
        spot = placed(tail[0] - wide / 2, tail[1] - tall / 2)
    else:
        # The first place that covers the fewest of the things marked and the
        # words already written.
        places = [placed(x, y) for x, y in spots]
        spot = min(places, key=lambda one: sum(_overlap(one, other) for other in taken))
    canvas.rounded_rectangle(spot, radius=pad, fill=ink)
    words = _RGB["white"] if sum(ink) < 450 else _RGB["black"]
    canvas.text((spot[0] + pad - left, spot[1] + pad - top), text, font=font, fill=words)
    return spot


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
