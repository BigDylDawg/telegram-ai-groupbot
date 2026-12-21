"""Drawing with code: the picture Claude makes when the image model cannot be paid for.

No Claude model outputs an image. It can write an illustration as a web page
and photograph it with the browser in Anthropic's sandbox (Phase 45,
PROJECT_PLAN.md 5.31). Researched 2026-12-16 against Blender, which only runs
there as an upload and whose freely written scenes failed two times in three,
and a fixed renderer fed a scene as data, which looked plainer. Measured on
Opus 5.5 at medium effort, three pictures: 59 to 186 seconds, 6,000 to 18,200
output tokens, $0.17 to $0.46. On Opus 5.6 (2026-12-21), four more: 123 to 217
seconds, 13,000 to 24,500 tokens, $0.34 to $0.61. So it is the second choice,
never the first: the image model takes about ten seconds and does likeness and
paint, which this cannot.

It is a request of its own rather than code run inside the reply. A reply's
output budget is far smaller, and updates are handled one at a time, so a
drawing inside a turn would hold up every chat for minutes. The turn is told
the picture is on its way, and handlers/drawing.py sends it when it is done.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal

from gptbot.llm.image import ImageRequest

# Output, thinking included. A run that stops here is billed whole and draws
# nothing, so the instructions hold the program well under it. 20,000 until
# 2026-12-21, which Opus 5.6 spent whole on a detailed scene before running any
# code; scenes as detailed then took it up to 24,500, 8,800 of them thinking.
MAX_TOKENS = 32_000
# Medium, whatever /effort a chat chose: the one level measured.
EFFORT = "medium"
# The whole drawing, every resumed request included. Long enough to spend all of
# MAX_TOKENS at the slowest pace measured, 91 a second with the rendering in it:
# one stopped by the clock is billed and in no total.
TIMEOUT_SECONDS = 420.0

# Pixels for each shape generate_image offers (llm/image.py ASPECT_RATIOS).
SIZES: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1152, 864),
    "3:4": (864, 1152),
    "16:9": (1280, 720),
    "9:16": (720, 1280),
}

# "Never open the picture": the sandbox's viewer hands a PNG back as text, and
# one look at a finished picture cost 218,000 input tokens, $0.92 (2026-12-16).
INSTRUCTIONS = """\
Make a picture for a group chat of friends. What they asked for, between the lines:
---
{prompt}
---
Aim for something charming, well composed and finished that people would enjoy, not a diagram.

Draw it as an illustration with SVG and CSS in one HTML page, {width}x{height}, and screenshot \
it with headless Chromium: Node `playwright` is installed and \
`require('playwright').chromium.launch()` works. Fonts include Poppins, Lora, Inter and Noto \
Color Emoji. There is no internet. Keep the program in /tmp/drawing and save one PNG in \
$OUTPUT_DIR, named for what it shows.

You cannot see the result, so plan sizes, overlaps and contrast carefully, and never open or \
print the PNG or its data. Write the program in one go, at most 250 lines, with loops and small \
helper functions for anything repeated. Run it, fix it only if it errors, and finish with one \
short sentence."""


@dataclass(frozen=True)
class Drawn:
    """What one drawing came to. Billed whether or not it left a picture."""

    # The entry that drew, and the picture's Files API ID, or None without one.
    model: str
    file_id: str | None
    # The sandbox it was drawn in, so a reply to the picture can change it.
    container_id: str | None
    stopped: str | None
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    cost: float | None


# What became of asking for one. Only "started" draws anything.
Started = Literal["started", "busy", "limit"]
# Starts a drawing for the message being answered, without waiting for it.
# Built per turn by the handler, which knows the chat and what it has had today.
Drawer = Callable[[ImageRequest], Started]


@dataclass
class Order:
    """The picture a turn asked for: whether one was started, and when the turn is over."""

    # DRAWING_NOTE once one is, for the question the turn stores.
    note: str | None = None
    # Nothing about the picture is said before the reply to it is sent and
    # stored, or one that fails at once would apologise before "on its way".
    answered: asyncio.Event = field(default_factory=asyncio.Event)

    @asynccontextmanager
    async def turn(self) -> AsyncIterator[None]:
        """The part of the turn that asks and answers, however it ends."""
        try:
            yield
        finally:
            self.answered.set()


def instructions(request: ImageRequest) -> str:
    """The whole of what the drawing request says. Nothing of the conversation is in it."""
    width, height = SIZES[request.aspect_ratio]
    return INSTRUCTIONS.format(prompt=request.prompt, width=width, height=height)


def block(started: Started) -> str:
    """What the model is told once it has asked, for the answer it writes meanwhile."""
    if started == "started":
        return (
            "[The picture is being drawn now. It takes a few minutes and is sent to the chat by "
            "itself when it is done. Say briefly that it is on its way. Do not ask to make it "
            "again, and do not describe it as if it were finished.]"
        )
    if started == "busy":
        return (
            "[No new picture was started: one is still being drawn for this chat and is sent by "
            "itself when it is done. Say so briefly.]"
        )
    return (
        "[No picture was made: this chat has had as many as it can today. More can be made "
        "tomorrow. Say so plainly and briefly, and do not describe one as if it had been made.]"
    )


# How the stored question says what became of the picture it asked for, as a
# reminder's does (llm/reminder.py asked_note): with no sign that it was dealt
# with, the model would ask for it again on the next message.
DRAWING_NOTE = "[The picture this asked for is being drawn, and is sent by itself when done]"
SENT_NOTE = "[The picture this asked for was drawn and sent]"
FAILED_NOTE = "[The picture this asked for could not be drawn]"
NOTES = (DRAWING_NOTE, SENT_NOTE, FAILED_NOTE)


def without_note(content: str) -> str:
    """A stored question without what became of its picture, as it was asked."""
    for note in NOTES:
        content = content.removesuffix(f"\n\n{note}")
    return content


def settled(content: str, note: str) -> str:
    """A stored question saying `note`, in place of what it said before.

    A picture that was sent stays sent: a /retry that fails to draw a second
    one does not take the first off the screen.
    """
    if note == FAILED_NOTE and content.endswith(SENT_NOTE):
        return content
    return f"{without_note(content)}\n\n{note}"
