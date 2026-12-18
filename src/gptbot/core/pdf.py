"""Opening a PDF where it can do no harm (2026-12-18).

A PDF is a file somebody else made, and pypdf has had a long run of ways for one
to keep it busy for ever or fill the memory. Until this it was read on the event
loop, with no limit on either: one bad file would have stopped every reply until
a restart. A thread would not do, since nothing can stop one. So each file gets a
process of its own (core/pdf_worker.py), with a time and a memory limit, which is
killed when it runs out, and which is given none of the bot's environment.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from asyncio.subprocess import DEVNULL, PIPE
from dataclasses import dataclass

WORKER: tuple[str, ...] = (sys.executable, "-I", "-m", "gptbot.core.pdf_worker")

# Four ordinary PDFs of up to 126 pages took half a second at most, and 98 MB.
# Updates are handled one at a time, so everybody waits for a file this slow.
MAX_SECONDS = 20.0
# Linked PDFs are counted up to three at once (claude.MEASURED_PER_REQUEST).
MAX_MEMORY = 512 * 1024 * 1024


@dataclass(frozen=True)
class Pages:
    """What was read of a PDF: how many pages, and its text up to the limit asked for."""

    count: int
    text: str


class PdfError(Exception):
    """A PDF that could not be read. `heavy` when it ran into the time or memory limit."""

    def __init__(self, reason: str, *, heavy: bool = False) -> None:
        super().__init__(reason)
        self.heavy = heavy


async def read(data: bytes, *, text_chars: int) -> Pages:
    """A PDF's page count and opening text, or PdfError. `text_chars` 0 only counts.

    The text may be one character longer than asked, which says there was more.
    """
    limits = (str(MAX_MEMORY), str(int(MAX_SECONDS) + 10), str(text_chars))
    try:
        process = await asyncio.create_subprocess_exec(
            *WORKER, *limits, stdin=PIPE, stdout=PIPE, stderr=DEVNULL, env={}
        )
    except OSError as exc:
        raise PdfError(f"no worker: {type(exc).__name__}") from exc
    try:
        async with asyncio.timeout(MAX_SECONDS):
            out, _ = await process.communicate(data)
    except TimeoutError as exc:
        raise PdfError("ran out of time", heavy=True) from exc
    finally:
        # However this ends, a cancelled turn included, nothing is left running.
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    try:
        answer = json.loads(out)
    except ValueError as exc:
        # Nothing said: killed from outside, or crashed with no memory to say so.
        raise PdfError(f"worker ended with {process.returncode}", heavy=True) from exc
    if "error" in answer:
        raise PdfError(answer["error"], heavy=answer.get("heavy", False))
    return Pages(count=answer["pages"], text=answer["text"])
