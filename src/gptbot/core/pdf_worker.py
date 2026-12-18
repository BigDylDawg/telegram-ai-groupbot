"""Reads one PDF in a process of its own, for core/pdf.py.

Run as `python -m gptbot.core.pdf_worker <memory bytes> <cpu seconds> <text
characters>`, the file on stdin and one line of JSON on stdout: its page count and
the opening of its text, or why it could not be read. Imports nothing of the bot's,
so nothing else can write to stdout and a start costs a tenth of a second.
"""

from __future__ import annotations

import io
import json
import resource
import sys
from typing import Any


def read(data: bytes, text_chars: int) -> dict[str, Any]:
    """The page count, and text up to one character past `text_chars`.

    One past, so the caller can tell a text that was cut from one that just fits.
    Pages after that are never read: a 126 page booklet took 11 seconds to read
    whole, and a quarter of one for the part that is kept.
    """
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    size = 0
    for page in reader.pages if text_chars else ():
        text = page.extract_text() or ""
        if not text.strip():
            continue
        size += len(text) + (2 if parts else 0)
        parts.append(text)
        if size > text_chars:
            break
    return {"pages": len(reader.pages), "text": "\n\n".join(parts)[: text_chars + 1]}


def answer(data: bytes, text_chars: int) -> dict[str, Any]:
    """What was read, or why nothing was. `heavy` is a file that asks too much, not a broken one."""
    try:
        return read(data, text_chars)
    except MemoryError:
        return {"error": "MemoryError", "heavy": True}
    except Exception as exc:  # noqa: BLE001 - pypdf raises a wide variety
        # LimitReachedError is pypdf's own ceiling on one stream.
        kind = type(exc).__name__
        return {"error": f"{kind}: {exc}"[:200], "heavy": kind == "LimitReachedError"}


def main() -> None:
    memory, seconds, text_chars = (int(value) for value in sys.argv[1:4])
    # Before pypdf is imported. The processor limit is only for a worker whose
    # parent died: the parent's own clock is the one that is meant to run out.
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    try:
        said = answer(sys.stdin.buffer.read(), text_chars)
    except MemoryError:
        # The file alone was too much to take in.
        said = {"error": "MemoryError", "heavy": True}
    sys.stdout.write(json.dumps(said))


if __name__ == "__main__":
    main()
