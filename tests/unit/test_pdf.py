"""A PDF is read in a process of its own, which a bad one cannot outlive.

None of these is a file built to break pypdf: what matters is what happens when
one does, so a stand-in worker hangs, dies or says nothing.
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pypdf.errors import LimitReachedError

from gptbot.core import pdf, pdf_worker
from gptbot.core.attachments import Attachment, Kind, extract_pdf
from gptbot.handlers import chat
from gptbot.llm import pdf_links
from tests.unit.test_attachments import blank_pdf, make_pdf


def stand_in(monkeypatch: pytest.MonkeyPatch, code: str, *, seconds: float = 20.0) -> None:
    monkeypatch.setattr(pdf, "WORKER", (sys.executable, "-I", "-c", code))
    monkeypatch.setattr(pdf, "MAX_SECONDS", seconds)


def hanging(note: Path) -> str:
    """A worker that writes down its process ID and never ends."""
    return (
        "import os, time\n"
        f"open({str(note)!r} + '.new', 'w').write(str(os.getpid()))\n"
        f"os.rename({str(note)!r} + '.new', {str(note)!r})\n"
        "while True: time.sleep(0.01)"
    )


def still_running(note: Path) -> bool:
    try:
        os.kill(int(note.read_text()), 0)
    except ProcessLookupError:
        return False
    return True


def many_pages(count: int, text: str) -> bytes:
    import io

    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for _ in range(count):
        writer.add_page(PdfReader(io.BytesIO(make_pdf(text))).pages[0])
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


class TestTheRealWorker:
    async def test_it_counts_every_page_and_stops_reading_once_it_has_enough(self) -> None:
        found = await pdf.read(many_pages(6, "FLAMINGO"), text_chars=12)
        assert found.count == 6
        # One character over, which is how a cut text is told from one that fits.
        assert found.text.startswith("FLAMINGO") and len(found.text) == 13

    async def test_asked_for_no_text_it_only_counts(self) -> None:
        assert await pdf.read(blank_pdf(pages=3), text_chars=0) == pdf.Pages(count=3, text="")

    async def test_a_file_that_is_no_pdf_is_not_called_too_much(self) -> None:
        with pytest.raises(pdf.PdfError) as caught:
            await pdf.read(b"not a pdf", text_chars=10)
        assert not caught.value.heavy

    async def test_past_the_memory_limit_it_says_so(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pdf, "MAX_MEMORY", 100 * 1024 * 1024)
        with pytest.raises(pdf.PdfError) as caught:
            await pdf.read(bytes(100 * 1024 * 1024), text_chars=10)
        assert caught.value.heavy

    def test_one_past_pypdfs_own_limit_is_too_much_rather_than_broken(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(data: bytes, text_chars: int) -> dict[str, object]:
            raise LimitReachedError("too many tokens")

        monkeypatch.setattr(pdf_worker, "read", refuse)
        assert pdf_worker.answer(b"x", 10)["heavy"] is True


class TestABadFile:
    async def test_one_that_never_ends_is_killed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        note = tmp_path / "pid"
        stand_in(monkeypatch, hanging(note), seconds=1.0)
        began = time.monotonic()
        result = await extract_pdf(make_pdf("hello"))
        assert time.monotonic() - began < 5
        assert result.error == "I could not read that PDF, it is too much for me to open"
        assert not still_running(note)

    async def test_a_cancelled_turn_leaves_nothing_running(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        note = tmp_path / "pid"
        stand_in(monkeypatch, hanging(note))
        turn = asyncio.create_task(pdf.read(b"x", text_chars=10))
        while not note.exists():  # noqa: ASYNC110 - written by another process
            await asyncio.sleep(0.01)
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        assert not still_running(note)

    async def test_one_that_takes_the_worker_down_is_an_error_not_a_crash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stand_in(monkeypatch, "import os; os.abort()")
        result = await extract_pdf(make_pdf("hello"))
        assert "could not read" in (result.error or "")

    async def test_a_linked_one_is_left_uncounted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stand_in(monkeypatch, "while True: pass", seconds=0.5)
        data = base64.b64encode(blank_pdf(pages=2)).decode()
        source = SimpleNamespace(media_type="application/pdf", data=data)
        fetched = SimpleNamespace(content=SimpleNamespace(source=source))
        assert await pdf_links.page_count(fetched) is None


async def test_the_worker_is_given_none_of_the_bots_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "not-for-the-worker")
    stand_in(
        monkeypatch,
        "import json, os; print(json.dumps({'pages': 1, 'text': ' '.join(os.environ.values())}))",
    )
    found = await pdf.read(b"x", text_chars=10)
    assert "not-for-the-worker" not in found.text


async def test_the_bot_carries_on_while_an_uploaded_pdf_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole way in, so a PDF cannot quietly go back to being read on the event loop."""
    stand_in(
        monkeypatch,
        "import json, time; time.sleep(0.5); print(json.dumps({'pages': 1, 'text': 'FLAMINGO'}))",
    )
    handle = MagicMock(download_as_bytearray=AsyncMock(return_value=bytearray(b"x")))
    message = MagicMock(photo=())
    message.get_bot.return_value.get_file = AsyncMock(return_value=handle)
    attachment = Attachment(Kind.PDF, "a.pdf", "application/pdf", 1)
    reading = asyncio.create_task(chat._read_attachment(message, attachment))
    ticks = 0
    while not reading.done():
        await asyncio.sleep(0.02)
        ticks += 1
    assert (await reading).text == "FLAMINGO"
    assert ticks >= 10
