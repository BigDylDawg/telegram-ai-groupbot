"""Classifying and reading attachments."""

from __future__ import annotations

import base64
import io

import pytest

from gptbot.core.attachments import (
    MAX_DOCUMENT_PAGES,
    MAX_IMAGE_BYTES,
    MAX_TEXT_CHARS,
    Kind,
    classify,
    extract,
    extract_image,
    extract_pdf,
    extract_text,
)


class TestClassify:
    @pytest.mark.parametrize(
        ("filename", "mime"),
        [("photo.jpg", "image/jpeg"), ("x.png", "image/png"), ("x.webp", "image/webp")],
    )
    def test_images(self, filename: str, mime: str) -> None:
        assert classify(filename, mime) is Kind.IMAGE

    def test_pdf_by_mime(self) -> None:
        assert classify("report.pdf", "application/pdf") is Kind.PDF

    def test_pdf_by_extension_when_mime_is_generic(self) -> None:
        """Telegram often sends application/octet-stream regardless of content."""
        assert classify("report.pdf", "application/octet-stream") is Kind.PDF

    @pytest.mark.parametrize(
        "filename", ["notes.txt", "data.csv", "config.yaml", "main.py", "app.ts", "q.sql"]
    )
    def test_text_and_code_by_extension(self, filename: str) -> None:
        assert classify(filename, "application/octet-stream") is Kind.TEXT

    def test_text_by_mime(self) -> None:
        assert classify("whatever", "text/plain") is Kind.TEXT

    def test_extensionless_files_are_assumed_text(self) -> None:
        """Dockerfile and Makefile carry no extension but are plainly text."""
        assert classify("Dockerfile", None) is Kind.TEXT

    @pytest.mark.parametrize(
        ("filename", "mime"),
        [
            ("song.mp3", "audio/mpeg"),
            ("app.exe", "application/x-msdownload"),
        ],
    )
    def test_unsupported(self, filename: str, mime: str) -> None:
        assert classify(filename, mime) is Kind.UNSUPPORTED

    @pytest.mark.parametrize(
        "filename", ["scores.xlsx", "Essay.DOCX", "deck.pptx", "archive.zip", "site.tar.gz"]
    )
    def test_office_files_and_archives_go_to_the_sandbox(self, filename: str) -> None:
        assert classify(filename, "application/octet-stream") is Kind.SANDBOX


class TestExtractText:
    def test_plain_utf8(self) -> None:
        result = extract_text(b"hello world")
        assert result.ok
        assert result.text == "hello world"

    def test_invalid_bytes_are_replaced_not_fatal(self) -> None:
        """A log file with one bad byte should still be readable."""
        result = extract_text(b"good \xff\xfe bytes")
        assert result.ok
        assert "good" in (result.text or "")

    def test_empty_file_is_reported(self) -> None:
        result = extract_text(b"   \n  ")
        assert not result.ok
        assert "empty" in (result.error or "")

    def test_oversized_text_is_truncated_not_refused(self) -> None:
        result = extract_text(b"x" * (MAX_TEXT_CHARS * 2))
        assert result.ok
        assert result.truncated
        assert len(result.text or "") == MAX_TEXT_CHARS


class TestExtractImage:
    def test_produces_a_data_url(self) -> None:
        result = extract_image(b"\x89PNG fake", "image/png")
        assert result.ok
        assert (result.image_data_url or "").startswith("data:image/png;base64,")

    def test_round_trips_the_bytes(self) -> None:
        payload = b"some image bytes"
        url = extract_image(payload, "image/png").image_data_url or ""
        assert base64.b64decode(url.split(",", 1)[1]) == payload

    def test_oversized_image_is_refused(self) -> None:
        result = extract_image(b"x" * (MAX_IMAGE_BYTES + 1), "image/png")
        assert not result.ok
        assert "too large" in (result.error or "")

    def test_missing_mime_falls_back_to_jpeg(self) -> None:
        assert (extract_image(b"x", None).image_data_url or "").startswith("data:image/jpeg")


def make_pdf(text: str) -> bytes:
    """A genuinely valid single-page PDF with a correct xref table."""
    stream = f"BT /F1 16 Tf 20 100 Td ({text}) Tj ET".encode()
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 150]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length " + str(len(stream)).encode() + b">>stream\n" + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 " + str(len(objs) + 1).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        b"trailer<</Size "
        + str(len(objs) + 1).encode()
        + b"/Root 1 0 R>>\nstartxref\n"
        + str(xref_at).encode()
        + b"\n%%EOF\n"
    )
    return bytes(out)


class TestExtractPdf:
    async def test_text_is_pulled_out(self) -> None:
        result = await extract_pdf(make_pdf("The secret word is FLAMINGO."))
        assert result.ok
        assert "FLAMINGO" in (result.text or "")

    async def test_corrupt_pdf_is_reported_not_raised(self) -> None:
        result = await extract_pdf(b"this is definitely not a pdf")
        assert not result.ok
        assert "could not read" in (result.error or "")

    async def test_a_pdf_within_the_caps_is_kept_whole_beside_its_text(self) -> None:
        result = await extract_pdf(make_pdf("The secret word is FLAMINGO."))
        assert result.pages == 1
        assert (result.document_data_url or "").startswith("data:application/pdf;base64,")

    async def test_a_scan_within_the_caps_is_a_document_with_no_text(self) -> None:
        """Phase 25: a model that reads documents can see a scan, so it is not refused here."""
        result = await extract_pdf(blank_pdf(pages=2))
        assert result.ok
        assert result.text is None
        assert result.pages == 2
        assert result.document_data_url is not None

    async def test_a_scan_past_the_page_cap_is_refused_saying_why(self) -> None:
        """A scanned PDF has no text. Saying so beats letting the model invent one."""
        result = await extract_pdf(blank_pdf(pages=MAX_DOCUMENT_PAGES + 1))
        assert not result.ok
        assert f"{MAX_DOCUMENT_PAGES + 1} pages it is over {MAX_DOCUMENT_PAGES} pages" in (
            result.error or ""
        )

    async def test_a_large_scan_is_refused_for_its_size_not_its_pages(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("gptbot.core.attachments.MAX_DOCUMENT_BYTES", 10)
        result = await extract_pdf(blank_pdf(pages=2))
        assert not result.ok
        assert "over 0 MB" in (result.error or "")
        assert f"over {MAX_DOCUMENT_PAGES} pages" not in (result.error or "")

    async def test_past_the_page_cap_a_pdf_with_text_goes_as_text_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("gptbot.core.attachments.MAX_DOCUMENT_PAGES", 0)
        result = await extract_pdf(make_pdf("The secret word is FLAMINGO."))
        assert "FLAMINGO" in (result.text or "")
        assert result.document_data_url is None

    async def test_past_the_size_cap_a_pdf_goes_as_text_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("gptbot.core.attachments.MAX_DOCUMENT_BYTES", 10)
        result = await extract_pdf(make_pdf("The secret word is FLAMINGO."))
        assert result.text is not None
        assert result.document_data_url is None
        assert result.not_whole == "over 0 MB"


def blank_pdf(*, pages: int) -> bytes:
    """Pages with no text layer, as a scan reads to pypdf."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


async def test_extract_dispatches_by_kind() -> None:
    assert (await extract(Kind.TEXT, b"hi", "text/plain")).text == "hi"
    assert (await extract(Kind.IMAGE, b"x", "image/png")).image_data_url is not None
    assert not (await extract(Kind.UNSUPPORTED, b"x", "application/zip")).ok
