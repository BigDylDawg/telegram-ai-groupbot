"""Turning a Telegram attachment into something a model can read.

Three routes, chosen by what the file actually is:

- **Images** go to the model as an image, which only some models accept. The
  chain is filtered to those before the request is made.
- **PDFs** are extracted to text locally, and since Phase 25 (2026-11-25) one
  of up to `MAX_DOCUMENT_PAGES` pages is also kept whole, as a data URL, for
  the models that can read a document: they see scans, charts and tables. The
  chain decides per attempt which gets the file (`ModelChain.reading_files`);
  every model reads the extracted text, so no fallback is lost. Until then
  only the text went, because native input on its own would have cut the
  chain down to the models that accept files.
- **Text-like files** are decoded and embedded directly.

- **Spreadsheets, Office files and archives** are kept as they are, for
  Claude to open with code in its sandbox (Phase 43), since no model reads
  one from a prompt. Text too long to embed is kept whole for it as well.

Anything else is refused by name, rather than silently ignored.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import Enum

from gptbot.core import pdf
from gptbot.log import get_logger

log = get_logger(__name__)

# Telegram's Bot API will not serve a file larger than this, so there is no
# point attempting a download beyond it.
TELEGRAM_MAX_DOWNLOAD = 20 * 1024 * 1024

# Extracted text is capped so one large file cannot crowd out the entire
# prompt. Roughly 10k tokens at the measured 2.4 characters per token.
MAX_TEXT_CHARS = 24_000

# A PDF is sent whole to the models that can read one only up to these. 50
# pages is the owner's cap (2026-11-25): about 80,000 tokens on Opus at the
# 1,600 a page measured, $0.32 at Opus 5.5's $4 per million, and 30,000 on
# gemini-4-carbon at 600, $0.06 on its flex tier and $0.12 on standard at the
# 2026-12-01 prices. Base64 adds a third to the bytes, and a request has to
# stay well under the APIs' limits.
MAX_DOCUMENT_PAGES = 50
MAX_DOCUMENT_BYTES = 15 * 1024 * 1024

# Base64 inflates by about a third, and a very large image costs a lot of
# tokens for little gain, so images are refused above this.
MAX_IMAGE_BYTES = 8 * 1024 * 1024

TEXT_MIME_PREFIXES = ("text/",)
TEXT_MIME_EXACT = {
    "application/json",
    "application/xml",
    "application/x-yaml",
    "application/yaml",
    "application/toml",
    "application/javascript",
    "application/x-sh",
    "application/csv",
}
TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".rst",
    ".log",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".env",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".sh",
    ".bash",
    ".zsh",
    ".sql",
    ".html",
    ".css",
    ".scss",
    ".xml",
    ".dockerfile",
    ".gitignore",
    ".diff",
    ".patch",
}


# What Claude's sandbox opens with code: pandas, openpyxl, python-docx and
# python-pptx are installed there, with unzip, tar and 7z. By name, not MIME
# type, which Telegram's clients send in too many forms for these.
SANDBOX_EXTENSIONS = {
    ".xlsx",
    ".xlsm",
    ".xls",
    ".ods",
    ".docx",
    ".odt",
    ".pptx",
    ".zip",
    ".tar",
    ".tgz",
    ".gz",
    ".7z",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".parquet",
    ".ipynb",
}


class Kind(Enum):
    IMAGE = "image"
    PDF = "pdf"
    TEXT = "text"
    # Opened with code in Claude's sandbox, and by nothing else.
    SANDBOX = "sandbox"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class Attachment:
    """A file the user sent, before it has been read."""

    kind: Kind
    filename: str
    mime_type: str | None
    size: int | None


@dataclass(frozen=True)
class Extracted:
    """The readable form of an attachment.

    One of `text`, `image_data_url` and `document_data_url` is set at least,
    unless the attachment could not be read at all, in which case `error`
    explains why. A PDF may carry both its text and, within the caps, itself
    (`document_data_url`); a scan carries only itself.
    """

    text: str | None = None
    image_data_url: str | None = None
    error: str | None = None
    truncated: bool = False
    document_data_url: str | None = None
    # A PDF's page count, for the turn to say.
    pages: int | None = None
    # Why a PDF is not sent whole ("over 50 pages", "over 15 MB"), or None.
    not_whole: str | None = None
    # The file's own bytes, for the sandbox: a SANDBOX kind, whose only form
    # this is, or text that `truncated` cut.
    whole: bytes | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def classify(filename: str, mime_type: str | None) -> Kind:
    """Decide how to handle a file, from its type and then its name."""
    name = filename.lower()
    mime = (mime_type or "").lower()

    if mime.startswith("image/"):
        return Kind.IMAGE
    if mime == "application/pdf" or name.endswith(".pdf"):
        return Kind.PDF
    if mime.startswith(TEXT_MIME_PREFIXES) or mime in TEXT_MIME_EXACT:
        return Kind.TEXT

    # Telegram often reports application/octet-stream for source code, so the
    # extension is the more reliable signal once the MIME type says nothing.
    dot = name.rfind(".")
    if dot != -1 and name[dot:] in TEXT_EXTENSIONS:
        return Kind.TEXT
    if dot != -1 and name[dot:] in SANDBOX_EXTENSIONS:
        return Kind.SANDBOX
    if "." not in name.rsplit("/", 1)[-1] and mime in {"", "application/octet-stream"}:
        # Extensionless files like Dockerfile or Makefile are usually text.
        return Kind.TEXT
    return Kind.UNSUPPORTED


def extract_text(data: bytes) -> Extracted:
    """Decode a text file, replacing anything undecodable rather than failing."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
        log.info("attachment_decoded_with_replacements")

    if not text.strip():
        return Extracted(error="that file appears to be empty")

    if len(text) > MAX_TEXT_CHARS:
        return Extracted(text=text[:MAX_TEXT_CHARS], truncated=True, whole=data)
    return Extracted(text=text)


async def extract_pdf(data: bytes) -> Extracted:
    """Pull text out of a PDF locally, and keep the file itself when it is within the caps.

    Read in a process of its own (core/pdf.py), since a bad file can hang one.

    A PDF of scanned pages carries no text layer, so extraction returns
    nothing. Within the caps that is still a document a model may read; past
    them it is refused plainly, rather than sending the model an empty
    document and letting it invent an answer. Whether any model this turn can
    read the document is the caller's question.
    """
    try:
        found = await pdf.read(data, text_chars=MAX_TEXT_CHARS)
    except pdf.PdfError as exc:
        log.warning("pdf_extract_failed", error=str(exc), heavy=exc.heavy)
        why = "it is too much for me to open" if exc.heavy else "it may be corrupt or encrypted"
        return Extracted(error=f"I could not read that PDF, {why}")

    count = found.count
    not_whole = None
    if count > MAX_DOCUMENT_PAGES:
        not_whole = f"over {MAX_DOCUMENT_PAGES} pages"
    elif len(data) > MAX_DOCUMENT_BYTES:
        not_whole = f"over {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB"
    document = None
    if not_whole is None:
        document = f"data:application/pdf;base64,{base64.b64encode(data).decode('ascii')}"
    text = found.text
    if not text.strip():
        if document is not None:
            return Extracted(document_data_url=document, pages=count)
        return Extracted(
            error=(
                f"that PDF has no text I can read, and at {count} pages it is {not_whole}, "
                "more than I can look at page by page"
            )
        )

    truncated = len(text) > MAX_TEXT_CHARS
    return Extracted(
        text=text[:MAX_TEXT_CHARS],
        truncated=truncated,
        document_data_url=document,
        pages=count,
        not_whole=not_whole,
    )


def extract_image(data: bytes, mime_type: str | None) -> Extracted:
    """Encode an image as a data URL for the API's image_url content part."""
    if len(data) > MAX_IMAGE_BYTES:
        return Extracted(error="that image is too large for me to look at")
    mime = mime_type if (mime_type or "").startswith("image/") else "image/jpeg"
    encoded = base64.b64encode(data).decode("ascii")
    return Extracted(image_data_url=f"data:{mime};base64,{encoded}")


async def extract(kind: Kind, data: bytes, mime_type: str | None) -> Extracted:
    if kind is Kind.IMAGE:
        return extract_image(data, mime_type)
    if kind is Kind.PDF:
        return await extract_pdf(data)
    if kind is Kind.TEXT:
        return extract_text(data)
    if kind is Kind.SANDBOX:
        if not data:
            return Extracted(error="that file appears to be empty")
        return Extracted(whole=data)
    return Extracted(error="I cannot read that kind of file")
