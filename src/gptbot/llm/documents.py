"""A PDF on the current turn, and the attempts that may not see it (Phase 25).

The handler puts a PDF on the current turn as an OpenRouter `file` part, the
way a photo rides as an `image_url` part, and the turn's text carries the
extracted text either way. The chain keeps the part on an attempt whose every
model can read a document and swaps it for `UNSEEN_NOTE` on any other, so no
fallback is lost. Probed 2026-11-25 (PROJECT_PLAN.md 5.16): gemini-4-carbon,
grok-4.7 and claude-opus-5-5 each read a page that was only an image.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

FILE_PART = "file"

# What an attempt that cannot read the file is told in its place. The text
# above it is the extracted text, or the line saying the PDF has none.
UNSEEN_NOTE = (
    "[The PDF itself could not be shown to you, only the text taken from it above. "
    "If it has none, say you cannot see what it shows.]"
)

# OpenRouter's PDF engine, pinned. Left to the default it falls back to a paid
# OCR engine on a model without native file input; this bot never sends one
# there, and pinning it keeps a mistake from costing money quietly.
NATIVE_PDF_PLUGIN: dict[str, Any] = {"id": "file-parser", "pdf": {"engine": "native"}}


def document_part(filename: str, data_url: str) -> dict[str, Any]:
    """The `file` content part carrying a PDF as a base64 data URL."""
    return {"type": FILE_PART, "file": {"filename": filename, "file_data": data_url}}


def has_document(messages: Sequence[dict[str, Any]]) -> bool:
    """Whether any message carries a file part."""
    return any(
        isinstance(part, dict) and part.get("type") == FILE_PART
        for message in messages
        if isinstance(content := message.get("content"), list)
        for part in content
    )


def without_documents(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """A copy of `messages`, each file part replaced by `UNSEEN_NOTE`. The input is untouched."""
    copied: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == FILE_PART for part in content
        ):
            message = {
                **message,
                "content": [
                    {"type": "text", "text": UNSEEN_NOTE}
                    if isinstance(part, dict) and part.get("type") == FILE_PART
                    else part
                    for part in content
                ],
            }
        copied.append(message)
    return copied


def text_of(content: object) -> str:
    """A message's text, its other parts left out: for estimating tokens, never base64."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""
