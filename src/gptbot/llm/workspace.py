"""Files in Claude's sandbox: ones a person sends, and ones kept for a follow-up.

Phase 43, PROJECT_PLAN.md 5.29. Two things, both on Claude turns that run code:

- **An upload.** A spreadsheet, a Word file, slides, an archive or a long CSV
  goes into the sandbox whole, as a `container_upload` part on the current
  turn, and Claude opens it with code. No other model can, so any other
  attempt is sent UNOPENED_NOTE in its place.
- **A workspace.** The sandbox a file was made in, or sent to, is named again
  on the next turn, so "make the bars green" changes that file.

Probed 2026-12-16: naming a sandbox costs nothing on a turn that runs no code
and leaves the prompt cache alone, another Claude model can carry on in it, and
a file stays in it after its upload is deleted. One that is gone is not an
error: the request succeeds, every command in it fails, and the model tells the
chat that Python is broken. Hence `Workspace.lost`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from gptbot.chat.defuse import in_label

UPLOAD_PART = "container_upload"

# What an attempt that cannot open the file is told in its place. Beside a
# long CSV the turn carries the start of the text as well. The answer after a
# bot function gets it too, its tools being gone, so it must not make a failure
# of "here is a spreadsheet, remind me tomorrow".
UNOPENED_NOTE = (
    "[The whole file could not be opened for this answer. If the message needs something from "
    "it that is not shown above, say you could not open it this time and do not guess what it "
    "holds. If it does not need that, do not mention this.]"
)

# After the system prompt on every request that carries the code tool, so a first
# request has it as well as a follow-up, and it is read from the cache. The file
# editor's `view` hands a picture back as base64 text, about 1.3 tokens for
# every byte of it, read again by each step after (probed 2026-12-17: a 12,420
# byte PNG came back as 16,603 characters). claude_code_ran shows one opened.
CODE_RULE = (
    "When you run code, you cannot see a picture file in the sandbox, one you made included: "
    "the view command only returns its raw bytes as text. So never open, view, print or encode "
    "a picture or any other binary file there, and check its dimensions or size with code."
)

MAX_NAMES = 6
_UNSAFE = re.compile(r'[\x00-\x1f<>:"|?*\\/]+')


@dataclass(frozen=True)
class Workspace:
    """The sandbox a turn ran code in, as the API names it.

    `lost` says it was one named from an earlier turn and nothing would run in
    it, so it must not be named again.
    """

    container_id: str
    lost: bool = False


def upload_part(file_id: str) -> dict[str, Any]:
    """The content part that puts an uploaded file in the sandbox."""
    return {"type": UPLOAD_PART, "file_id": file_id}


def _is_upload(part: object) -> bool:
    return isinstance(part, dict) and part.get("type") == UPLOAD_PART


def without_uploads(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """`messages` with each upload replaced by UNOPENED_NOTE. The input is untouched."""
    copied: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(_is_upload(part) for part in content):
            message = {
                **message,
                "content": [
                    {"type": "text", "text": UNOPENED_NOTE} if _is_upload(part) else part
                    for part in content
                ],
            }
        copied.append(message)
    return copied


def safe_name(filename: str) -> str:
    """`filename` as the Files API takes it: its forbidden characters replaced, length capped."""
    cleaned = _UNSAFE.sub("_", filename).strip() or "file"
    stem, dot, extension = cleaned.rpartition(".")
    if len(cleaned) <= 120 or not dot:
        return cleaned[:120]
    return f"{stem[: 119 - len(extension)]}.{extension}"[-120:]


def workspace_note(names: Sequence[str]) -> str:
    """The line telling Claude which files it can still open, for the current turn only.

    Without it the model searched the chat's history for the file instead. It
    names the folders because a model that had to look ran `find /` first, every
    time, and one of six such turns hung on a command for five minutes
    (2026-12-16). Code run in one line leaves no script, and with none a model
    once recoloured a chart pixel by pixel, at four times the cost.
    "Otherwise ignore this" because it rides every turn of that person's for a
    day: probed, banter and a reminder request were answered as if it were not
    there.
    """
    listed = ", ".join(in_label(name) for name in names[:MAX_NAMES])
    return (
        f"[Files from earlier are still in your workspace: {listed}. They are under "
        "/files/input, /files/output and /tmp, with any script you left; look only there. When "
        "this message is about one of them, change or read it there with code, never by drawing "
        "a picture. To change a chart, rerun its script, or if none is left write it again from "
        "the data, never by editing the pixels. Otherwise ignore this]"
    )
