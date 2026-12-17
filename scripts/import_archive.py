#!/usr/bin/env python3
"""Load a Telegram export of a group into the running bot's kept history (Phase 51).

    make import-archive FILE=result.zip          load it
    make import-archive FILE=result.zip DRY=1    count what would be loaded
    make import-archive FILE=result.zip SKIP=1,2 leave out these senders, by ID

Do the dry run first and look at the senders Telegram says nothing about: an
old bot among them would be loaded as a person, so leave it out with SKIP.

Telegram Desktop makes the file: Export chat history, format JSON, no media.
Reads the zip or the result.json inside it on this machine, and hands only the
text messages to the bot's container, where gptbot/archive_load.py decides
what is kept. Safe to run again with a newer export: what is already kept is
left alone, and nobody who had theirs deleted is brought back.

Standard library only. Reading an export takes several times its size in memory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def flat(text: object) -> str:
    """A message's text, which an export splits into plain and styled pieces."""
    if isinstance(text, str):
        return text
    if not isinstance(text, list):
        return ""
    return "".join(
        piece if isinstance(piece, str) else str(piece.get("text", "")) for piece in text
    )


def rows(export: dict[str, Any], skip: frozenset[str] = frozenset()) -> Iterator[dict[str, Any]]:
    """Every message a person wrote, as the loader reads them, but for `skip`'s."""
    for message in export["messages"]:
        sender = str(message.get("from_id") or "")
        text = flat(message.get("text")).strip()
        # A channel's or an anonymous admin's has no person to delete it for;
        # an inline bot's words are not the sender's.
        if message.get("type") != "message" or not sender.startswith("user"):
            continue
        if sender.removeprefix("user") in skip:
            continue
        if not text or message.get("via_bot") or text.startswith("/"):
            continue
        yield {
            "id": message["id"],
            "user": int(sender.removeprefix("user")),
            "name": message.get("from") or "",
            "at": int(message["date_unixtime"]),
            "text": text,
            "forwarded": "forwarded_from" in message,
        }


def read(path: Path) -> dict[str, Any]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as packed, packed.open("result.json") as file:
            found = json.load(file)
    else:
        found = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(found, dict) or "messages" not in found:
        raise SystemExit("That is not an export of one chat, in JSON.")
    if found.get("type") not in ("private_supergroup", "public_supergroup"):
        raise SystemExit(
            "Only a supergroup's export can be loaded: its message IDs are the chat's."
        )
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Load a Telegram export into the bot.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--dry", action="store_true", help="count, and keep nothing")
    parser.add_argument("--skip", default="", help="sender IDs to leave out, comma separated")
    parser.add_argument("--container", default="gptbot")
    args = parser.parse_args()
    skip = frozenset(args.skip.replace(" ", "").split(",")) - {""}
    if not all(one.isdigit() for one in skip):
        raise SystemExit("SKIP takes numeric sender IDs, separated by commas.")
    export = read(args.file)
    command = ["docker", "exec", "-i", args.container, "python", "-m", "gptbot.archive_load"]
    # An export leaves off the -100 a supergroup's ID starts with.
    command += ["--chat", f"-100{export['id']}", *(["--dry"] if args.dry else [])]
    with subprocess.Popen(  # noqa: S603
        command, stdin=subprocess.PIPE, text=True, encoding="utf-8"
    ) as loading:
        assert loading.stdin is not None
        try:
            for row in rows(export, skip):
                loading.stdin.write(json.dumps(row, ensure_ascii=False) + "\n")
            loading.stdin.close()
        except BrokenPipeError:
            pass  # It stopped, and has said why.
    return loading.returncode


if __name__ == "__main__":
    sys.exit(main())
