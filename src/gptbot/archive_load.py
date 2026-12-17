"""Loading a Telegram export into a chat's kept history, inside the bot's container.

Run by scripts/import_archive.py, which reads the export on the host and
writes one message a line here. Kept: what people wrote, in a chat on
ARCHIVE_CHAT_IDS. Left out: bots, anyone opted out, what someone had deleted
(/forgetme), and a message holding a key. An export does not say which senders
are bots, so Telegram is asked about each one once.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from telegram import Bot, User
from telegram.error import TelegramError

from gptbot.chat.archive import kept_text
from gptbot.chat.defuse import defuse
from gptbot.config import Settings
from gptbot.core.identity import brief
from gptbot.db import archive
from gptbot.db.session import Database

# Committed as it goes, so the running bot never waits long to write.
BATCH = 2000

Lookup = Callable[[int], Awaitable[User | None]]


@dataclass
class Loaded:
    """What became of an export's messages, by reason. Counts and IDs only."""

    read: int = 0
    added: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    # Senders Telegram would not say anything about, taken to be people.
    unknown: Counter[int] = field(default_factory=Counter)


async def load(
    database: Database, chat_id: int, lines: Iterable[str], lookup: Lookup, *, dry: bool = False
) -> Loaded:
    """Keep what may be kept of `lines`, each one message as JSON."""
    done = Loaded()
    async with database.session() as db:
        unwanted = await archive.unwanted(db, chat_id)
    known: dict[int, User | None] = {}
    waiting: list[dict[str, Any]] = []

    async def flush() -> None:
        if waiting and not dry:
            async with database.session() as db:
                done.added += await archive.add(db, waiting)
        elif waiting:
            done.added += len(waiting)
        waiting.clear()

    for line in lines:
        row = json.loads(line)
        done.read += 1
        user_id, sent = int(row["user"]), dt.datetime.fromtimestamp(row["at"], tz=dt.UTC)
        if user_id in unwanted:
            until = unwanted[user_id]
            if until is None or sent <= until:
                done.skipped["asked not to be kept"] += 1
                continue
        if user_id not in known:
            known[user_id] = await lookup(user_id)
        user = known[user_id]
        if user is not None and user.is_bot:
            done.skipped["bot"] += 1
            continue
        if user is None:
            done.unknown[user_id] += 1
        text = kept_text(row["text"], forwarded=bool(row.get("forwarded")))
        if text is None:
            done.skipped["held a key"] += 1
            continue
        name = defuse(" ".join(str(row["name"]).split()))[:200] or "Deleted account"
        waiting.append(
            {
                "chat_id": chat_id,
                "user_id": user_id,
                "speaker": brief(user) if user is not None else f"{name} (id {user_id})",
                "text": text,
                "telegram_message_id": int(row["id"]),
                "sent_at": sent,
            }
        )
        if len(waiting) >= BATCH:
            await flush()
    await flush()
    return done


def asking(bot: Bot, chat_id: int) -> Lookup:
    """Who a sender is, from the chat itself, people who have left included."""

    async def lookup(user_id: int) -> User | None:
        try:
            return (await bot.get_chat_member(chat_id, user_id)).user
        except TelegramError:
            return None

    return lookup


async def main(chat_id: int, *, dry: bool) -> int:
    settings = Settings()  # type: ignore[call-arg]
    if not dry and chat_id not in settings.archive_chat_ids:
        print("That chat is not on ARCHIVE_CHAT_IDS, so nothing was loaded.", file=sys.stderr)  # noqa: T201
        return 1
    database = Database(settings.database_url)
    try:
        async with Bot(settings.telegram_bot_token.get_secret_value()) as bot:
            done = await load(database, chat_id, sys.stdin, asking(bot, chat_id), dry=dry)
    finally:
        await database.aclose()
    said = [
        f"{done.read:,} messages read, {done.added:,} {'would be' if dry else ''} added".replace(
            "  ", " "
        )
    ]
    said += [f"  left out, {reason}: {count:,}" for reason, count in done.skipped.items()]
    if done.unknown:
        said.append("  senders Telegram says nothing about, kept as people:")
        said += [f"    {user}: {count:,}" for user, count in done.unknown.most_common()]
    print("\n".join(said))  # noqa: T201
    return 0


if __name__ == "__main__":
    arguments = argparse.ArgumentParser()
    arguments.add_argument("--chat", type=int, required=True)
    arguments.add_argument("--dry", action="store_true")
    given = arguments.parse_args()
    sys.exit(asyncio.run(main(given.chat, dry=given.dry)))
