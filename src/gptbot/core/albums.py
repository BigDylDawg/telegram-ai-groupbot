"""Putting a Telegram album back together.

Telegram sends an album as one message per photo, sharing a `media_group_id`,
with the caption on one of them. Updates are handled one at a time, so the
photos after the first wait in the queue behind it: until 2026-12-16 a captioned
album in a group was answered from one photo, and an album in a direct chat got
a reply for each.

`Albums.gather` waits for the rest to arrive, reads them where they are in the
queue, and leaves them there: each is dropped as already answered when its turn
comes, so nothing else is reordered.

Only references to the photos are held, in memory, never the photos. An album
sent to the bot is kept a day, so a reply to one of its photos opens them all.
A photo nobody sent to the bot is kept a minute, which is what lets a caption
on the third photo find the first two, and then forgotten: the bot stores what
is addressed to it.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from telegram import Message, Update

from gptbot.core.attachments import Kind, classify
from gptbot.log import get_logger

log = get_logger(__name__)

KEEP_SECONDS = 24 * 3600.0
KEEP_UNADDRESSED_SECONDS = 60.0
MAX_ALBUMS = 100
# Telegram's own limit on an album.
MAX_ITEMS = 10

# The photos of an album usually arrive in one batch. Waited for until none has
# come for SETTLE, and never past PATIENCE: everyone else's messages wait too.
SETTLE_SECONDS = 1.0
PATIENCE_SECONDS = 5.0
POLL_SECONDS = 0.25


def is_image(message: Message) -> bool:
    """Whether a message is a photo, or an image sent as a file."""
    if message.photo:
        return True
    document = message.document
    return (
        document is not None
        and classify(document.file_name or "file", document.mime_type) is Kind.IMAGE
    )


def is_video(message: Message) -> bool:
    return bool(message.video or message.animation)


@dataclass
class Album:
    """The photos of one album seen so far, and how it has been used."""

    sender: int | None
    seen: float
    photos: dict[int, Message] = field(default_factory=dict)
    # Videos among them, which no model here can watch.
    videos: set[int] = field(default_factory=set)
    # Whether it was sent to the bot, so is worth keeping for a reply to it.
    addressed: bool = False

    @property
    def ordered(self) -> list[Message]:
        return [self.photos[key] for key in sorted(self.photos)][:MAX_ITEMS]


def _sender(message: Message) -> int | None:
    return message.from_user.id if message.from_user is not None else None


class Albums:
    """The albums seen lately, by chat and album ID. Lost on a restart."""

    def __init__(self, *, now: Callable[[], float] = time.monotonic) -> None:
        self._now = now
        self._albums: dict[tuple[int, str], Album] = {}

    def note(self, message: Message) -> Album | None:
        """Remember one photo or video of an album; None when it is not part of one."""
        if message.media_group_id is None or not (is_image(message) or is_video(message)):
            return None
        self._expire()
        key = (message.chat_id, message.media_group_id)
        album = self._albums.get(key)
        if album is None:
            while len(self._albums) >= MAX_ALBUMS:
                del self._albums[next(iter(self._albums))]
            album = self._albums[key] = Album(sender=_sender(message), seen=self._now())
            # By a timer as well as on use, so a quiet chat's are forgotten too.
            asyncio.get_running_loop().call_later(KEEP_UNADDRESSED_SECONDS + 1, self._expire)
        if is_image(message):
            album.photos[message.message_id] = message
        else:
            album.videos.add(message.message_id)
        return album

    def answered(self, message: Message) -> bool:
        """Whether this is one more photo of an album already answered.

        A PDF or other file in the album is not: those are read one by one.
        """
        album = self.find(message)
        return album is not None and album.addressed and is_image(message)

    def find(self, message: Message) -> Album | None:
        """The album a message is part of, if any of it is remembered."""
        self._expire()
        if message.media_group_id is None:
            return None
        return self._albums.get((message.chat_id, message.media_group_id))

    async def gather(self, message: Message, queue: object) -> tuple[Message, Album] | None:
        """The whole album `message` is part of, and the message to answer it as.

        The one with the caption, since it is what was asked; else `message`.
        """
        album = self.note(message)
        if album is None:
            return None
        album.addressed = True
        lead = message
        began = last = self._now()
        while True:
            for sibling in _waiting(queue, message):
                if sibling.message_id in album.photos or sibling.message_id in album.videos:
                    continue
                if self.note(sibling) is None:
                    continue  # A file that is no picture, answered in its own turn.
                last = self._now()
                if sibling.caption and not lead.caption:
                    lead = sibling
            now = self._now()
            if (
                len(album.photos) + len(album.videos) >= MAX_ITEMS
                or now - last >= SETTLE_SECONDS
                or now - began >= PATIENCE_SECONDS
            ):
                break
            await asyncio.sleep(POLL_SECONDS)
        log.info(
            "album_gathered",
            chat_id=message.chat_id,
            photos=len(album.photos),
            videos=len(album.videos),
            waited_ms=round((now - began) * 1000),
        )
        return lead, album

    def forget_chat(self, chat_id: int) -> None:
        """For /reset, and a group whose chat ID changed."""
        for key in [key for key in self._albums if key[0] == chat_id]:
            del self._albums[key]

    def forget_person(self, chat_id: int, user_id: int) -> None:
        """For /forgetme and an owner's /optout."""
        for key, album in list(self._albums.items()):
            if key[0] == chat_id and album.sender == user_id:
                del self._albums[key]

    def _expire(self) -> None:
        now = self._now()
        for key, album in list(self._albums.items()):
            keep = KEEP_SECONDS if album.addressed else KEEP_UNADDRESSED_SECONDS
            if now - album.seen > keep:
                del self._albums[key]


def _waiting(queue: object, message: Message) -> list[Message]:
    """The messages of the same album waiting in the bot's update queue.

    Everything is taken out and put back in the same order with no await
    between, so nothing can be added, lost or handled meanwhile. Put back
    before it is marked done, or the queue would count as empty for a moment
    and a shutdown waiting on it would go ahead.
    """
    if not isinstance(queue, asyncio.Queue):
        return []
    held: list[object] = []
    while not queue.empty():
        held.append(queue.get_nowait())
    for item in held:
        queue.put_nowait(item)
    for _ in held:
        queue.task_done()
    return [
        item.message
        for item in held
        if isinstance(item, Update)
        and item.message is not None
        and item.message.chat_id == message.chat_id
        and item.message.media_group_id == message.media_group_id
        and _sender(item.message) == _sender(message)
    ]
