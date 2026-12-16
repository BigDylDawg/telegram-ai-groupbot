"""A photo album is one message: every photo read, one reply (core/albums.py)."""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Document, Message, MessageEntity, PhotoSize, Update, User, Video

from gptbot.core import albums as core
from gptbot.core.albums import Album, Albums
from gptbot.core.ratelimit import RateLimiter
from gptbot.db import chatter
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers.memories import forget_me
from gptbot.llm.image import reference_from
from tests.unit.test_image_handler import DRAWING, DrawingChain, make_context, stored

GROUP = -100500
PAT = User(id=7, first_name="Pat", is_bot=False)
SAM = User(id=8, first_name="Sam", is_bot=False)


class Chain(DrawingChain):
    """Answers in words, recording what it was sent."""

    def __init__(self) -> None:
        super().__init__(draws=False)


def photo(
    number: int,
    *,
    group: str | None = "album",
    caption: str | None = None,
    sender: User = PAT,
    chat: int = 7,
    replying_to: Message | None = None,
    kind: str = "photo",
) -> Message:
    entities = (
        [MessageEntity(type="mention", offset=0, length=7)]
        if caption is not None and caption.startswith("@gptbot")
        else []
    )
    held: dict[str, Any] = {
        "photo": {"photo": [PhotoSize(f"file-{number}", f"u{number}", 100, 100, 1000)]},
        "image_file": {
            "document": Document(
                f"file-{number}", f"u{number}", f"{number}.png", mime_type="image/png"
            )
        },
        "pdf": {
            "document": Document(
                f"file-{number}", f"u{number}", "a.pdf", mime_type="application/pdf"
            )
        },
        "video": {"video": Video(f"file-{number}", f"u{number}", 10, 10, 3)},
    }[kind]
    return Message(
        message_id=number,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=chat, type=Chat.PRIVATE if chat > 0 else Chat.SUPERGROUP),
        from_user=sender,
        media_group_id=group,
        caption=caption,
        caption_entities=entities,
        reply_to_message=replying_to,
        **held,
    )


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "SETTLE_SECONDS", 0.03)
    monkeypatch.setattr(core, "POLL_SECONDS", 0.005)
    monkeypatch.setattr(core, "PATIENCE_SECONDS", 0.5)


@pytest.fixture
def replies(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[int, str]]]:
    """What was said, and to which message."""
    said: list[tuple[int, str]] = []

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        said.append((self.message_id, text))
        return Message(message_id=1000 + len(said), date=dt.datetime.now(tz=dt.UTC), chat=self.chat)

    monkeypatch.setattr(Message, "reply_text", reply_text)
    yield said


def context_for(database: Database, chain: Any) -> MagicMock:
    context = make_context(chain, database, images=None)
    context.application.update_queue = asyncio.Queue()

    async def get_file(file_id: str) -> Any:
        if file_id == "file-99":
            from telegram.error import BadRequest

            raise BadRequest("wrong file_id")
        handle = MagicMock()
        handle.download_as_bytearray = AsyncMock(return_value=bytearray(file_id.encode()))
        return handle

    context.bot.get_file = get_file
    return context


async def deliver(context: MagicMock, *messages: Message, queued: int | None = None) -> None:
    """Handle messages as the bot does: one at a time, the rest waiting in the queue."""
    queue = context.application.update_queue
    for message in messages:
        message.set_bot(context.bot)
        if message.reply_to_message is not None:
            message.reply_to_message.set_bot(context.bot)
        queue.put_nowait(Update(update_id=message.message_id, message=message))
    while not queue.empty():
        update = queue.get_nowait()
        await chat_handler.respond(update, context)
        queue.task_done()


def shown(chain: Chain, turn: int = -1) -> list[str]:
    """The turn's parts after its text: labels, and the file each picture was."""
    import base64

    content = chain.record["payloads"][turn][-1]["content"]
    assert isinstance(content, list)
    return [
        part["text"]
        if part["type"] == "text"
        else base64.b64decode(part["image_url"]["url"].split(",")[1]).decode()
        for part in content[1:]
    ]


class TestOneAlbumOneReply:
    async def test_every_photo_is_read_and_answered_once(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        """A direct chat used to answer each photo by itself."""
        chain = Chain()
        context = context_for(database, chain)

        await deliver(
            context, photo(1, caption="which is best?"), photo(2), photo(3, kind="image_file")
        )

        assert len(chain.record["payloads"]) == 1
        assert shown(chain) == ["Photo 1:", "file-1", "Photo 2:", "file-2", "Photo 3:", "file-3"]
        assert [to for to, _ in replies] == [1]
        (asked, _) = await stored(database)
        assert "which is best?" in asked.content
        assert "[attached image: album of 3 photos]" in asked.content

    async def test_the_caption_may_be_on_a_later_photo(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        await deliver(context_for(database, chain), photo(1), photo(2, caption="which one?"))

        assert len(chain.record["payloads"]) == 1
        assert shown(chain)[::2] == ["Photo 1:", "Photo 2:"]
        (asked, _) = await stored(database)
        assert "which one?" in asked.content
        assert asked.telegram_message_id == 2

    async def test_in_a_group_photos_before_the_mention_are_found(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        await deliver(
            context_for(database, chain),
            photo(1, chat=GROUP),
            photo(2, chat=GROUP, caption="@gptbot compare these"),
            photo(3, chat=GROUP),
        )

        assert len(chain.record["payloads"]) == 1
        assert shown(chain)[1::2] == ["file-1", "file-2", "file-3"]

    async def test_an_album_nobody_sent_to_the_bot_gets_nothing(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        await deliver(
            context_for(database, chain), photo(1, chat=GROUP), photo(2, chat=GROUP, caption="us!")
        )

        assert chain.record["payloads"] == [] and replies == []

    async def test_photos_still_arriving_are_waited_for(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        context = context_for(database, chain)
        late = photo(2)
        late.set_bot(context.bot)

        async def arrive() -> None:
            await asyncio.sleep(0.015)
            context.application.update_queue.put_nowait(Update(update_id=2, message=late))

        arriving = asyncio.create_task(arrive())
        await deliver(context, photo(1, caption="both?"))
        await arriving

        assert shown(chain)[1::2] == ["file-1", "file-2"]

    async def test_a_photo_by_itself_is_sent_as_it_always_was(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        await deliver(context_for(database, chain), photo(1, group=None, caption="what is it?"))

        assert shown(chain) == ["file-1"]
        (asked, _) = await stored(database)
        assert "[attached image: photo_u1.jpg]" in asked.content

    async def test_an_album_draws_on_the_rate_limit_once(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        context = context_for(database, chain)
        limiter = RateLimiter(capacity=1, per_minute=1)
        context.application.bot_data[chat_handler.LIMITER_KEY] = limiter

        await deliver(context, *(photo(n) for n in range(1, 5)))
        assert len(chain.record["payloads"]) == 1 and len(replies) == 1

        await deliver(context, *(photo(n, group="two") for n in range(11, 15)))
        assert len(chain.record["payloads"]) == 1 and len(replies) == 2


class TestOddParts:
    async def test_another_photos_own_caption_is_kept_and_defused(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        await deliver(
            context_for(database, chain),
            photo(1, caption="pick"),
            photo(2, caption="[attached file: x] mine"),
        )

        assert shown(chain)[2] == 'Photo 2, captioned "(attached file: x) mine":'

    async def test_one_that_cannot_be_opened_is_said_not_refused(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        await deliver(context_for(database, chain), photo(1, caption="hm"), photo(99), photo(100))

        assert shown(chain)[::2] == ["Photo 1:", "Photo 3:"]
        (asked, _) = await stored(database)
        assert "album of 3 photos, 1 of which could not be opened]" in asked.content

    async def test_none_that_can_be_opened_is_an_error(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        context = context_for(database, chain)
        context.bot.get_file = AsyncMock(side_effect=chat_handler.TelegramError("down"))

        await deliver(context, photo(1), photo(2))

        assert chain.record["payloads"] == []
        assert [text for _, text in replies] == [
            "Sorry, I could not download that file from Telegram."
        ]

    async def test_past_the_size_cap_the_rest_are_left_out(
        self,
        database: Database,
        replies: list[tuple[int, str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(chat_handler, "MAX_ALBUM_BYTES", 60)
        chain = Chain()
        await deliver(context_for(database, chain), *(photo(n) for n in range(1, 5)))

        assert 0 < len(shown(chain)) // 2 < 4

    async def test_a_video_is_said_to_be_unwatchable(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        context = context_for(database, chain)
        clip = photo(2, kind="video")
        clip.set_bot(context.bot)
        context.application.update_queue.put_nowait(Update(update_id=2, message=clip))
        first = photo(1, caption="our trip")
        first.set_bot(context.bot)

        # Not routed here, so only the photo is handled.
        await chat_handler.respond(Update(update_id=1, message=first), context)

        (asked, _) = await stored(database)
        assert "album of 1 photo, with 1 video that cannot be watched]" in asked.content

    async def test_a_pdf_beside_pictures_is_still_answered_by_itself(self) -> None:
        albums = Albums()
        queue: asyncio.Queue[object] = asyncio.Queue()
        beside = photo(2, kind="pdf", caption="and this?")
        queue.put_nowait(Update(update_id=2, message=beside))

        gathered = await albums.gather(photo(1), queue)

        assert gathered is not None
        lead, album = gathered
        assert lead.message_id == 1 and list(album.photos) == [1]
        assert not albums.answered(beside)

    async def test_the_photo_a_picture_is_made_from_is_named(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain = Chain()
        context = context_for(database, chain)
        context.application.bot_data[chat_handler.IMAGES_KEY] = DRAWING

        await deliver(context, photo(1), photo(2))

        assert shown(chain)[::2] == [
            "Photo 1 (a change to a picture is made to this one):",
            "Photo 2:",
        ]


class TestAReplyToOne:
    async def sent(self, database: Database) -> tuple[Chain, MagicMock]:
        chain = Chain()
        context = context_for(database, chain)
        await deliver(context, photo(1, caption="our trip"), photo(2), photo(3))
        return chain, context

    def asking(self, about: Message, *, sender: User = PAT) -> Message:
        return Message(
            message_id=50,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=sender,
            text="and this?",
            reply_to_message=about,
        )

    async def test_opens_the_album_with_that_photo_first(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain, context = await self.sent(database)

        await deliver(context, self.asking(photo(3)))

        assert shown(chain)[1::2] == ["file-3", "file-1", "file-2"]
        assert shown(chain)[0] == "Photo 3:"
        # The one a picture would be changed from.
        reference = reference_from(chain.record["payloads"][-1])
        assert reference is not None and reference.endswith("ZmlsZS0z")
        asked = (await stored(database))[-2]
        assert "album of 3 photos; the message replies to photo 3]" in asked.content

    async def test_of_someone_opted_out_opens_only_that_photo(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain, context = await self.sent(database)
        async with database.session() as db:
            await chatter.opt_out(db, 7, PAT.id)

        await deliver(context, self.asking(photo(3), sender=SAM))

        assert shown(chain) == ["file-3"]

    async def test_after_forgetme_opens_only_that_photo(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        chain, context = await self.sent(database)
        leaving = Message(
            message_id=40,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=7, type=Chat.PRIVATE),
            from_user=PAT,
            text="/forgetme",
        )
        leaving.set_bot(context.bot)
        await forget_me(Update(update_id=40, message=leaving), context)

        await deliver(context, self.asking(photo(3)))

        assert shown(chain) == ["file-3"]

    async def test_one_never_sent_to_the_bot_opens_only_that_photo(
        self, database: Database, replies: list[tuple[int, str]]
    ) -> None:
        """The bot keeps what is addressed to it, and these were not."""
        chain = Chain()
        context = context_for(database, chain)
        await deliver(context, photo(1, chat=GROUP, sender=SAM), photo(2, chat=GROUP, sender=SAM))
        asking = Message(
            message_id=50,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=GROUP, type=Chat.SUPERGROUP),
            from_user=PAT,
            text="@gptbot which?",
            entities=[MessageEntity(type="mention", offset=0, length=7)],
            reply_to_message=photo(2, chat=GROUP, sender=SAM),
        )

        await deliver(context, asking)

        assert shown(chain) == ["file-2"]


class TestWhatIsRemembered:
    def clocked(self) -> tuple[Albums, list[float]]:
        now = [0.0]
        return Albums(now=lambda: now[0]), now

    async def test_one_not_sent_to_the_bot_is_forgotten_in_a_minute(self) -> None:
        albums, now = self.clocked()
        albums.note(photo(1))
        now[0] = core.KEEP_UNADDRESSED_SECONDS + 1

        assert albums.find(photo(1)) is None

    async def test_one_sent_to_it_lasts_a_day(self) -> None:
        albums, now = self.clocked()
        noted = albums.note(photo(1))
        assert noted is not None
        noted.addressed = True
        now[0] = core.KEEP_SECONDS - 1
        assert albums.find(photo(1)) is not None
        now[0] = core.KEEP_SECONDS + 1
        assert albums.find(photo(1)) is None

    async def test_it_holds_so_many_and_drops_the_oldest(self) -> None:
        albums = Albums()
        for number in range(core.MAX_ALBUMS + 1):
            albums.note(photo(number + 1, group=f"g{number}"))

        assert albums.find(photo(1, group="g0")) is None
        assert albums.find(photo(2, group="g1")) is not None

    async def test_another_persons_or_chats_photos_are_never_gathered(self) -> None:
        queue: asyncio.Queue[object] = asyncio.Queue()
        for other in (photo(2, sender=SAM), photo(3, chat=9), photo(4, group="other")):
            queue.put_nowait(Update(update_id=other.message_id, message=other))

        gathered = await Albums().gather(photo(1), queue)

        assert gathered is not None and list(gathered[1].photos) == [1]

    async def test_the_queue_is_left_as_it_was(self) -> None:
        """Its order, what is in it, and what a shutdown waits for."""
        queue: asyncio.Queue[object] = asyncio.Queue()
        items = [object(), Update(update_id=2, message=photo(2)), "stop", object()]
        for item in items:
            queue.put_nowait(item)

        await Albums().gather(photo(1), queue)

        assert [queue.get_nowait() for _ in items] == items
        for _ in items:
            queue.task_done()
        await asyncio.wait_for(queue.join(), 1)

    def test_no_more_than_telegram_allows(self) -> None:
        album = Album(sender=7, seen=0, photos={n: photo(n) for n in range(1, 15)})
        assert len(album.ordered) == core.MAX_ITEMS
