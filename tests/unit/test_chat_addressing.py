"""Group etiquette: the bot answers when spoken to, and stays quiet otherwise."""

from __future__ import annotations

import datetime as dt

import pytest
from telegram import Chat, Message, MessageEntity, Update, User

from gptbot.handlers.chat import addresses_bot

BOT_ID = 42
BOT_NAME = "gptbot"
HUMAN = User(id=7, first_name="H", is_bot=False)
BOT_USER = User(id=BOT_ID, first_name="B", is_bot=True, username=BOT_NAME)


def group_message(
    text: str,
    *,
    entities: tuple[MessageEntity, ...] = (),
    reply_to: Message | None = None,
) -> Message:
    return Message(
        message_id=2,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=-100, type=Chat.GROUP),
        from_user=HUMAN,
        text=text,
        entities=entities,
        reply_to_message=reply_to,
    )


def bot_message() -> Message:
    return Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=-100, type=Chat.GROUP),
        from_user=BOT_USER,
        text="earlier reply",
    )


def mention(text: str, handle: str) -> tuple[MessageEntity, ...]:
    offset = text.index(handle)
    return (MessageEntity(type=MessageEntity.MENTION, offset=offset, length=len(handle)),)


def test_private_message_always_answered() -> None:
    private = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=HUMAN,
        text="hello",
    )
    assert addresses_bot(private, BOT_ID, BOT_NAME)


def test_plain_group_chatter_is_ignored() -> None:
    assert not addresses_bot(group_message("what did everyone think"), BOT_ID, BOT_NAME)


def test_mention_is_answered() -> None:
    text = "hey @gptbot what is this"
    assert addresses_bot(group_message(text, entities=mention(text, "@gptbot")), BOT_ID, BOT_NAME)


def test_mention_is_case_insensitive() -> None:
    text = "hey @GPTBot help"
    assert addresses_bot(group_message(text, entities=mention(text, "@GPTBot")), BOT_ID, BOT_NAME)


def test_mention_of_a_different_bot_is_ignored() -> None:
    text = "hey @otherbot what is this"
    assert not addresses_bot(
        group_message(text, entities=mention(text, "@otherbot")), BOT_ID, BOT_NAME
    )


def test_reply_to_the_bot_is_answered() -> None:
    assert addresses_bot(group_message("go on", reply_to=bot_message()), BOT_ID, BOT_NAME)


def test_reply_to_another_human_is_ignored() -> None:
    other = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=-100, type=Chat.GROUP),
        from_user=HUMAN,
        text="a human said this",
    )
    assert not addresses_bot(group_message("agreed", reply_to=other), BOT_ID, BOT_NAME)


def test_bare_name_without_an_entity_is_ignored() -> None:
    """Talking about the bot is not talking to it."""
    assert not addresses_bot(group_message("gptbot is useful"), BOT_ID, BOT_NAME)


def test_unknown_bot_username_falls_back_to_replies_only() -> None:
    text = "hey @gptbot"
    assert not addresses_bot(group_message(text, entities=mention(text, "@gptbot")), BOT_ID, None)
    assert addresses_bot(group_message("go on", reply_to=bot_message()), BOT_ID, None)


class TestIgnoredGroupMessagesAreObservable:
    """An ignored group message must leave a trace.

    Privacy mode withholds plain @mentions, so an update that never arrived
    and one that arrived but was not addressed to the bot both showed up as
    silence. Only one of those is a bug, and the logs could not tell them apart.
    """

    async def test_ignored_group_message_is_logged(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Asserted on stdout rather than caplog: structlog is configured with
        PrintLoggerFactory, which writes directly and never reaches the stdlib
        logging handlers that caplog installs."""
        from unittest.mock import AsyncMock, MagicMock

        from gptbot import log as log_module
        from gptbot.handlers import chat as chat_handler

        log_module.configure(level="DEBUG")

        context = MagicMock()
        context.application.bot_data = {}
        context.bot.id = BOT_ID
        context.bot.username = BOT_NAME
        context.bot.send_chat_action = AsyncMock()

        update = Update(update_id=1, message=group_message("unrelated group chatter"))
        await chat_handler.respond(update, context)

        assert "group_message_ignored" in capsys.readouterr().out
        # And it did not go on to call the model.
        context.bot.send_chat_action.assert_not_awaited()


class TestIgnoredAttachmentsAreVisible:
    """A file that gets silently ignored must be visible at the default level.

    Ordinary group chatter going unanswered is expected and logs at debug.
    Someone sending a document and getting silence is surprising, and a debug
    line is invisible at the default level exactly when it is needed.

    The chosen log method is asserted directly rather than by capturing output.
    structlog is configured with cache_logger_on_first_use, so once any test has
    used the logger the level is fixed for the process and reconfiguring it
    cannot be relied on.
    """

    async def ignored_with(self, monkeypatch: pytest.MonkeyPatch, **message_kwargs: object) -> str:
        """Run an unaddressed group message and report which level was used."""
        from unittest.mock import AsyncMock, MagicMock

        from gptbot.handlers import chat as chat_handler

        used: list[str] = []
        recorder = MagicMock()
        recorder.info = lambda *a, **k: used.append("info")
        recorder.debug = lambda *a, **k: used.append("debug")
        monkeypatch.setattr(chat_handler, "log", recorder)

        context = MagicMock()
        context.application.bot_data = {}
        context.bot.id = BOT_ID
        context.bot.username = BOT_NAME
        context.bot.send_chat_action = AsyncMock()

        message = Message(
            message_id=3,
            date=dt.datetime.now(tz=dt.UTC),
            chat=Chat(id=-100, type=Chat.SUPERGROUP),
            from_user=HUMAN,
            **message_kwargs,  # type: ignore[arg-type]
        )
        await chat_handler.respond(Update(update_id=1, message=message), context)
        return used[0] if used else "none"

    async def test_ignored_document_is_logged_at_info(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from telegram import Document

        level = await self.ignored_with(
            monkeypatch,
            document=Document(file_id="f", file_unique_id="u", file_name="notes.pdf"),
        )
        assert level == "info"

    async def test_ignored_photo_is_logged_at_info(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from telegram import PhotoSize

        level = await self.ignored_with(
            monkeypatch,
            photo=(PhotoSize(file_id="f", file_unique_id="u", width=1, height=1, file_size=10),),
        )
        assert level == "info"

    async def test_ignored_plain_text_stays_at_debug(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Group chatter is normal and must not fill the log."""
        level = await self.ignored_with(monkeypatch, text="just chatting")
        assert level == "debug"
