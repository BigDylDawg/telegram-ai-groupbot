"""Replying to a message the user has since deleted."""

from __future__ import annotations

import inspect
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import (
    Bot,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaDocument,
    InputMediaPhoto,
    LinkPreviewOptions,
    Message,
)
from telegram.constants import DiceEmoji, ParseMode
from telegram.error import BadRequest, RetryAfter

from gptbot.core import reply as reply_module
from gptbot.core.reply import (
    link_preview,
    reply,
    reply_dice,
    reply_document,
    reply_html,
    reply_media_group,
    reply_photo,
    reply_poll,
    retry_seconds,
)


def make_message(reply_error: Exception | None = None) -> MagicMock:
    message = MagicMock()
    message.chat_id = 42
    message.message_id = 7
    message.reply_text = AsyncMock(side_effect=reply_error)
    message.get_bot.return_value.send_message = AsyncMock()
    return message


class TestReply:
    async def test_normal_reply_quotes_the_message(self) -> None:
        message = make_message()
        await reply(message, "hello", parse_mode="HTML")
        message.reply_text.assert_awaited_once_with(
            "hello", parse_mode="HTML", reply_markup=None, link_preview_options=None
        )
        message.get_bot.return_value.send_message.assert_not_awaited()

    async def test_deleted_target_falls_back_to_a_plain_send(self) -> None:
        """The user deleted their message mid-answer. The answer still goes out."""
        message = make_message(BadRequest("Message to be replied not found"))
        await reply(message, "the answer", parse_mode="HTML")
        message.get_bot.return_value.send_message.assert_awaited_once_with(
            chat_id=42,
            text="the answer",
            parse_mode="HTML",
            reply_markup=None,
            link_preview_options=None,
        )

    async def test_the_older_wording_is_recognised_too(self) -> None:
        message = make_message(BadRequest("reply message not found"))
        await reply(message, "the answer")
        message.get_bot.return_value.send_message.assert_awaited_once()

    async def test_any_other_bad_request_propagates(self) -> None:
        """Unparseable HTML is a bug to fix, not a condition to paper over."""
        message = make_message(BadRequest("Can't parse entities: unclosed tag"))
        with pytest.raises(BadRequest):
            await reply(message, "<b>broken")
        message.get_bot.return_value.send_message.assert_not_awaited()

    async def test_a_failing_fallback_propagates(self) -> None:
        """A chat the bot was removed from is not something to retry forever."""
        message = make_message(BadRequest("message to be replied not found"))
        message.get_bot.return_value.send_message = AsyncMock(
            side_effect=BadRequest("chat not found")
        )
        with pytest.raises(BadRequest):
            await reply(message, "the answer")


class TestReplyMarkup:
    """A keyboard has to survive the deleted-target fallback.

    /model's buttons are the whole point of that message, so a reply that
    degrades to a plain send and silently loses them is a dead end for the
    user: they see the chain and have no way to change it.
    """

    async def test_a_keyboard_is_passed_through_on_the_normal_path(self) -> None:
        markup = InlineKeyboardMarkup([[InlineKeyboardButton("Auto", callback_data="pin:auto")]])
        message = make_message()

        await reply(message, "hello", reply_markup=markup)

        message.reply_text.assert_awaited_once_with(
            "hello", parse_mode=None, reply_markup=markup, link_preview_options=None
        )

    async def test_a_keyboard_survives_a_deleted_target(self) -> None:
        markup = InlineKeyboardMarkup([[InlineKeyboardButton("Auto", callback_data="pin:auto")]])
        message = make_message(BadRequest("Message to be replied not found"))

        await reply(message, "hello", reply_markup=markup)

        message.get_bot.return_value.send_message.assert_awaited_once_with(
            chat_id=42,
            text="hello",
            parse_mode=None,
            reply_markup=markup,
            link_preview_options=None,
        )


class TestReplyHtml:
    """The second rescue (C): Telegram refusing a message's HTML must not
    lose the reply. `reply_html` tries the rendered HTML first and, only on
    the specific errors that mean Telegram refused it, resends the original
    *source* text (never the escaped HTML) as a plain message.
    """

    async def test_unparseable_html_falls_back_to_plain_source_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import gptbot.core.reply as reply_module

        recorder = MagicMock()
        monkeypatch.setattr(reply_module, "log", recorder)

        message = make_message()
        message.reply_text = AsyncMock(
            side_effect=[BadRequest("Can't parse entities: unsupported tag"), MagicMock()]
        )

        await reply_html(message, "<b>broken html", "broken *markdown")

        assert message.reply_text.await_count == 2
        first_args, first_kwargs = message.reply_text.await_args_list[0]
        assert first_args[0] == "<b>broken html"
        assert first_kwargs["parse_mode"] == ParseMode.HTML
        second_args, second_kwargs = message.reply_text.await_args_list[1]
        # The source markdown goes out, never the escaped HTML.
        assert second_args[0] == "broken *markdown"
        assert second_kwargs["parse_mode"] is None
        recorder.warning.assert_called_once()
        assert recorder.warning.call_args[0][0] == "html_rejected"

    async def test_message_too_long_also_falls_back_to_plain_text(self) -> None:
        """A render-length estimate upstream can still be wrong; this is the
        last line of defence, not just the unparseable-HTML case."""
        message = make_message()
        message.reply_text = AsyncMock(side_effect=[BadRequest("Message is too long"), MagicMock()])

        await reply_html(message, "<b>x</b>" * 1000, "x" * 1000)

        assert message.reply_text.await_count == 2
        assert message.reply_text.await_args_list[1].args[0] == "x" * 1000
        assert message.reply_text.await_args_list[1].kwargs["parse_mode"] is None

    async def test_an_unrelated_bad_request_is_not_rescued(self) -> None:
        """A chat the bot was removed from is not fixed by sending plain text."""
        message = make_message()
        message.reply_text = AsyncMock(side_effect=BadRequest("chat not found"))

        with pytest.raises(BadRequest):
            await reply_html(message, "<b>x</b>", "x")

        # Not retried as plain text: only html_rejected errors get that.
        assert message.reply_text.await_count == 1
        message.get_bot.return_value.send_message.assert_not_awaited()

    async def test_the_deleted_target_fallback_still_applies_to_the_html_attempt(self) -> None:
        message = make_message(BadRequest("message to be replied not found"))

        await reply_html(message, "<b>hi</b>", "hi")

        message.get_bot.return_value.send_message.assert_awaited_once_with(
            chat_id=42,
            text="<b>hi</b>",
            parse_mode=ParseMode.HTML,
            reply_markup=None,
            link_preview_options=None,
        )


def media_message(error: Exception | None = None) -> MagicMock:
    message = MagicMock()
    message.chat_id = 42
    message.message_id = 7
    message.reply_photo = AsyncMock(side_effect=error)
    message.reply_document = AsyncMock(side_effect=error)
    message.get_bot.return_value.send_photo = AsyncMock()
    message.get_bot.return_value.send_document = AsyncMock()
    return message


class TestReplyWithAFile:
    """A chart or a picture takes long enough that the question may be gone."""

    async def test_a_photo_replies_to_the_message(self) -> None:
        message = media_message()

        await reply_photo(message, b"png")

        message.reply_photo.assert_awaited_once_with(photo=b"png", caption=None, parse_mode=None)
        message.get_bot.return_value.send_photo.assert_not_awaited()

    async def test_a_deleted_question_still_gets_the_photo(self) -> None:
        message = media_message(BadRequest("Message to be replied not found"))

        await reply_photo(message, b"png", caption="via <code>m</code>")

        message.get_bot.return_value.send_photo.assert_awaited_once_with(
            chat_id=42, photo=b"png", caption="via <code>m</code>", parse_mode=ParseMode.HTML
        )

    async def test_a_photo_telegram_refuses_propagates(self) -> None:
        """So the caller can send it as a document instead."""
        message = media_message(BadRequest("Photo_invalid_dimensions"))

        with pytest.raises(BadRequest):
            await reply_photo(message, b"png")
        message.get_bot.return_value.send_photo.assert_not_awaited()

    async def test_a_deleted_question_still_gets_the_document(self) -> None:
        message = media_message(BadRequest("reply message not found"))

        await reply_document(message, b"a,b", filename="sheet.csv")

        message.get_bot.return_value.send_document.assert_awaited_once_with(
            chat_id=42, document=b"a,b", filename="sheet.csv", caption=None, parse_mode=None
        )


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(reply_module, "_sleep", fake_sleep)
    return slept


class TestFloodControl:
    """A group in slow mode refuses a second message inside the interval."""

    async def test_slow_mode_is_waited_out_and_the_reply_still_goes(
        self, waits: list[float]
    ) -> None:
        message = make_message()
        message.reply_text = AsyncMock(side_effect=[RetryAfter(10), MagicMock()])

        await reply(message, "second answer")

        assert waits == [11.0]
        assert message.reply_text.await_count == 2

    async def test_the_wait_is_read_as_a_timedelta_too(
        self, waits: list[float], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The image sets PTB_TIMEDELTA; a local run does not."""
        monkeypatch.setenv("PTB_TIMEDELTA", "1")
        message = make_message()
        message.reply_text = AsyncMock(side_effect=[RetryAfter(9), MagicMock()])

        await reply(message, "second answer")

        assert waits == [10.0]
        assert retry_seconds(RetryAfter(9)) == 9.0

    async def test_a_long_ban_is_raised_not_slept_through(self, waits: list[float]) -> None:
        """Updates run one at a time: a minutes-long sleep would stall the bot."""
        message = make_message(RetryAfter(int(reply_module.MAX_FLOOD_WAIT) + 1))

        with pytest.raises(RetryAfter):
            await reply(message, "hello")
        assert waits == []

    async def test_the_retries_are_bounded(self, waits: list[float]) -> None:
        message = make_message(RetryAfter(1))

        with pytest.raises(RetryAfter):
            await reply(message, "hello")
        assert message.reply_text.await_count == reply_module.FLOOD_ATTEMPTS
        assert len(waits) == reply_module.FLOOD_ATTEMPTS - 1

    async def test_html_and_the_html_fallback_both_wait(self, waits: list[float]) -> None:
        message = make_message()
        message.reply_text = AsyncMock(
            side_effect=[RetryAfter(3), BadRequest("Can't parse entities"), RetryAfter(4), None]
        )

        await reply_html(message, "<b>x", "**x")

        assert waits == [4.0, 5.0]
        assert message.reply_text.await_args_list[-1].args == ("**x",)

    async def test_a_photo_and_a_document_wait_too(self, waits: list[float]) -> None:
        """A picture then its answer, or a reply then its file, is two sends."""
        message = media_message()
        message.reply_photo = AsyncMock(side_effect=[RetryAfter(5), MagicMock()])
        message.reply_document = AsyncMock(side_effect=[RetryAfter(6), MagicMock()])

        await reply_photo(message, b"png")
        await reply_document(message, b"a,b", filename="sheet.csv")

        assert waits == [6.0, 7.0]


def game_message(error: Exception | None = None) -> MagicMock:
    message = MagicMock()
    message.chat_id = 42
    message.message_id = 7
    message.reply_poll = AsyncMock(side_effect=error)
    message.reply_dice = AsyncMock(side_effect=error)
    message.get_bot.return_value.send_poll = AsyncMock()
    message.get_bot.return_value.send_dice = AsyncMock()
    return message


class TestPollsAndDice:
    """Phase 28: Telegram's own poll and die, sent like any other reply."""

    async def test_a_poll_is_anonymous(self) -> None:
        message = game_message()

        await reply_poll(message, "Where?", ["pizza", "tacos"])

        message.reply_poll.assert_awaited_once_with(
            question="Where?", options=["pizza", "tacos"], is_anonymous=True
        )
        message.get_bot.return_value.send_poll.assert_not_awaited()

    async def test_a_deleted_question_still_gets_its_poll(self) -> None:
        message = game_message(BadRequest("Message to be replied not found"))

        await reply_poll(message, "Where?", ["pizza", "tacos"])

        message.get_bot.return_value.send_poll.assert_awaited_once_with(
            chat_id=42, question="Where?", options=["pizza", "tacos"], is_anonymous=True
        )

    async def test_a_polls_settings_go_with_it_on_both_paths(self) -> None:
        """Phase 40a: the fallback for a deleted question carries the same settings."""
        settings = {
            "allows_multiple_answers": True,
            "shuffle_options": True,
            "hide_results_until_closes": True,
            "open_period": 600,
        }
        for error in (None, BadRequest("Message to be replied not found")):
            message = game_message(error)

            await reply_poll(
                message,
                "Where?",
                ["pizza", "tacos"],
                multiple=True,
                shuffle=True,
                hide_results=True,
                open_period=600,
            )

            message.reply_poll.assert_awaited_once_with(
                question="Where?", options=["pizza", "tacos"], is_anonymous=True, **settings
            )
            if error is None:
                message.get_bot.return_value.send_poll.assert_not_awaited()
            else:
                message.get_bot.return_value.send_poll.assert_awaited_once_with(
                    chat_id=42,
                    question="Where?",
                    options=["pizza", "tacos"],
                    is_anonymous=True,
                    **settings,
                )

    def test_the_settings_are_names_telegram_takes(self) -> None:
        """The stubs take any keyword, so check the names against PTB itself."""
        names = {
            "allows_multiple_answers",
            "shuffle_options",
            "hide_results_until_closes",
            "open_period",
        }
        for method in (Message.reply_poll, Bot.send_poll):
            assert names <= set(inspect.signature(method).parameters)

    async def test_only_the_settings_asked_for_are_sent(self) -> None:
        message = game_message()

        await reply_poll(message, "Where?", ["pizza", "tacos"], shuffle=True)

        message.reply_poll.assert_awaited_once_with(
            question="Where?", options=["pizza", "tacos"], is_anonymous=True, shuffle_options=True
        )

    async def test_a_poll_telegram_refuses_propagates(self) -> None:
        """So the handler can say so, rather than the fallback hiding it."""
        message = game_message(BadRequest("Polls can't be sent to this chat"))

        with pytest.raises(BadRequest):
            await reply_poll(message, "Where?", ["pizza", "tacos"])
        message.get_bot.return_value.send_poll.assert_not_awaited()

    async def test_a_die_is_telegrams_own(self) -> None:
        message = game_message()

        await reply_dice(message)

        message.reply_dice.assert_awaited_once_with(emoji=DiceEmoji.DICE)

    async def test_a_deleted_question_still_gets_its_die(self) -> None:
        message = game_message(BadRequest("reply message not found"))

        await reply_dice(message)

        message.get_bot.return_value.send_dice.assert_awaited_once_with(
            chat_id=42, emoji=DiceEmoji.DICE
        )

    async def test_slow_mode_is_waited_out_for_both(self, waits: list[float]) -> None:
        """A die and then its verdict is two sends, the case slow mode refuses."""
        message = game_message()
        message.reply_poll = AsyncMock(side_effect=[RetryAfter(8), MagicMock()])
        message.reply_dice = AsyncMock(side_effect=[RetryAfter(9), MagicMock()])

        await reply_poll(message, "Where?", ["pizza", "tacos"])
        await reply_dice(message)

        assert waits == [9.0, 10.0]
        assert message.reply_poll.await_count == 2
        assert message.reply_dice.await_count == 2


def album_message(error: Exception | None = None) -> MagicMock:
    message = MagicMock()
    message.chat_id = 42
    message.message_id = 7
    message.reply_media_group = AsyncMock(side_effect=error)
    message.get_bot.return_value.send_media_group = AsyncMock()
    return message


def album() -> list[InputMediaPhoto | InputMediaDocument]:
    return [
        InputMediaDocument(b"a,b", filename="a.csv"),
        InputMediaDocument(b"c", filename="c.txt"),
    ]


class TestAnAlbum:
    """Phase 40d: the files code execution wrote, as one send."""

    async def test_replies_to_the_message(self) -> None:
        message = album_message()
        media = album()

        await reply_media_group(message, media)

        message.reply_media_group.assert_awaited_once_with(media=media)
        message.get_bot.return_value.send_media_group.assert_not_awaited()

    async def test_a_deleted_question_still_gets_the_album(self) -> None:
        message = album_message(BadRequest("Message to be replied not found"))
        media = album()

        await reply_media_group(message, media)

        message.get_bot.return_value.send_media_group.assert_awaited_once_with(
            chat_id=42, media=media
        )

    async def test_an_album_telegram_refuses_propagates(self) -> None:
        """So the caller can send the files one by one instead."""
        message = album_message(BadRequest("Media_invalid"))

        with pytest.raises(BadRequest):
            await reply_media_group(message, album())
        message.get_bot.return_value.send_media_group.assert_not_awaited()

    async def test_slow_mode_is_waited_out(self, waits: list[float]) -> None:
        """An answer and then its files is two sends, the case slow mode refuses."""
        message = album_message()
        message.reply_media_group = AsyncMock(side_effect=[RetryAfter(10), (MagicMock(),)])

        await reply_media_group(message, album())

        assert waits == [11.0]
        assert message.reply_media_group.await_count == 2

    async def test_a_long_ban_is_raised_not_slept_through(self, waits: list[float]) -> None:
        message = album_message(RetryAfter(int(reply_module.MAX_FLOOD_WAIT) + 1))

        with pytest.raises(RetryAfter):
            await reply_media_group(message, album())
        assert waits == []

    async def test_the_fallback_send_waits_too(self, waits: list[float]) -> None:
        message = album_message(BadRequest("reply message not found"))
        message.get_bot.return_value.send_media_group = AsyncMock(
            side_effect=[RetryAfter(4), (MagicMock(),)]
        )

        await reply_media_group(message, album())

        assert waits == [5.0]


SOURCE = "https://apnews.com/article/x?a=1&b=2"


class TestLinkPreview:
    """Phase 40e: a small card of the main source, or none at all."""

    def test_a_message_carrying_the_main_source_previews_it_small(self) -> None:
        options = link_preview(SOURCE, f"Answer.\n\nSources: [apnews.com]({SOURCE})")

        assert options == LinkPreviewOptions(url=SOURCE, prefer_small_media=True)

    def test_found_as_an_escaped_href_too(self) -> None:
        rendered = '<a href="https://apnews.com/article/x?a=1&amp;b=2">apnews.com</a>'

        assert link_preview(SOURCE, rendered).url == SOURCE

    def test_a_message_without_it_has_no_preview(self) -> None:
        """The first part of a split answer: the card goes with the footer."""
        assert link_preview(SOURCE, "The first half.") == LinkPreviewOptions(is_disabled=True)

    def test_no_source_is_no_preview(self) -> None:
        text = "See https://example.com"

        assert link_preview(None, text) == LinkPreviewOptions(is_disabled=True)

    async def test_it_rides_the_reply_and_its_deleted_target_fallback(self) -> None:
        message = make_message(BadRequest("Message to be replied not found"))
        options = LinkPreviewOptions(is_disabled=True)

        await reply(message, "hi", link_preview_options=options)

        assert message.reply_text.await_args.kwargs["link_preview_options"] is options
        sent = message.get_bot.return_value.send_message.await_args
        assert sent.kwargs["link_preview_options"] is options

    async def test_it_rides_the_html_and_its_plain_fallback(self) -> None:
        message = make_message()
        message.reply_text = AsyncMock(side_effect=[BadRequest("Can't parse entities"), None])
        options = LinkPreviewOptions(url=SOURCE, prefer_small_media=True)

        await reply_html(message, "<b>x", "**x", link_preview_options=options)

        assert [
            call.kwargs["link_preview_options"] for call in message.reply_text.await_args_list
        ] == [
            options,
            options,
        ]
