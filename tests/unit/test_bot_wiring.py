"""Smoke tests for application construction. No network: PTB only contacts
Telegram on run_polling, and post_init runs at startup rather than at build."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import (
    CallbackQuery,
    Chat,
    Document,
    Message,
    MessageEntity,
    PhotoSize,
    Poll,
    PollOption,
    Update,
    User,
)
from telegram.ext import CallbackQueryHandler, CommandHandler

from gptbot import bot
from gptbot.config import Settings
from gptbot.handlers import chat as chat_handlers
from gptbot.handlers import commands
from gptbot.handlers import memories as memory_handlers
from gptbot.handlers import reminders as reminder_handlers

# PTB validates the shape of a token at build time, so it has to look real.
FAKE_TOKEN = "123456789:AAFakeTokenForTestingPurposesOnly1234567"


def make_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "telegram_bot_token": FAKE_TOKEN,
        "openrouter_api_key": "k",
        "allowed_user_ids": {111},
        "_env_file": None,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_builds_with_expected_handlers() -> None:
    application = bot.build(make_settings())
    handlers = application.handlers[0]

    commands = [h for h in handlers if isinstance(h, CommandHandler)]

    assert {c for h in commands for c in h.commands} == {
        "start",
        "help",
        "reset",
        "model",
        "effort",
        "modellist",
        "compare",
        "poll",
        "roll",
        "search",
        "persona",
        "retry",
        "remind",
        "reminders",
        "timezone",
        "remember",
        "memory",
        "quote",
        "forgetme",
        "monitor",
        "chime",
        "catchup",
        "optout",
        "optin",
        "stats",
        "wrapped",
        "report",
        "changelog",
        "rsvp",
        "birthday",
        "birthdays",
        "announce",
    }
    assert application.error_handlers


class TestUpdatesAreRouted:
    """Assert real updates reach a handler, rather than counting handlers.

    Counting is what let a bug ship: the attachment handler was never
    registered, and a test asserting exactly one MessageHandler encoded that
    instead of catching it. Every test here fails if a kind of update stops
    being routed, whatever the handler count happens to be.
    """

    @staticmethod
    def routed(application: Any, update: Update) -> bool:
        return any(
            handler.check_update(update) is not None and handler.check_update(update) is not False
            for handler in application.handlers[0]
        )

    def message(self, **kwargs: Any) -> Update:
        base: dict[str, Any] = {
            "message_id": 1,
            "date": dt.datetime.now(tz=dt.UTC),
            "chat": Chat(id=7, type=Chat.PRIVATE),
            "from_user": User(id=7, first_name="T", is_bot=False),
        }
        base.update(kwargs)
        return Update(update_id=1, message=Message(**base))

    def edited(self, **kwargs: Any) -> Update:
        """The same message, delivered again as Telegram delivers an edit."""
        now = dt.datetime.now(tz=dt.UTC)
        base: dict[str, Any] = {
            "message_id": 1,
            "date": now,
            "edit_date": now,
            "chat": Chat(id=7, type=Chat.PRIVATE),
            "from_user": User(id=7, first_name="T", is_bot=False),
        }
        base.update(kwargs)
        message = Message(**base)
        message.set_bot(MagicMock(username="gptbot"))
        return Update(update_id=1, edited_message=message)

    @staticmethod
    def claimed_by(application: Any, update: Update) -> list[str]:
        """Which callbacks would take this update. The guard keeps their names."""
        return [
            handler.callback.__name__
            for handler in application.handlers[0]
            if handler.check_update(update) not in (None, False)
        ]

    def test_an_edited_message_is_never_answered(self) -> None:
        """Until 2026-09-22 an edit reached respond and was answered, stored and
        billed a second time."""
        app = bot.build(make_settings())
        photo = (PhotoSize(file_id="f", file_unique_id="u", width=10, height=10, file_size=100),)
        group = Chat(id=-100, type=Chat.SUPERGROUP)
        for update in (
            self.edited(text="hello again"),
            self.edited(
                text="@gptbot what now",
                chat=group,
                entities=(MessageEntity(type=MessageEntity.MENTION, offset=0, length=7),),
            ),
            self.edited(photo=photo, caption="what is this now?"),
        ):
            assert self.claimed_by(app, update) == ["on_edited"]

    def test_an_edited_command_is_never_run_again(self) -> None:
        """Every command, so one added later without the filter fails here.

        An edited /remind set a second reminder, and an edited /reset or
        /forgetme would run again. The same command sent new still reaches its
        own handler, so this cannot pass by routing nothing at all.
        """
        app = bot.build(make_settings())
        commands_by_name = {
            name: handler.callback.__name__
            for handler in app.handlers[0]
            if isinstance(handler, CommandHandler)
            for name in handler.commands
        }
        for name, callback in commands_by_name.items():
            text = f"/{name} something"
            entity = (
                MessageEntity(type=MessageEntity.BOT_COMMAND, offset=0, length=len(name) + 1),
            )
            fresh = self.message(text=text, entities=entity)
            assert fresh.message is not None
            fresh.message.set_bot(MagicMock(username="gptbot"))

            assert self.claimed_by(app, self.edited(text=text, entities=entity)) == ["on_edited"], (
                name
            )
            assert self.claimed_by(app, fresh) == [callback], name

    async def test_an_edit_sends_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = AsyncMock()
        monkeypatch.setattr(Message, "reply_text", sent)
        context = MagicMock()
        context.bot.id = 42
        context.bot.username = "gptbot"

        await chat_handlers.on_edited(self.edited(text="hello again"), context)

        sent.assert_not_awaited()

    def test_plain_text_is_routed(self) -> None:
        app = bot.build(make_settings())
        assert self.routed(app, self.message(text="hello"))

    def test_a_photo_is_routed(self) -> None:
        """This is the case that was silently unhandled in production."""
        app = bot.build(make_settings())
        photo = (PhotoSize(file_id="f", file_unique_id="u", width=10, height=10, file_size=100),)
        assert self.routed(app, self.message(photo=photo, caption="what is this?"))

    def test_a_photo_without_a_caption_is_routed(self) -> None:
        app = bot.build(make_settings())
        photo = (PhotoSize(file_id="f", file_unique_id="u", width=10, height=10, file_size=100),)
        assert self.routed(app, self.message(photo=photo))

    def test_a_document_is_routed(self) -> None:
        app = bot.build(make_settings())
        document = Document(file_id="f", file_unique_id="u", file_name="a.pdf")
        assert self.routed(app, self.message(document=document, caption="summarise"))

    def test_a_pdf_document_without_a_caption_is_routed(self) -> None:
        app = bot.build(make_settings())
        document = Document(file_id="f", file_unique_id="u", file_name="notes.txt")
        assert self.routed(app, self.message(document=document))

    def callback(self, data: str = "pin:z-ai/glm-5.2:free", user_id: int = 7) -> Update:
        """A tap on a /model button."""
        return Update(
            update_id=1,
            callback_query=CallbackQuery(
                id="c1",
                from_user=User(id=user_id, first_name="T", is_bot=False),
                chat_instance="ci",
                data=data,
                message=Message(
                    message_id=2,
                    date=dt.datetime.now(tz=dt.UTC),
                    chat=Chat(id=7, type=Chat.PRIVATE),
                    from_user=User(id=1, first_name="B", is_bot=True),
                ),
            ),
        )

    def test_a_model_button_tap_is_routed(self) -> None:
        """A CallbackQueryHandler is a handler type of its own.

        Neither MessageHandler matches a callback query, so a callback handler
        that is written but never registered passes every unit test that calls
        it directly. That is the failure this class exists to catch.
        """
        app = bot.build(make_settings())
        assert self.routed(app, self.callback())

    def test_a_modellist_tap_is_routed(self) -> None:
        """Its own handler, its own prefix. Neither pattern claims the other."""
        app = bot.build(make_settings())
        assert self.routed(app, self.callback(data="ml:pin:vendor/model"))

    def test_a_compare_tap_is_routed(self) -> None:
        app = bot.build(make_settings())
        assert self.routed(app, self.callback(data="cmp:abc123:0"))

    def test_modellist_with_an_id_reaches_the_modellist_command(self) -> None:
        """The only path to a model too new for the menu, so it must arrive there.

        Asserted by which handler claims it, not merely that one does: the text
        handler excludes commands, and a command routed anywhere else would
        answer as a chat message instead of pinning.
        """
        app = bot.build(make_settings())
        update = self.message(
            text="/modellist z-ai/glm-5.3-flashx",
            entities=(MessageEntity(type=MessageEntity.BOT_COMMAND, offset=0, length=10),),
        )
        # CommandHandler reads the bot's username to tell /cmd@otherbot apart.
        assert update.message is not None
        update.message.set_bot(MagicMock(username="gptbot"))
        claimed = [
            handler
            for handler in app.handlers[0]
            if isinstance(handler, CommandHandler) and handler.check_update(update)
        ]
        assert [sorted(handler.commands) for handler in claimed] == [["modellist"]]

    def test_timezone_with_a_zone_reaches_the_timezone_command(self) -> None:
        app = bot.build(make_settings())
        update = self.message(
            text="/timezone Europe/London",
            entities=(MessageEntity(type=MessageEntity.BOT_COMMAND, offset=0, length=9),),
        )
        assert update.message is not None
        update.message.set_bot(MagicMock(username="gptbot"))
        claimed = [
            handler
            for handler in app.handlers[0]
            if isinstance(handler, CommandHandler) and handler.check_update(update)
        ]
        assert [sorted(handler.commands) for handler in claimed] == [["timezone"]]

    @pytest.mark.parametrize(
        ("text", "name"),
        [
            ("/poll Where tonight? | pizza | tacos", "poll"),
            ("/roll", "roll"),
            ("/roll pizza | tacos", "roll"),
            ("/changelog", "changelog"),
            ("/changelog all", "changelog"),
            ("/rsvp Dinner Friday 7pm | Thursday 6pm", "rsvp"),
            ("/birthday 14 March", "birthday"),
            ("/birthdays", "birthdays"),
        ],
    )
    def test_a_poll_a_roll_and_the_changelog_reach_their_commands(
        self, text: str, name: str
    ) -> None:
        """Phases 28 and 36. Asserted by which handler claims each, as /modellist is."""
        app = bot.build(make_settings())
        length = len(text.split()[0])
        update = self.message(
            text=text,
            entities=(MessageEntity(type=MessageEntity.BOT_COMMAND, offset=0, length=length),),
        )
        assert update.message is not None
        update.message.set_bot(MagicMock(username="gptbot"))
        claimed = [
            handler
            for handler in app.handlers[0]
            if isinstance(handler, CommandHandler) and handler.check_update(update)
        ]
        assert [sorted(handler.commands) for handler in claimed] == [[name]]
        assert self.claimed_by(app, update) == [name]

    @pytest.mark.parametrize(
        ("caption", "handler"),
        [
            ("/persona Captain Kite", "from_caption"),
            ("/persona@gptbot Captain Kite", "from_caption"),
            ("/PERSONA", "from_caption"),
            # An ordinary question about a file, whatever it mentions.
            ("/personal notes, what do you think", "respond"),
            ("what does /persona do", "respond"),
            (None, "respond"),
        ],
    )
    def test_a_file_captioned_persona_reaches_the_command(
        self, caption: str | None, handler: str
    ) -> None:
        """Phase 52. A CommandHandler reads no caption, so it has a handler of its own."""
        app = bot.build(make_settings())
        document = Document(file_id="f", file_unique_id="u", file_name="kite.md")
        update = self.message(document=document, caption=caption)
        assert self.claimed_by(app, update)[0] == handler
        assert "from_caption" not in self.claimed_by(
            app, self.edited(document=document, caption=caption)
        )

    def test_an_rsvp_tap_reaches_its_handler(self) -> None:
        """Phase 37: the In, Maybe and Out buttons."""
        from telegram import CallbackQuery

        app = bot.build(make_settings())
        query = CallbackQuery(
            id="1",
            from_user=User(id=7, first_name="T", is_bot=False),
            chat_instance="c",
            data="rsvp:3:in",
        )
        update = Update(update_id=1, callback_query=query)
        assert self.claimed_by(app, update) == ["on_rsvp_tap"]

    def test_the_rsvp_and_birthday_jobs_are_scheduled(self) -> None:
        app = bot.build(make_settings())
        assert app.job_queue is not None
        names = {job.name for job in app.job_queue.jobs()}
        assert {"close_due", "greet_due"} <= names

    def test_a_vote_on_the_bots_own_poll_is_claimed_by_nothing(self) -> None:
        """Phase 28 makes the bot send polls, so Telegram sends it their vote counts.

        Such an update carries a poll and no message, chat or user. Nothing in
        group 0 may claim it: a guarded handler would log access_denied on every
        vote, which the ops scripts count.
        """
        app = bot.build(make_settings())
        vote = Update(
            update_id=1,
            poll=Poll(
                id="1",
                question="Where?",
                options=[
                    PollOption("pizza", 2, persistent_id="a"),
                    PollOption("tacos", 1, persistent_id="b"),
                ],
                total_voter_count=3,
                is_closed=False,
                is_anonymous=True,
                type=Poll.REGULAR,
                allows_multiple_answers=False,
                allows_revoting=False,
                members_only=False,
            ),
        )
        assert [handler for handler in app.handlers[0] if handler.check_update(vote)] == []

    def test_the_reminder_zone_comes_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Set as a real variable: a keyword argument skips the source that parses it."""
        monkeypatch.setenv("REMINDER_TIMEZONE", "america/chicago")
        app = bot.build(make_settings())
        assert app.bot_data["reminder_zone"] == "America/Chicago"

    def test_a_zone_that_does_not_exist_stops_startup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("REMINDER_TIMEZONE", "CST")
        with pytest.raises(ValueError, match="REMINDER_TIMEZONE"):
            make_settings()

    def test_a_modellist_page_tap_is_routed(self) -> None:
        app = bot.build(make_settings())
        assert self.routed(app, self.callback(data="ml:page:2"))

    def test_a_search_toggle_tap_is_routed(self) -> None:
        app = bot.build(make_settings())
        assert self.routed(app, self.callback(data="search:off"))

    def test_effort_is_routed_typed_and_tapped(self) -> None:
        app = bot.build(make_settings())
        entity = (MessageEntity(type=MessageEntity.BOT_COMMAND, offset=0, length=7),)
        typed = self.message(text="/effort high", entities=entity)
        assert typed.message is not None
        typed.message.set_bot(MagicMock(username="gptbot"))
        assert self.claimed_by(app, typed) == ["effort"]
        assert self.claimed_by(app, self.callback(data="effort:high")) == ["on_effort_selected"]

    def test_a_reminder_cancel_tap_is_routed(self) -> None:
        app = bot.build(make_settings())
        assert self.routed(app, self.callback(data="rem:cancel:1"))

    def test_a_reminder_undo_tap_is_routed(self) -> None:
        app = bot.build(make_settings())
        assert self.routed(app, self.callback(data="rem:undo:1"))

    def test_a_memory_delete_tap_is_routed(self) -> None:
        app = bot.build(make_settings())
        assert self.routed(app, self.callback(data="mem:del:1"))

    def test_a_quote_reaches_its_handler_as_a_reply_and_alone(self) -> None:
        """Phase 30: /quote saves when it replies, and posts or searches when it does not."""
        app = bot.build(make_settings())
        group = Chat(id=-100, type=Chat.SUPERGROUP)
        said = Message(
            message_id=5,
            date=dt.datetime.now(tz=dt.UTC),
            chat=group,
            from_user=User(id=9, first_name="Marlo", is_bot=False),
            text="pineapple belongs on pizza",
        )
        entity = (MessageEntity(type=MessageEntity.BOT_COMMAND, offset=0, length=6),)
        for update in (
            self.message(text="/quote", entities=entity, chat=group, reply_to_message=said),
            self.message(text="/quote pizza", entities=entity, chat=group),
            self.message(text="/quote", entities=entity),
        ):
            assert update.message is not None
            update.message.set_bot(MagicMock(username="gptbot"))
            assert self.claimed_by(app, update) == ["quote"]

    def test_a_quote_delete_tap_is_routed(self) -> None:
        app = bot.build(make_settings())
        assert self.claimed_by(app, self.callback(data="quote:del:1")) == ["on_quote_action"]

    def test_a_persona_tap_is_routed(self) -> None:
        app = bot.build(make_settings())
        assert self.routed(app, self.callback(data="persona:roast"))

    def test_a_search_tap_is_routed_with_search_off_bot_wide(self) -> None:
        """A button from before LLM_WEB_SEARCH went off must still be answered."""
        app = bot.build(make_settings(llm_web_search=False))
        assert self.routed(app, self.callback(data="search:on"))

    def test_no_keyboard_claims_anothers_buttons(self) -> None:
        """Several can be on screen at once, so one pattern matching two would
        send a page turn to the pin handler, or a pin to the search switch."""
        app = bot.build(make_settings())
        for data in (
            "pin:a/b",
            "pin:auto",
            "pin:noop",
            "pin:claude",
            "pin:anthropic:claude-fable-5-2",
            "effort:low",
            "ml:pin:a/b",
            "ml:page:1",
            "ml:auto",
            "search:on",
            "search:off",
            "persona:roast",
            "persona:default",
            "rem:cancel:1",
            "rem:undo:1",
            "mem:del:1",
            "mem:keep:1",
            "mem:forget:1",
            "cmp:abc123:0",
            "quote:del:1",
        ):
            update = self.callback(data=data)
            claimed = [
                h
                for h in app.handlers[0]
                if isinstance(h, CallbackQueryHandler) and h.check_update(update)
            ]
            assert len(claimed) == 1, (data, claimed)

    def test_an_unrelated_callback_is_not_claimed(self) -> None:
        """The pattern keeps this handler off callbacks it was not built for."""
        app = bot.build(make_settings())
        assert not self.routed(app, self.callback(data="something:else"))

    # Commands are deliberately not checked this way. CommandHandler.check_update
    # resolves /start@botname, which needs the bot's username, which needs a real
    # initialize() and therefore the network. The command set is asserted in
    # test_builds_with_expected_handlers instead.


class TestCallbackAccessControl:
    """A button persists in chat history and stays tappable indefinitely.

    Long after it was sent, by anyone who can see the message, including a
    group member who is not on the allowlist. The guard covers callbacks like
    any other update because they carry effective_user and effective_chat, but
    that is a property worth asserting rather than assuming.
    """

    def handler(self, app: Any, update: Update) -> CallbackQueryHandler:  # type: ignore[type-arg]
        """The callback handler that claims this update.

        Selected by what it matches rather than by being the only one: there
        are several keyboards now, and counting handlers is the habit that let
        the unregistered attachment handler ship.
        """
        found = [
            h
            for h in app.handlers[0]
            if isinstance(h, CallbackQueryHandler) and h.check_update(update)
        ]
        assert len(found) == 1, found
        return found[0]

    async def test_a_stranger_tapping_a_button_never_reaches_the_handler(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = False

        async def on_selected(update: Any, context: Any) -> None:
            nonlocal called
            called = True

        monkeypatch.setattr(commands, "on_model_selected", on_selected)
        app = bot.build(make_settings(allowed_user_ids={111}))
        update = TestUpdatesAreRouted().callback(user_id=999)

        await self.handler(app, update).callback(update, MagicMock())

        assert not called

    async def test_an_allowlisted_user_reaches_the_handler(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The guard must not refuse everyone, which would pass the test above."""
        called = False

        async def on_selected(update: Any, context: Any) -> None:
            nonlocal called
            called = True

        monkeypatch.setattr(commands, "on_model_selected", on_selected)
        app = bot.build(make_settings(allowed_user_ids={111}))
        update = TestUpdatesAreRouted().callback(user_id=111)

        await self.handler(app, update).callback(update, MagicMock())

        assert called

    async def test_a_stranger_cannot_reach_a_reminder_button(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = False

        async def on_action(update: Any, context: Any) -> None:
            nonlocal called
            called = True

        monkeypatch.setattr(reminder_handlers, "on_reminder_action", on_action)
        app = bot.build(make_settings(allowed_user_ids={111}))
        update = TestUpdatesAreRouted().callback(data="rem:cancel:1", user_id=999)

        await self.handler(app, update).callback(update, MagicMock())

        assert not called

    async def test_a_stranger_cannot_reach_a_memory_button(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = False

        async def on_action(update: Any, context: Any) -> None:
            nonlocal called
            called = True

        monkeypatch.setattr(memory_handlers, "on_memory_action", on_action)
        app = bot.build(make_settings(allowed_user_ids={111}))
        update = TestUpdatesAreRouted().callback(data="mem:del:1", user_id=999)

        await self.handler(app, update).callback(update, MagicMock())

        assert not called

    async def test_a_stranger_cannot_switch_search_back_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Turning search on is spend, and the button outlives the message."""
        called = False

        async def on_toggled(update: Any, context: Any) -> None:
            nonlocal called
            called = True

        monkeypatch.setattr(commands, "on_search_toggled", on_toggled)
        app = bot.build(make_settings(allowed_user_ids={111}))
        update = TestUpdatesAreRouted().callback(data="search:on", user_id=999)

        await self.handler(app, update).callback(update, MagicMock())

        assert not called


def test_builds_even_with_an_empty_allowlist() -> None:
    """It warns and refuses every update, but it must not fail to start."""
    application = bot.build(make_settings(allowed_user_ids=set()))
    assert application.handlers[0]


class TestOperationalWiring:
    """Things that are easy to build and forget to connect.

    Bucket pruning was written and tested a phase before anything called it,
    which is the same failure as the unregistered attachment handler: working
    code that is never reached.
    """

    def test_update_tracking_runs_before_the_handlers(self) -> None:
        """Group -1 sees every update, including ones the bot goes on to ignore."""
        app = bot.build(make_settings())
        assert -1 in app.handlers
        assert app.handlers[-1]

    def test_a_prune_job_is_scheduled(self) -> None:
        app = bot.build(make_settings())
        assert app.job_queue is not None
        names = [job.name or "" for job in app.job_queue.jobs()]
        assert any("prune" in name for name in names), names

    def test_a_reminder_delivery_job_is_scheduled(self) -> None:
        """A reminder stored with nothing polling for it never arrives, and no test notices."""
        app = bot.build(make_settings())
        assert app.job_queue is not None
        names = [job.name or "" for job in app.job_queue.jobs()]
        assert "deliver_due" in names, names

    def test_the_credit_notice_job_is_scheduled(self) -> None:
        """A heads-up nothing polls for never goes out, and no unit test notices."""
        app = bot.build(make_settings())
        assert app.job_queue is not None
        names = [job.name or "" for job in app.job_queue.jobs()]
        assert "post_credit_notices" in names, names

    def test_group_traffic_is_counted_and_flushed(self) -> None:
        """A counter nothing flushes loses every count at the next deploy."""
        from gptbot.core.traffic import TrafficCounter
        from gptbot.handlers import chat as chat_handler

        app = bot.build(make_settings(allowed_chat_ids={-100}))
        assert app.job_queue is not None
        names = [job.name or "" for job in app.job_queue.jobs()]
        assert "_flush_traffic" in names, names
        assert isinstance(app.bot_data[chat_handler.TRAFFIC_KEY], TrafficCounter)
        assert app.bot_data[chat_handler.ALLOWED_CHATS_KEY] == frozenset({-100})

    def test_the_groups_kept_for_good_reach_the_handlers(self) -> None:
        from gptbot.handlers.archive import ARCHIVE_CHATS_KEY

        assert bot.build(make_settings()).bot_data[ARCHIVE_CHATS_KEY] == frozenset()
        app = bot.build(make_settings(archive_chat_ids={-100}))
        assert app.bot_data[ARCHIVE_CHATS_KEY] == frozenset({-100})

    def test_chatter_is_purged_and_watching_knows_it(self) -> None:
        """Watching fails closed: the flag capture requires exists only with the job."""
        from gptbot.handlers import chat as chat_handler

        app = bot.build(make_settings())
        assert app.job_queue is not None
        names = [job.name or "" for job in app.job_queue.jobs()]
        assert "purge_chatter" in names, names
        assert app.bot_data[chat_handler.CHATTER_PURGE_KEY] is True

    def test_recall_is_sized_from_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """0 turns it off; the handler reads it from bot_data on every turn."""
        assert bot.build(make_settings()).bot_data[chat_handlers.RECALL_KEY] == 2000
        monkeypatch.setenv("HISTORY_RECALL_TOKENS", "0")
        assert bot.build(make_settings()).bot_data[chat_handlers.RECALL_KEY] == 0

    def test_conversation_is_purged_on_the_window_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A retention setting nothing schedules is a promise nobody keeps."""
        monkeypatch.setenv("HISTORY_KEEP_DAYS", "7")

        app = bot.build(make_settings())
        assert app.job_queue is not None
        names = [job.name or "" for job in app.job_queue.jobs()]
        assert "purge_history" in names, names
        assert app.bot_data[commands.HISTORY_KEEP_KEY] == dt.timedelta(days=7)

    def test_the_chime_job_is_scheduled_with_the_limits_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Set as real environment variables, the way the dev image passes them."""
        import datetime as dt

        from gptbot.handlers import chat as chat_handler
        from gptbot.handlers import chime

        monkeypatch.setenv("CHIME_DAILY_CAP", "3")
        monkeypatch.setenv("CHIME_QUIET_SECONDS", "120")
        app = bot.build(make_settings())
        assert app.job_queue is not None
        names = [job.name or "" for job in app.job_queue.jobs()]
        assert "check_chats" in names, names
        limits = app.bot_data[chime.LIMITS_KEY]
        assert (limits.daily_cap, limits.quiet) == (3, dt.timedelta(seconds=120))
        assert isinstance(app.bot_data[chime.STATE_KEY], chime.ChimeState)
        assert app.bot_data[chat_handler.ADDRESSED_KEY] == {}
        # Phase 31: reacting is off unless switched on.
        assert (limits.reactions, limits.reaction_cap) == (False, 6)

    def test_chime_reactions_are_switched_on_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Set as real environment variables, the way the dev image passes them."""
        from gptbot.handlers import chime

        monkeypatch.setenv("CHIME_REACTIONS", "true")
        monkeypatch.setenv("CHIME_REACTION_DAILY_CAP", "3")
        limits = bot.build(make_settings()).bot_data[chime.LIMITS_KEY]
        assert (limits.reactions, limits.reaction_cap) == (True, 3)

    def test_the_role_cache_is_registered(self) -> None:
        """Without it every group message silently loses its admin status."""
        from gptbot.core.identity import RoleCache
        from gptbot.handlers import chat as chat_handler

        app = bot.build(make_settings())
        assert isinstance(app.bot_data[chat_handler.ROLES_KEY], RoleCache)

    def test_health_server_and_state_are_registered(self) -> None:
        from gptbot.health import HealthServer, HealthState

        app = bot.build(make_settings())
        assert isinstance(app.bot_data[bot.HEALTH_KEY], HealthServer)
        assert isinstance(app.bot_data[bot.HEALTH_STATE_KEY], HealthState)

    async def test_pruning_actually_drops_idle_buckets(self) -> None:
        """Exercise the scheduled callback, not just its existence."""
        from unittest.mock import MagicMock

        from gptbot.core.ratelimit import RateLimiter
        from gptbot.handlers import chat as chat_handler

        clock = [1000.0]
        limiter = RateLimiter(capacity=2, per_minute=60.0, now=lambda: clock[0])
        for user in range(4):
            limiter.check(user)
        assert limiter.tracked_users == 4

        context = MagicMock()
        context.application.bot_data = {chat_handler.LIMITER_KEY: limiter}

        clock[0] += bot.PRUNE_IDLE_SECONDS * 2
        await bot._prune_buckets(context)  # noqa: SLF001

        assert limiter.tracked_users == 0


class TestClaudeWiring:
    """Phase 17: a Claude client built and not handed to the chain answers nothing."""

    async def test_a_claude_head_reaches_the_chain_through_the_claude_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gptbot.llm.chain import ModelChain
        from gptbot.llm.claude import ClaudeClient

        monkeypatch.setenv("LLM_PRIMARY_MODEL", "anthropic:claude-opus-5-5")
        monkeypatch.setenv("LLM_FALLBACK_MODELS", "google/gemini-3.8-flash")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("LLM_CLAUDE_EFFORT", "high")

        app = bot.build(make_settings())

        claude = app.bot_data[chat_handlers.CLAUDE_KEY]
        assert isinstance(claude, ClaudeClient)
        chain = app.bot_data[chat_handlers.CHAIN_KEY]
        assert isinstance(chain, ModelChain)
        assert chain.primary == "anthropic:claude-opus-5-5"
        assert chain.claude_effort == "high"
        # The client the chain will call is the one shutdown closes.
        assert chain._claude is claude
        # An hour-long cache unless the environment says otherwise.
        assert claude._cache_ttl == "1h"
        # No search location unless the environment names one.
        assert claude._search_location == {}
        await claude.aclose()

    async def test_the_model_listing_is_read_soon_after_startup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A start time already past when the scheduler starts waits a whole interval."""
        monkeypatch.setenv("LLM_PRIMARY_MODEL", "anthropic:claude-opus-5-5")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        built = dt.datetime.now(tz=dt.UTC)

        app = bot.build(make_settings())

        assert app.job_queue is not None
        [job] = [
            job
            for job in app.job_queue.scheduler.get_jobs()
            if job.name == "_refresh_claude_models"
        ]
        delay = (job.trigger.start_date - built).total_seconds()
        assert 4 <= delay <= 30
        await app.bot_data[chat_handlers.CLAUDE_KEY].aclose()

    async def test_the_search_location_reaches_the_claude_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gptbot.llm.claude import ClaudeClient

        monkeypatch.setenv("LLM_PRIMARY_MODEL", "anthropic:claude-opus-5-5")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("LLM_WEB_SEARCH_CITY", "Springfield")
        monkeypatch.setenv("LLM_WEB_SEARCH_COUNTRY", "zz")

        app = bot.build(make_settings())

        claude = app.bot_data[chat_handlers.CLAUDE_KEY]
        assert isinstance(claude, ClaudeClient)
        assert claude._search_location == {"city": "Springfield", "country": "ZZ"}
        await claude.aclose()

    async def test_code_execution_is_the_owners_switch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Off unless .env says so, set as a real environment variable."""
        from gptbot.llm.claude import ClaudeClient

        monkeypatch.setenv("LLM_PRIMARY_MODEL", "anthropic:claude-opus-5-5")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        off = bot.build(make_settings()).bot_data[chat_handlers.CLAUDE_KEY]
        assert isinstance(off, ClaudeClient)
        assert off._code_execution is False
        await off.aclose()

        monkeypatch.setenv("LLM_CODE_EXECUTION", "true")
        on = bot.build(make_settings()).bot_data[chat_handlers.CLAUDE_KEY]
        assert isinstance(on, ClaudeClient)
        assert on._code_execution is True
        await on.aclose()

    def test_without_a_claude_entry_no_claude_client_is_built(self) -> None:
        app = bot.build(make_settings())
        assert chat_handlers.CLAUDE_KEY not in app.bot_data


class TestTheCheckChainWiring:
    def test_a_check_model_gets_its_own_chain_sharing_the_credit_wall(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gptbot.handlers import chime as chime_handlers
        from gptbot.llm.chain import ModelChain

        monkeypatch.setenv("LLM_PRIMARY_MODEL", "anthropic:claude-opus-5-5")
        monkeypatch.setenv("LLM_FALLBACK_MODELS", "google/gemini-3.8-flash,z-ai/glm-5.2:free")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("CHIME_CHECK_MODEL", "anthropic:claude-haiku-5-5")

        app = bot.build(make_settings())

        check = app.bot_data[chime_handlers.CHECK_CHAIN_KEY]
        assert isinstance(check, ModelChain)
        assert check.chain == ["anthropic:claude-haiku-5-5", "google/gemini-3.8-flash"]
        assert check.credit is app.bot_data[chat_handlers.CHAIN_KEY].credit

    def test_without_a_check_model_there_is_no_check_chain(self) -> None:
        from gptbot.handlers import chime as chime_handlers

        assert chime_handlers.CHECK_CHAIN_KEY not in bot.build(make_settings()).bot_data
