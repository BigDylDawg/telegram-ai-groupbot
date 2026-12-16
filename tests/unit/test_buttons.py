"""Button colours and greyed-out buttons (Phase 40c).

A style is Bot API 9.4's `style`; a greyed-out button is Bot API 10.3's
`disabled`, which python-telegram-bot does not model. PTB leaves
`api_kwargs` out of a button's equality, so these check `to_dict()`: a
disabled button compares equal to a plain one with the same text.
The RSVP and /compare keyboards are checked in their own test files.
"""

from __future__ import annotations

from typing import Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from gptbot.core.buttons import disabled_button
from gptbot.db.models import Memory, Reminder
from gptbot.handlers import memories, quotes, reminders


def buttons(markup: InlineKeyboardMarkup) -> list[dict[str, Any]]:
    return [button for row in markup.to_dict()["inline_keyboard"] for button in row]


class TestDisabled:
    def test_it_is_text_and_an_empty_disabled_object_only(self) -> None:
        assert disabled_button("Closed").to_dict() == {"text": "Closed", "disabled": {}}

    def test_equality_cannot_tell_it_from_a_plain_one(self) -> None:
        # Why every test here reads to_dict(): == would pass a regression.
        assert disabled_button("x") == InlineKeyboardButton("x")


class TestRedButtons:
    def test_a_reminders_cancel_is_red(self) -> None:
        assert buttons(reminders.undo_keyboard(4)) == [
            {"text": "Cancel", "callback_data": "rem:undo:4", "style": "danger"}
        ]

    def test_each_cancel_on_the_list_is_red(self) -> None:
        waiting = [Reminder(id=n, chat_id=7, text="x") for n in (3, 5)]
        assert [
            (b["callback_data"], b["style"]) for b in buttons(reminders.list_keyboard(waiting))
        ] == [("rem:cancel:3", "danger"), ("rem:cancel:5", "danger")]

    def test_each_memory_delete_is_red(self) -> None:
        kept = [Memory(id=n, chat_id=7, user_id=1, text="x") for n in (8, 9)]
        assert [
            (b["callback_data"], b["style"]) for b in buttons(memories.list_keyboard(kept))
        ] == [(f"{memories.DELETE_PREFIX}8", "danger"), (f"{memories.DELETE_PREFIX}9", "danger")]

    def test_a_quotes_delete_is_red(self) -> None:
        assert buttons(quotes.delete_keyboard(12)) == [
            {
                "text": quotes.DELETE_LABEL,
                "callback_data": f"{quotes.DELETE_PREFIX}12",
                "style": "danger",
            }
        ]
