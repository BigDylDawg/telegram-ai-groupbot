"""Inline buttons the bot draws in more than one place.

A greyed-out button is Bot API 10.3's `disabled` field (DisabledButton, an
empty object), which python-telegram-bot 22.8 does not model, so it rides as
an API keyword. It carries no callback data: tapping it does nothing, and
Telegram sends no update for it. Hand-probed 2026-11-30: accepted and
returned as {"text": ..., "disabled": {}}. No style rides on one: only text
and `disabled` were probed.

PTB leaves `api_kwargs` out of a button's equality, so a disabled button
compares equal to a plain one with the same text: a test checks `to_dict()`.
"""

from __future__ import annotations

from telegram import InlineKeyboardButton


def disabled_button(text: str) -> InlineKeyboardButton:
    """A button shown greyed out, which does nothing when tapped."""
    return InlineKeyboardButton(text, api_kwargs={"disabled": {}})
