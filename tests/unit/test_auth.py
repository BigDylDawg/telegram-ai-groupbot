from __future__ import annotations

import datetime as dt

import pytest
from telegram import Chat, Message, Update, User

from gptbot.auth import is_allowed, require_allowlist
from gptbot.config import Settings

ALLOWED_USER = 111
ALLOWED_CHAT = -100
STRANGER = 999


def make_update(user_id: int, chat_id: int) -> Update:
    chat = Chat(id=chat_id, type=Chat.PRIVATE if chat_id > 0 else Chat.GROUP)
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=chat,
        from_user=User(id=user_id, first_name="T", is_bot=False),
        text="hello",
    )
    return Update(update_id=1, message=message)


def test_allowlisted_user_is_allowed(settings: Settings) -> None:
    assert is_allowed(settings, ALLOWED_USER, STRANGER)


def test_allowlisted_chat_admits_any_member(settings: Settings) -> None:
    """A group on the list works for everyone in it, without listing each member."""
    assert is_allowed(settings, STRANGER, ALLOWED_CHAT)


def test_stranger_in_stranger_chat_is_refused(settings: Settings) -> None:
    assert not is_allowed(settings, STRANGER, STRANGER)


def test_empty_allowlist_refuses_everyone() -> None:
    """An unset environment variable must not be what opens the bot up."""
    wide_open = Settings(
        telegram_bot_token="t",  # type: ignore[arg-type]
        openrouter_api_key="k",  # type: ignore[arg-type]
        _env_file=None,  # type: ignore[call-arg]
    )
    assert not wide_open.has_allowlist
    assert not is_allowed(wide_open, ALLOWED_USER, ALLOWED_CHAT)
    assert not is_allowed(wide_open, None, None)


def test_missing_ids_are_refused_not_crashed(settings: Settings) -> None:
    assert not is_allowed(settings, None, None)


async def test_decorator_runs_the_handler_for_an_allowlisted_user(settings: Settings) -> None:
    calls: list[str] = []

    @require_allowlist(settings)
    async def handler(update: Update, context: object) -> None:
        calls.append("ran")

    await handler(make_update(ALLOWED_USER, ALLOWED_USER), None)  # type: ignore[arg-type]
    assert calls == ["ran"]


async def test_decorator_blocks_a_stranger_silently(settings: Settings) -> None:
    """Denied updates get no reply: a refusal confirms the bot is a live target."""
    calls: list[str] = []

    @require_allowlist(settings)
    async def handler(update: Update, context: object) -> None:
        calls.append("ran")

    await handler(make_update(STRANGER, STRANGER), None)  # type: ignore[arg-type]
    assert calls == []


@pytest.mark.parametrize("attribute", ["__name__", "__doc__"])
async def test_decorator_preserves_handler_identity(settings: Settings, attribute: str) -> None:
    """The error handler logs handler.__name__, so functools.wraps must be applied."""

    @require_allowlist(settings)
    async def named_handler(update: Update, context: object) -> None:
        """Docstring."""

    assert getattr(named_handler, attribute) is not None
    assert named_handler.__name__ == "named_handler"
