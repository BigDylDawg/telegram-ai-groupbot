"""The last-resort error handler: what reaches the log, and at what level."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Message, Update, User
from telegram.error import BadRequest, NetworkError, TimedOut

from gptbot.handlers import errors


class RecordingLog:
    """Stands in for the module's logger, keeping level, event and fields."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def error(self, event: str, **fields: Any) -> None:
        self.calls.append(("error", event, fields))

    def warning(self, event: str, **fields: Any) -> None:
        self.calls.append(("warning", event, fields))

    @property
    def events(self) -> list[tuple[str, str]]:
        return [(level, event) for level, event, _ in self.calls]


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> RecordingLog:
    recorder = RecordingLog()
    monkeypatch.setattr(errors, "log", recorder)
    return recorder


@pytest.fixture
def apology(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(errors, "reply", mock)
    return mock


def context_with(error: Exception) -> MagicMock:
    context = MagicMock()
    context.error = error
    return context


def make_update() -> Update:
    message = Message(
        message_id=1,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text="hello",
    )
    return Update(update_id=1, message=message)


class TestNetworkBlipsAreWarnings:
    """The long poll's nightly Bad Gateway is retried by the library and loses nothing.

    Logged as unhandled_exception it was 34 error lines in twelve days and the
    only error-level event in the log, which trains the reader to skip them.
    """

    @pytest.mark.parametrize(
        "error", [NetworkError("Bad Gateway"), NetworkError("httpx.ReadError: "), TimedOut()]
    )
    async def test_a_network_error_with_no_update_is_a_warning(
        self, log: RecordingLog, apology: AsyncMock, error: Exception
    ) -> None:
        await errors.on_error(None, context_with(error))

        assert log.events == [("warning", "telegram_network_error")]
        apology.assert_not_awaited()

    async def test_the_warning_carries_the_error_but_no_traceback(
        self, log: RecordingLog, apology: AsyncMock
    ) -> None:
        await errors.on_error(None, context_with(NetworkError("Bad Gateway")))

        ((_, _, fields),) = log.calls
        assert "exc_info" not in fields
        assert fields["error_type"] == "NetworkError"
        assert "Bad Gateway" in fields["error"]

    async def test_a_bad_request_with_no_update_is_still_an_error(
        self, log: RecordingLog, apology: AsyncMock
    ) -> None:
        """BadRequest subclasses NetworkError, and it is a bug rather than a blip."""
        await errors.on_error(None, context_with(BadRequest("Can't parse entities")))

        assert log.events == [("error", "unhandled_exception")]

    async def test_any_other_error_with_no_update_is_still_an_error(
        self, log: RecordingLog, apology: AsyncMock
    ) -> None:
        await errors.on_error(None, context_with(RuntimeError("boom")))

        assert log.events == [("error", "unhandled_exception")]

    async def test_a_network_error_while_handling_a_message_is_still_an_error(
        self, log: RecordingLog, apology: AsyncMock
    ) -> None:
        """Someone was owed a reply there, so it is not a blip to shrug off."""
        await errors.on_error(make_update(), context_with(NetworkError("Bad Gateway")))

        assert log.events == [("error", "unhandled_exception")]
        apology.assert_awaited_once()
