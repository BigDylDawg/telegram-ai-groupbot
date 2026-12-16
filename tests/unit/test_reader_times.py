"""Times the bot writes, marked so each reader can see them in their own zone (Phase 40b).

Telegram's `<tg-time>` (Bot API 9.5) on bot-written HTML only: the helper in
core/formatting.py, and every message that now carries one.
"""

from __future__ import annotations

import datetime as dt
import re
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest

from gptbot.core.formatting import TIME_AS_WRITTEN, TIME_LOCAL, time_tag
from gptbot.db.models import Reminder
from gptbot.handlers import commands
from gptbot.handlers import reminders as handler
from gptbot.llm.chain import ModelChain

DUE = dt.datetime(2026, 12, 3, 18, 0, tzinfo=dt.UTC)
UNIX = int(DUE.timestamp())
CHICAGO = ZoneInfo("America/Chicago")


class TestTheTag:
    def test_the_moment_is_the_utc_unix_time(self) -> None:
        assert time_tag(DUE, "then") == f'<tg-time unix="{UNIX}">then</tg-time>'
        assert UNIX == 1796320800

    def test_the_same_moment_in_another_zone_is_the_same_unix_time(self) -> None:
        assert time_tag(DUE.astimezone(CHICAGO), "then") == time_tag(DUE, "then")

    def test_the_text_is_escaped(self) -> None:
        tag = time_tag(DUE, "<b>a & b</b>")
        assert ">&lt;b&gt;a &amp; b&lt;/b&gt;</tg-time>" in tag

    @pytest.mark.parametrize("fmt", ["r", "w", "d", "D", "t", "T", "wDt", "wdT", "Dt", "wD"])
    def test_a_format_telegram_accepts(self, fmt: str) -> None:
        assert time_tag(DUE, "then", fmt) == (
            f'<tg-time unix="{UNIX}" format="{fmt}">then</tg-time>'
        )

    def test_the_empty_format_is_left_out(self) -> None:
        assert "format" not in time_tag(DUE, "then", TIME_AS_WRITTEN)

    @pytest.mark.parametrize("fmt", ["rw", "x", "Dw", "tT", "dD", 'w"><b', "wDt "])
    def test_a_format_telegram_refuses_is_never_sent(self, fmt: str) -> None:
        """Falls back to the text as written: it runs inside jobs, so it never raises."""
        assert time_tag(DUE, "then", fmt) == f'<tg-time unix="{UNIX}">then</tg-time>'

    def test_a_naive_time_is_read_as_utc(self) -> None:
        """SQLite hands stored times back naive, and every stored time is UTC."""
        assert time_tag(DUE.replace(tzinfo=None), "then") == time_tag(
            DUE.astimezone(dt.UTC).replace(tzinfo=None).replace(tzinfo=dt.UTC), "then"
        )

    def test_the_shipped_formats_are_valid(self) -> None:
        for fmt in (TIME_LOCAL, handler.DUE_TIME_FORMAT, handler.LATE_TIME_FORMAT):
            time_tag(DUE, "then", fmt)


def tags(html: str) -> list[tuple[str, str]]:
    """Every tg-time in `html`: its unix value and visible text."""
    return re.findall(r'<tg-time unix="(\d+)"(?: format="[^"]*")?>([^<]*)</tg-time>', html)


class TestReminders:
    def test_the_confirmation_says_the_time_understood_as_written(self) -> None:
        now = DUE - dt.timedelta(hours=3)
        said = handler.render_confirmation(DUE, "call mum", now, CHICAGO)
        # Visible as the chat-zone text, zone named, so a misread time is caught.
        assert tags(said) == [(str(UNIX), "Thu 3 Dec, 12:00 CST")]
        assert f'<b><tg-time unix="{UNIX}">Thu 3 Dec, 12:00 CST</tg-time></b>' in said
        assert "(in 3 hours):\ncall mum" in said

    def test_a_series_confirmation_marks_its_first_time(self) -> None:
        now = DUE - dt.timedelta(days=1)
        said = handler.render_confirmation(DUE, "stretch", now, CHICAGO, repeat="daily", anchor=DUE)
        assert tags(said) == [(str(UNIX), "Thu 3 Dec, 12:00 CST")]
        assert "starting <tg-time" in said

    def test_a_listed_series_marks_its_end_in_its_own_zone(self) -> None:
        ends = DUE + dt.timedelta(days=7)
        series = Reminder(
            id=1,
            chat_id=7,
            text="stretch",
            due_at=DUE,
            repeat="daily",
            timezone="America/Chicago",
            anchor_at=DUE,
            ends_at=ends,
        )
        listed = handler.render_list([series], DUE - dt.timedelta(hours=1), ZoneInfo("UTC"))
        assert tags(listed) == [
            (str(UNIX), "Thu 3 Dec, 18:00 UTC"),
            (str(int(ends.timestamp())), "Thu 10 Dec, 12:00 CST"),
        ]
        assert "repeating every day at 12:00 America/Chicago until <tg-time" in listed

    def test_the_list_marks_each_due_time(self) -> None:
        later = DUE + dt.timedelta(days=1)
        waiting = [
            Reminder(id=1, chat_id=7, text="a", due_at=DUE),
            Reminder(id=2, chat_id=7, text="b & c", due_at=later),
        ]
        listed = handler.render_list(waiting, DUE - dt.timedelta(hours=1), CHICAGO)
        assert tags(listed) == [
            (str(UNIX), "Thu 3 Dec, 12:00 CST"),
            (str(int(later.timestamp())), "Fri 4 Dec, 12:00 CST"),
        ]
        assert ": b &amp; c" in listed

    def test_a_late_reminder_draws_its_due_time_for_the_reader(self) -> None:
        reminder = Reminder(id=1, chat_id=7, text="call", due_at=DUE, timezone="America/Chicago")
        sent = handler.render_delivery(reminder, DUE + dt.timedelta(hours=1))
        assert (
            f'<i>Late: this was due <tg-time unix="{UNIX}" format="{handler.LATE_TIME_FORMAT}">'
            "Thu 3 Dec, 12:00 CST</tg-time>.</i>"
        ) in sent

    def test_one_on_time_carries_no_tag(self) -> None:
        reminder = Reminder(id=1, chat_id=7, text="call", due_at=DUE)
        assert "tg-time" not in handler.render_delivery(reminder, DUE)

    def test_the_models_note_never_carries_a_tag(self) -> None:
        # reading.when feeds the set_reminder note, which the model reads.
        assert "<" not in handler.reading.when(DUE, CHICAGO)


class TestTheCreditWall:
    def test_stats_draws_the_walls_end_for_the_reader(self) -> None:
        chain = MagicMock(spec=ModelChain)
        chain.credit.stands.return_value = True
        chain.credit.until = DUE.astimezone(CHICAGO)
        lines = commands.render_credit({commands.CHAIN_KEY: chain}, 1.0, 1)
        [line] = [line for line in lines if "tried again" in line]
        assert line == (
            "Spent for now, so OpenRouter answers. Claude is tried again after "
            f'<tg-time unix="{UNIX}" format="{commands.CREDIT_WALL_TIME_FORMAT}">'
            "03 December 18:00 UTC</tg-time>."
        )
