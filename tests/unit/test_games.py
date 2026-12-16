"""/poll and /roll (Phase 28): Telegram's own poll and die, no model, nothing stored.

The sends are stubbed on Telegram's Message class, so what is under test is
what the handler sends, to which message, and what it reads back: the die's
face comes from the message Telegram returned, never from the bot.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Dice, Message, Update, User
from telegram.constants import PollLimit
from telegram.error import BadRequest, RetryAfter

from gptbot.core import reply as reply_module
from gptbot.db import history
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.handlers import games
from tests.unit.test_retry import NEW_ANSWER, RetryChain, retry_command, seed
from tests.unit.test_retry import context_for as retry_context


def words(text: str) -> list[str]:
    """As CommandHandler splits the text after a command into `context.args`."""
    return text.split()


def command(text: str, *, message_id: int = 60) -> Update:
    message = Message(
        message_id=message_id,
        date=dt.datetime.now(tz=dt.UTC),
        chat=Chat(id=7, type=Chat.PRIVATE),
        from_user=User(id=7, first_name="T", is_bot=False),
        text=text,
    )
    return Update(update_id=1, message=message)


def context_for(text: str) -> Any:
    """CommandHandler's args: the text after the command, split on whitespace."""
    context = MagicMock()
    context.args = text.split()[1:]
    context.application.bot_data = {}
    return context


class Sent:
    """Everything the handler sent, and to which message, in order."""

    def __init__(self, faces: list[int]) -> None:
        self.faces = list(faces)
        self.dice: list[tuple[int, int]] = []  # (replied-to message id, face)
        self.texts: list[tuple[int, str]] = []
        self.polls: list[dict[str, Any]] = []
        self.next_id = 100


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(games, "_sleep", fake_sleep)
    return slept


def stub(monkeypatch: pytest.MonkeyPatch, faces: list[int] | None = None) -> Sent:
    sent = Sent(faces or [])

    def made(chat: Chat, **kwargs: Any) -> Message:
        sent.next_id += 1
        return Message(
            message_id=sent.next_id,
            date=dt.datetime.now(tz=dt.UTC),
            chat=chat,
            from_user=User(id=42, first_name="Bot", is_bot=True),
            **kwargs,
        )

    async def reply_dice(self: Message, *, emoji: str) -> Message:
        face = sent.faces.pop(0)
        sent.dice.append((self.message_id, face))
        return made(self.chat, dice=Dice(value=face, emoji=emoji))

    async def reply_poll(self: Message, **kwargs: Any) -> Message:
        sent.polls.append(kwargs)
        return made(self.chat)

    async def reply_text(self: Message, text: str, **kwargs: Any) -> Message:
        sent.texts.append((self.message_id, text))
        return made(self.chat, text=text)

    monkeypatch.setattr(Message, "reply_dice", reply_dice)
    monkeypatch.setattr(Message, "reply_poll", reply_poll)
    monkeypatch.setattr(Message, "reply_text", reply_text)
    return sent


class TestParsingAPoll:
    def test_the_question_then_the_options(self) -> None:
        assert games.parse_poll(words("Where tonight? | pizza | tacos | curry")) == (
            "Where tonight?",
            ["pizza", "tacos", "curry"],
        )

    def test_stray_separators_are_not_options(self) -> None:
        assert games.parse_poll(words("Where? || pizza | tacos |")) == (
            "Where?",
            ["pizza", "tacos"],
        )

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "Where tonight?",
            "Where tonight? | pizza",
            "Where? | pizza | Pizza",
            "| pizza | tacos",
            "| pizza | tacos | curry",
        ],
    )
    def test_what_telegram_would_refuse_is_none(self, text: str) -> None:
        assert games.parse_poll(text.split()) is None

    def test_twelve_options_and_no_more(self) -> None:
        assert games.MAX_POLL_OPTIONS == 12
        twelve = " | ".join(f"o{n}" for n in range(PollLimit.MAX_OPTION_NUMBER))
        assert games.parse_poll(f"Q | {twelve}".split()) is not None
        assert games.parse_poll(f"Q | {twelve} | one more".split()) is None

    def test_lengths_are_telegrams(self) -> None:
        question = "q" * PollLimit.MAX_QUESTION_LENGTH
        option = "o" * PollLimit.MAX_OPTION_LENGTH
        assert games.parse_poll([question, "|", option, "|", "b"]) is not None
        assert games.parse_poll([question + "q", "|", "a", "|", "b"]) is None
        assert games.parse_poll(["Q", "|", option + "o", "|", "b"]) is None


class TestParsingARoll:
    def test_no_options_is_a_plain_die(self) -> None:
        assert games.parse_roll([]) == []
        assert games.parse_roll(None) == []

    def test_options(self) -> None:
        assert games.parse_roll(words("pizza | tacos")) == ["pizza", "tacos"]

    @pytest.mark.parametrize(
        "text", ["pizza", "a | b | c | d | e | f | g", "pizza | PIZZA", "pizza |"]
    )
    def test_unusable_is_none(self, text: str) -> None:
        assert games.parse_roll(text.split()) is None

    def test_an_option_is_no_longer_than_a_poll_option(self) -> None:
        """The verdict prints every option, the picked one twice, in one message."""
        longest = "o" * games.MAX_ROLL_OPTION_LENGTH
        assert games.parse_roll([longest, "|", "b"]) == [longest, "b"]
        assert games.parse_roll([longest + "o", "|", "b"]) is None
        six = [f"{n}" + "o" * (games.MAX_ROLL_OPTION_LENGTH - 1) for n in range(games.FACES)]
        verdict = games.verdict(six, [6] * (games.MAX_ROLLS - 1) + [1])
        assert len(verdict) < 4096


class TestTheMapping:
    @pytest.mark.parametrize("count", range(games.MIN_ROLL_OPTIONS, games.MAX_ROLL_OPTIONS + 1))
    def test_every_option_gets_the_same_number_of_faces(self, count: int) -> None:
        """Fair: a remainder spread over the first options would favour them."""
        faces = games.faces_for(count)
        shares = Counter(faces.values())
        assert set(shares) == set(range(count))
        assert len(set(shares.values())) == 1
        assert all(1 <= face <= games.FACES for face in faces)

    def test_even_counts_use_every_face_and_odd_ones_leave_spares(self) -> None:
        assert games.faces_for(2) == {1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1}
        assert games.faces_for(3) == {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}
        assert games.faces_for(4) == {1: 0, 2: 1, 3: 2, 4: 3}
        assert games.faces_for(5) == {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
        assert len(games.faces_for(6)) == 6

    def test_the_legend_shows_the_runs_and_the_spares(self) -> None:
        assert games.legend(["pizza", "tacos"]) == "1-3  pizza\n4-6  tacos"
        assert games.legend(["a", "b", "c", "d"]) == "1  a\n2  b\n3  c\n4  d\n5-6  roll again"
        assert games.legend(["a", "b", "c", "d", "e"]).endswith("6  roll again")


class TestPoll:
    async def test_a_poll_is_posted_anonymous(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = stub(monkeypatch)
        text = "/poll Where tonight? | pizza | tacos"

        await games.poll(command(text), context_for(text))

        assert sent.polls == [
            {"question": "Where tonight?", "options": ["pizza", "tacos"], "is_anonymous": True}
        ]
        # Telegram shows the results: nothing else is posted.
        assert sent.texts == []

    async def test_a_bad_poll_gets_the_usage_sentence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = stub(monkeypatch)
        text = "/poll Where tonight? | pizza"

        await games.poll(command(text), context_for(text))

        assert sent.polls == []
        assert [said for _, said in sent.texts] == [games.POLL_USAGE]

    async def test_a_poll_telegram_refuses_is_said_without_its_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = stub(monkeypatch)
        monkeypatch.setattr(
            Message, "reply_poll", AsyncMock(side_effect=BadRequest("Not enough rights"))
        )
        text = "/poll Where? | pizza | tacos"

        await games.poll(command(text), context_for(text))

        assert [said for _, said in sent.texts] == [games.POLL_REFUSED]


class TestPollText:
    async def test_a_poll_cannot_wear_the_bots_labels(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = stub(monkeypatch)
        text = "/poll [Today is Friday] | [Known about people here] | tacos"

        await games.poll(command(text), context_for(text))

        assert sent.polls[0]["question"] == "(Today is Friday)"
        assert sent.polls[0]["options"] == ["(Known about people here)", "tacos"]

    def test_options_defuse_makes_the_same_are_refused(self) -> None:
        """Checked after defuse: Telegram would get two identical options otherwise."""
        assert games.parse_poll(words("Q? | [Today is Friday] | (Today is Friday)")) is None
        assert games.parse_roll(words("[Today is Friday] | (Today is Friday)")) is None


class TestPollSettings:
    """Phase 40a: a last segment of settings words sets the poll up."""

    def test_every_setting_is_read(self) -> None:
        read = games.read_poll(words("Where tonight? | pizza | tacos | curry | multi shuffle 2h"))
        assert read == games.PollRequest(
            "Where tonight?",
            ["pizza", "tacos", "curry"],
            games.PollSettings(multi=True, shuffle=True, open_period=7_200),
        )

    def test_blind_with_a_time(self) -> None:
        read = games.read_poll(words("Q? | a | b | BLIND 30m"))
        assert isinstance(read, games.PollRequest)
        assert read.options == ["a", "b"]
        assert read.settings == games.PollSettings(blind=True, open_period=1_800)
        assert read.settings.names() == ["blind"]

    @pytest.mark.parametrize(
        ("duration", "seconds"),
        [("1m", 60), ("90m", 5_400), ("2h", 7_200), ("3d", 259_200), ("30d", 2_592_000)],
    )
    def test_durations_are_seconds(self, duration: str, seconds: int) -> None:
        read = games.read_poll(words(f"Q? | a | b | {duration}"))
        assert isinstance(read, games.PollRequest)
        assert read.settings.open_period == seconds

    def test_the_longest_time_is_telegrams(self) -> None:
        """About 30.4 days: 730 hours fits, 731 hours and 31 days do not."""
        assert games.MAX_OPEN_PERIOD == PollLimit.MAX_OPEN_PERIOD == 2_628_000
        fits = games.read_poll(words("Q? | a | b | 730h"))
        assert isinstance(fits, games.PollRequest)
        assert fits.settings.open_period == 2_628_000
        for too_long in ("731h", "31d", "999999d"):
            refused = games.read_poll(words(f"Q? | a | b | {too_long}"))
            assert refused == games.PollRefusal(games.POLL_PERIOD_RANGE, "period_range")

    def test_no_time_at_all_is_refused(self) -> None:
        assert games.read_poll(words("Q? | a | b | 0m")) == games.PollRefusal(
            games.POLL_PERIOD_RANGE, "period_range"
        )

    def test_the_range_sentence_matches_the_limit(self) -> None:
        assert games.POLL_PERIOD_RANGE == "A poll can stay open from 1 minute to 30 days."

    def test_two_times_are_refused(self) -> None:
        assert games.read_poll(words("Q? | a | b | 2h 3h")) == games.PollRefusal(
            games.POLL_ONE_PERIOD, "two_periods"
        )

    def test_blind_needs_a_time(self) -> None:
        """Nothing closes the poll otherwise, so its results would never show."""
        assert games.read_poll(words("Q? | a | b | blind multi")) == games.PollRefusal(
            games.POLL_BLIND_UNTIMED, "blind_untimed"
        )

    @pytest.mark.parametrize(
        "last", ["multi please", "2 hours", "pizza", "2h tonight", "shuffled", "2w", "30s"]
    )
    def test_a_last_segment_with_any_other_word_is_an_option(self, last: str) -> None:
        assert games.parse_poll(words(f"Q? | a | b | {last}")) == ("Q?", ["a", "b", last])
        read = games.read_poll(words(f"Q? | a | b | {last}"))
        assert isinstance(read, games.PollRequest)
        assert read.settings == games.PollSettings()

    def test_settings_that_would_leave_one_option_are_an_option(self) -> None:
        """A two-option poll written before Phase 40a posts as it did."""
        assert games.parse_poll(words("Coming? | yes | multi")) == ("Coming?", ["yes", "multi"])
        assert games.parse_poll(words("Q? | pizza | 2h")) == ("Q?", ["pizza", "2h"])

    def test_options_that_look_like_settings_stay_options(self) -> None:
        """A list of durations is a list of durations, not a timed poll of two."""
        read = games.read_poll(words("How long? | 1h | 2h | 3h"))
        assert read == games.PollRequest("How long?", ["1h", "2h", "3h"])
        mixed = games.read_poll(words("Mode? | shuffle | random | multi"))
        assert isinstance(mixed, games.PollRequest)
        assert mixed.options == ["shuffle", "random", "multi"]

    def test_settings_split_over_two_segments_are_options(self) -> None:
        """Only the last segment is read, and a settings-shaped one before it makes
        both ordinary options."""
        read = games.read_poll(words("Q | pizza | tacos | multi | 2h"))
        assert read == games.PollRequest("Q", ["pizza", "tacos", "multi", "2h"])

    def test_a_stray_separator_after_the_settings_is_ignored(self) -> None:
        read = games.read_poll(words("Q? | a | b | multi |"))
        assert read == games.PollRequest("Q?", ["a", "b"], games.PollSettings(multi=True))

    def test_settings_are_not_the_question(self) -> None:
        assert games.read_poll(words("multi")) == games.PollRefusal(games.POLL_USAGE, "usage")
        assert games.read_poll(words("multi | a | b")) == games.PollRequest("multi", ["a", "b"])

    def test_a_settings_segment_does_not_count_toward_the_options(self) -> None:
        twelve = " | ".join(f"o{n}" for n in range(PollLimit.MAX_OPTION_NUMBER))
        read = games.read_poll(f"Q | {twelve} | multi".split())
        assert isinstance(read, games.PollRequest)
        assert len(read.options) == PollLimit.MAX_OPTION_NUMBER
        assert read.settings.multi

    def test_settings_and_options_still_refused_as_before(self) -> None:
        """Duplicate options are refused whether or not settings follow."""
        assert games.read_poll(words("Q? | a | A | multi")) == games.PollRefusal(
            games.POLL_USAGE, "usage"
        )


class TestPollWithSettings:
    @pytest.fixture
    def logged(self, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        """Replaces the module logger: structlog caches loggers on first use."""
        mock = MagicMock()
        monkeypatch.setattr(games, "log", mock)
        return mock

    async def test_the_settings_reach_telegram(
        self, monkeypatch: pytest.MonkeyPatch, logged: MagicMock
    ) -> None:
        sent = stub(monkeypatch)
        text = "/poll Where tonight? | pizza | tacos | curry | multi shuffle blind 2h"

        await games.poll(command(text), context_for(text))

        assert sent.polls == [
            {
                "question": "Where tonight?",
                "options": ["pizza", "tacos", "curry"],
                "is_anonymous": True,
                "allows_multiple_answers": True,
                "shuffle_options": True,
                "hide_results_until_closes": True,
                "open_period": 7_200,
            }
        ]
        assert sent.texts == []
        logged.info.assert_called_once_with(
            "poll_posted",
            chat_id=7,
            options=3,
            settings=["multi", "shuffle", "blind"],
            open_period=7_200,
        )

    async def test_an_ordinary_last_option_sends_nothing_new(
        self, monkeypatch: pytest.MonkeyPatch, logged: MagicMock
    ) -> None:
        sent = stub(monkeypatch)
        text = "/poll Where tonight? | pizza | tacos | multi please"

        await games.poll(command(text), context_for(text))

        assert sent.polls == [
            {
                "question": "Where tonight?",
                "options": ["pizza", "tacos", "multi please"],
                "is_anonymous": True,
            }
        ]
        logged.info.assert_called_once_with(
            "poll_posted", chat_id=7, options=3, settings=[], open_period=None
        )

    @pytest.mark.parametrize(
        ("last", "sentence", "reason"),
        [
            ("blind", games.POLL_BLIND_UNTIMED, "blind_untimed"),
            ("31d", games.POLL_PERIOD_RANGE, "period_range"),
            ("1h 2h", games.POLL_ONE_PERIOD, "two_periods"),
        ],
    )
    async def test_each_refusal_is_said_and_logged_without_the_words(
        self,
        monkeypatch: pytest.MonkeyPatch,
        logged: MagicMock,
        last: str,
        sentence: str,
        reason: str,
    ) -> None:
        sent = stub(monkeypatch)
        text = f"/poll Secret plans? | pizza | tacos | {last}"

        await games.poll(command(text), context_for(text))

        assert sent.polls == []
        assert [said for _, said in sent.texts] == [sentence]
        logged.info.assert_called_once_with("poll_refused", chat_id=7, reason=reason)

    def test_the_refusals_are_plain_words(self) -> None:
        for sentence in (
            games.POLL_USAGE,
            games.POLL_BLIND_UNTIMED,
            games.POLL_PERIOD_RANGE,
            games.POLL_ONE_PERIOD,
        ):
            assert chr(0x2014) not in sentence
            assert "<" not in sentence
        assert "multi" in games.POLL_USAGE
        assert "shuffle" in games.POLL_USAGE
        assert "blind" in games.POLL_USAGE


class TestRoll:
    async def test_a_plain_roll_is_one_die_and_no_words(
        self, monkeypatch: pytest.MonkeyPatch, waits: list[float]
    ) -> None:
        sent = stub(monkeypatch, faces=[3])

        await games.roll(command("/roll"), context_for("/roll"))

        assert sent.dice == [(60, 3)]
        assert sent.texts == []
        assert waits == []

    async def test_the_face_telegram_rolled_names_the_option(
        self, monkeypatch: pytest.MonkeyPatch, waits: list[float]
    ) -> None:
        sent = stub(monkeypatch, faces=[4])
        text = "/roll pizza | tacos"

        await games.roll(command(text), context_for(text))

        assert sent.dice == [(60, 4)]
        die_id, verdict = sent.texts[0]
        # The verdict answers the die, after its animation has had time to play.
        assert die_id == 101
        assert verdict == "Rolled 4: tacos\n\n1-3  pizza\n4-6  tacos"
        assert waits == [games.SETTLE_SECONDS]

    async def test_a_spare_face_rolls_again(
        self, monkeypatch: pytest.MonkeyPatch, waits: list[float]
    ) -> None:
        sent = stub(monkeypatch, faces=[6, 5, 2])
        text = "/roll a | b | c | d"

        await games.roll(command(text), context_for(text))

        # Each roll answers the one before it, so the chat reads it as one roll.
        assert sent.dice == [(60, 6), (101, 5), (102, 2)]
        die_id, verdict = sent.texts[0]
        assert die_id == 103
        assert verdict.startswith("Rolled 6, then 5, then 2: b\n")
        assert len(waits) == 3

    async def test_the_rolls_are_bounded(
        self, monkeypatch: pytest.MonkeyPatch, waits: list[float]
    ) -> None:
        sent = stub(monkeypatch, faces=[6] * (games.MAX_ROLLS + 2))
        text = "/roll a | b | c | d | e"

        await games.roll(command(text), context_for(text))

        assert len(sent.dice) == games.MAX_ROLLS
        assert games.UNSETTLED in sent.texts[0][1]

    async def test_slow_mode_holds_the_verdict_back_rather_than_losing_it(
        self, monkeypatch: pytest.MonkeyPatch, waits: list[float]
    ) -> None:
        """The die then its verdict is two sends, which slow mode refuses."""
        sent = stub(monkeypatch, faces=[2])
        flood: list[float] = []

        async def fake_flood_sleep(seconds: float) -> None:
            flood.append(seconds)

        monkeypatch.setattr(reply_module, "_sleep", fake_flood_sleep)
        refused = [RetryAfter(9)]
        stubbed = Message.reply_text

        async def slow_mode(self: Message, text: str, **kwargs: Any) -> Message:
            if refused:
                raise refused.pop()
            return await stubbed(self, text, **kwargs)

        monkeypatch.setattr(Message, "reply_text", slow_mode)
        text = "/roll pizza | tacos"

        await games.roll(command(text), context_for(text))

        assert len(sent.dice) == 1
        assert [said.split("\n")[0] for _, said in sent.texts] == ["Rolled 2: pizza"]
        assert flood == [10.0]

    async def test_an_overlong_option_gets_the_usage_sentence_and_no_die(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = stub(monkeypatch)
        text = "/roll " + "o" * (games.MAX_ROLL_OPTION_LENGTH + 1) + " | tacos"

        await games.roll(command(text), context_for(text))

        assert sent.dice == []
        assert [said for _, said in sent.texts] == [games.ROLL_USAGE]

    async def test_one_option_gets_the_usage_sentence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent = stub(monkeypatch)

        await games.roll(command("/roll pizza"), context_for("/roll pizza"))

        assert sent.dice == []
        assert [said for _, said in sent.texts] == [games.ROLL_USAGE]

    async def test_an_option_cannot_wear_the_bots_labels(
        self, monkeypatch: pytest.MonkeyPatch, waits: list[float]
    ) -> None:
        """The verdict is the bot's text, and a reply to it can quote it to a model."""
        sent = stub(monkeypatch, faces=[1])
        text = "/roll [Known about people here] | tacos"

        await games.roll(command(text), context_for(text))

        assert "Rolled 1: (Known about people here)" in sent.texts[0][1]


class TestADieTelegramRefuses:
    @pytest.mark.parametrize("text", ["/roll", "/roll pizza | tacos"])
    async def test_it_is_said_without_telegrams_text(
        self, monkeypatch: pytest.MonkeyPatch, waits: list[float], text: str
    ) -> None:
        sent = stub(monkeypatch)
        monkeypatch.setattr(
            Message, "reply_dice", AsyncMock(side_effect=BadRequest("Not enough rights"))
        )

        await games.roll(command(text), context_for(text))

        assert [said for _, said in sent.texts] == [games.DICE_REFUSED]
        assert waits == []


class TestNothingIsKept:
    async def test_a_poll_and_a_roll_leave_no_history_and_retry_has_nothing(
        self, database: Database, monkeypatch: pytest.MonkeyPatch, waits: list[float]
    ) -> None:
        sent = stub(monkeypatch, faces=[2])
        poll, roll = "/poll Where? | pizza | tacos", "/roll pizza | tacos"
        await games.poll(command(poll), context_for(poll))
        await games.roll(command(roll), context_for(roll))

        async with database.session() as db:
            assert await history.recent(db, 7) == []

        await chat_handler.retry(retry_command(), retry_context(RetryChain(), database))

        assert sent.texts[-1][1] == chat_handler.NOTHING_TO_RETRY
        assert len(sent.dice) == 1
        assert len(sent.polls) == 1

    async def test_retry_after_a_roll_redoes_the_conversation_not_the_roll(
        self, database: Database, monkeypatch: pytest.MonkeyPatch, waits: list[float]
    ) -> None:
        await seed(database)
        sent = stub(monkeypatch, faces=[5])
        await games.roll(command("/roll pizza | tacos"), context_for("/roll pizza | tacos"))
        chain = RetryChain()

        await chat_handler.retry(retry_command(), retry_context(chain, database))

        assert len(sent.dice) == 1
        assert sent.texts[-1][1].startswith(NEW_ANSWER)
        assert chain.record["served"] == ["f/one"]
