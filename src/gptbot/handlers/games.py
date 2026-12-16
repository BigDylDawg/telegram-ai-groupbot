"""/poll and /roll: Telegram's own poll and die, with no model in either (Phase 28).

`/poll question | option | option` posts a native anonymous poll. Telegram
counts the votes and shows the results, so the bot keeps no table and posts
nothing when a poll closes: a result nobody asked for would be a second
unasked notice beside the credit heads-up.

Since Phase 40a a last segment made only of settings words sets the poll up:
`multi` (more than one answer), `shuffle` (options in random order), `blind`
(results hidden until it closes) and one duration such as `30m`, `2h` or `3d`
(when Telegram closes it). Anything else in that segment makes it an ordinary
option, so a poll written before then posts as it always did. Two guards keep
a list of settings-shaped options a list: the segment is an option when fewer
than two options would be left without it, or when another option is itself
made only of settings words (`How long? | 1h | 2h | 3h`). The cost is that a
timed poll over duration-shaped options cannot be written.

`/roll` sends Telegram's die, and `/roll a | b | c` settles a choice with it.
Telegram rolls the die, so the bot cannot pick the face, and the options are
mapped to faces in code before the roll, in the order they were written, so
the bot cannot pick the mapping after seeing the face either. Telegram has no
coin, and a die has six faces: two, three or six options share them evenly,
and four or five take one face each and roll again on a spare one, which keeps
every option's chance equal where a remainder would favour the first ones.

Neither touches the model, the budget or the rate limiter (which guards the
upstream pool, and spending it on a die would refuse someone's next real
question), and neither is stored: `messages` never sees a poll or a roll, so
/retry, which redoes the latest stored exchange, can never re-run one.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from telegram import Message, Update
from telegram.constants import DiceEmoji, DiceLimit, PollLimit
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from gptbot.chat.defuse import defuse
from gptbot.core.reply import reply, reply_dice, reply_poll
from gptbot.log import get_logger

log = get_logger(__name__)

SEPARATOR = "|"
MIN_POLL_OPTIONS = 2
MAX_POLL_OPTIONS = int(PollLimit.MAX_OPTION_NUMBER)
FACES = int(DiceLimit.MAX_VALUE_DICE)
MIN_ROLL_OPTIONS = 2
# One option per face at most: past that some option could never come up.
MAX_ROLL_OPTIONS = FACES
# A poll option's cap, reused: the verdict prints every option, the picked
# one twice, as one plain message, which has no rescue for being too long.
MAX_ROLL_OPTION_LENGTH = int(PollLimit.MAX_OPTION_LENGTH)
# Dice sent for one /roll, the first included. Four options miss on a third of
# rolls, so four dice leave about one choice in eighty unsettled; five options
# miss on a sixth, one in 1,300.
MAX_ROLLS = 4
# How long the die's animation is left to play before the verdict or another
# roll is sent, so the answer does not land on top of a die still spinning.
SETTLE_SECONDS = 4.0

# Patched by tests, so nothing really waits.
_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep

# A poll's settings, each a word that can only be one: read casefolded.
MULTI, SHUFFLE, BLIND = "multi", "shuffle", "blind"
SETTING_WORDS = (MULTI, SHUFFLE, BLIND)
# Any count of minutes, hours or days, whatever its size: "45d" is still a
# duration, refused for its length rather than posted as an option.
DURATION = re.compile(r"(\d+)([mhd])")
UNIT_SECONDS = {"m": 60, "h": 3_600, "d": 86_400}
MIN_OPEN_PERIOD = int(PollLimit.MIN_OPEN_PERIOD)
MAX_OPEN_PERIOD = int(PollLimit.MAX_OPEN_PERIOD)
# What the refusal promises, in the units a member writes: whole days within
# Telegram's maximum (about 30.4 days). A minute, the smallest unit read, is
# already past its minimum, so "0m" is the only short one refused.
MAX_OPEN_DAYS = MAX_OPEN_PERIOD // UNIT_SECONDS["d"]

POLL_USAGE = (
    "Write the question, then the options, split by |, like "
    f"/poll Where tonight? | pizza | tacos | curry. From {MIN_POLL_OPTIONS} to "
    f"{MAX_POLL_OPTIONS} options, each different, of up to {int(PollLimit.MAX_OPTION_LENGTH)} "
    f"characters; the question up to {int(PollLimit.MAX_QUESTION_LENGTH)}. "
    "End with settings if you like, like | multi shuffle 2h: multi lets people pick "
    "more than one, shuffle mixes the order, blind hides the results until it closes, "
    "and a time like 30m, 2h or 3d closes it then."
)
POLL_BLIND_UNTIMED = (
    "A blind poll needs a time to close, like | blind 2h: its results show only once "
    "it closes, and nothing else will close it."
)
POLL_PERIOD_RANGE = f"A poll can stay open from 1 minute to {MAX_OPEN_DAYS} days."
POLL_ONE_PERIOD = "Give a poll one time to close, like | 2h, not two."
ROLL_USAGE = (
    "Send /roll for a die, or give the options split by |, like /roll pizza | tacos | curry, "
    f"and the die picks one. From {MIN_ROLL_OPTIONS} to {MAX_ROLL_OPTIONS} options, "
    f"each different, of up to {MAX_ROLL_OPTION_LENGTH} characters."
)
POLL_REFUSED = "Telegram would not post that poll here."
DICE_REFUSED = "Telegram would not roll a die here."
UNSETTLED = "Every roll landed on a spare face, so nothing was picked. Send /roll again."


def _segments(args: list[str] | None) -> list[str]:
    """The command's text split on the separator, each part trimmed, empty ones kept.

    Defused here, before anything is checked: the poll and the verdict show a
    member's words in the bot's mouth, so they are kept out of its labels
    (chat/defuse.py), and checking options for duplicates before that would
    pass "[Today is x]" beside "(Today is x)", which defuse makes the same.
    """
    return [defuse(part.strip()) for part in " ".join(args or []).split(SEPARATOR)]


def _options(segments: list[str]) -> list[str]:
    """The non-empty segments. An empty one is a stray separator ("a || b", "a | b |")."""
    return [segment for segment in segments if segment]


def _distinct(options: list[str]) -> bool:
    return len({option.casefold() for option in options}) == len(options)


@dataclass(frozen=True)
class PollSettings:
    """How a poll behaves, from its settings segment. The default is a plain poll."""

    multi: bool = False
    shuffle: bool = False
    blind: bool = False
    open_period: int | None = None  # seconds

    def names(self) -> list[str]:
        """The words set, for the log: never the segment, which a member wrote."""
        flags = {MULTI: self.multi, SHUFFLE: self.shuffle, BLIND: self.blind}
        return [name for name, on in flags.items() if on]


@dataclass(frozen=True)
class PollRequest:
    question: str
    options: list[str]
    settings: PollSettings = field(default_factory=PollSettings)


@dataclass(frozen=True)
class PollRefusal:
    """Why a poll was not posted: the sentence said, and a code for the log."""

    sentence: str
    reason: str


def _settings_shaped(segment: str) -> bool:
    """Whether every word of a segment is a settings word or a duration, by shape alone."""
    tokens = segment.casefold().split()
    return bool(tokens) and all(
        token in SETTING_WORDS or DURATION.fullmatch(token) for token in tokens
    )


def _read_settings(segment: str) -> PollSettings | PollRefusal:
    """A settings-shaped segment read, or why it cannot be used."""
    tokens = segment.casefold().split()
    periods = [match for token in tokens if (match := DURATION.fullmatch(token))]
    if len(periods) > 1:
        return PollRefusal(POLL_ONE_PERIOD, "two_periods")
    open_period = None
    if periods:
        count, unit = periods[0].groups()
        open_period = int(count) * UNIT_SECONDS[unit]
        if not MIN_OPEN_PERIOD <= open_period <= MAX_OPEN_PERIOD:
            return PollRefusal(POLL_PERIOD_RANGE, "period_range")
    blind = BLIND in tokens
    # Nothing in this bot closes a poll, so a blind one with no time would
    # hide its results for good.
    if blind and open_period is None:
        return PollRefusal(POLL_BLIND_UNTIMED, "blind_untimed")
    return PollSettings(
        multi=MULTI in tokens, shuffle=SHUFFLE in tokens, blind=blind, open_period=open_period
    )


def read_poll(args: list[str] | None) -> PollRequest | PollRefusal:
    """The poll to post, settings included, or why it cannot be posted."""
    segments = _segments(args)
    # The question is the first segment whatever it holds: dropping an empty
    # one first would make the first option the question.
    question, options = segments[0], _options(segments[1:])
    settings = PollSettings()
    # The last option is read as settings only when two options would still be
    # left and no other option looks like settings too, which would make the
    # whole list durations or setting words written as choices.
    if (
        len(options) > MIN_POLL_OPTIONS
        and _settings_shaped(options[-1])
        and not any(_settings_shaped(option) for option in options[:-1])
    ):
        read = _read_settings(options[-1])
        if isinstance(read, PollRefusal):
            return read
        settings, options = read, options[:-1]
    parsed = _question_and_options(question, options)
    if parsed is None:
        return PollRefusal(POLL_USAGE, "usage")
    return PollRequest(*parsed, settings=settings)


def parse_poll(args: list[str] | None) -> tuple[str, list[str]] | None:
    """The question and its options, or None when the poll would be refused."""
    read = read_poll(args)
    return None if isinstance(read, PollRefusal) else (read.question, read.options)


def _question_and_options(question: str, options: list[str]) -> tuple[str, list[str]] | None:
    """The question and its options, or None when Telegram would refuse them."""
    if not question or len(options) < MIN_POLL_OPTIONS:
        return None
    if len(question) > PollLimit.MAX_QUESTION_LENGTH or len(options) > MAX_POLL_OPTIONS:
        return None
    if any(len(option) > PollLimit.MAX_OPTION_LENGTH for option in options):
        return None
    if not _distinct(options):
        return None
    return question, options


def parse_roll(args: list[str] | None) -> list[str] | None:
    """The options to choose between: empty for a plain die, None when unusable."""
    options = _options(_segments(args))
    if not options:
        return []
    if not MIN_ROLL_OPTIONS <= len(options) <= MAX_ROLL_OPTIONS or not _distinct(options):
        return None
    if any(len(option) > MAX_ROLL_OPTION_LENGTH for option in options):
        return None
    return options


def faces_for(count: int) -> dict[int, int]:
    """Which option each face picks, by index. A face left out is spare: roll again.

    Fixed by the count alone, before any roll: the faces are shared out in
    equal runs from 1, and whatever does not divide evenly is spare.
    """
    per = FACES // count
    return {face: (face - 1) // per for face in range(1, per * count + 1)}


def legend(options: list[str]) -> str:
    """The mapping, one line per option, then the spare faces if there are any."""
    faces = faces_for(len(options))
    lines = []
    for index, option in enumerate(options):
        mine = [face for face, picked in faces.items() if picked == index]
        run = str(mine[0]) if len(mine) == 1 else f"{mine[0]}-{mine[-1]}"
        lines.append(f"{run}  {option}")
    spare = [face for face in range(1, FACES + 1) if face not in faces]
    if spare:
        run = str(spare[0]) if len(spare) == 1 else f"{spare[0]}-{spare[-1]}"
        lines.append(f"{run}  roll again")
    return "\n".join(lines)


def verdict(options: list[str], rolled: list[int]) -> str:
    """What the die picked, from every face it showed, and the mapping it was read by."""
    faces = faces_for(len(options))
    shown = ", then ".join(str(face) for face in rolled)
    last = rolled[-1]
    if last in faces:
        head = f"Rolled {shown}: {options[faces[last]]}"
    else:
        head = f"Rolled {shown}. {UNSETTLED}"
    return f"{head}\n\n{legend(options)}"


async def poll(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/poll question | option | option: a native anonymous poll."""
    message = update.effective_message
    if message is None:
        return
    read = read_poll(context.args)
    if isinstance(read, PollRefusal):
        # The reason code only: the segment it came from is a member's words.
        log.info("poll_refused", chat_id=message.chat_id, reason=read.reason)
        await reply(message, read.sentence)
        return
    # Defused by the parse: not read by any model (a reply to a poll quotes
    # nothing), but a member's words in the bot's mouth all the same.
    settings = read.settings
    try:
        await reply_poll(
            message,
            read.question,
            read.options,
            multiple=settings.multi,
            shuffle=settings.shuffle,
            hide_results=settings.blind,
            open_period=settings.open_period,
        )
    except BadRequest as exc:
        # A group that does not let the bot send polls, or a chat that does
        # not take anonymous ones. Said plainly, never with Telegram's text.
        log.warning("poll_refused", chat_id=message.chat_id, error=str(exc)[:200])
        await reply(message, POLL_REFUSED)
        return
    # Counts and setting names only: the question and options are the members' words.
    log.info(
        "poll_posted",
        chat_id=message.chat_id,
        options=len(read.options),
        settings=settings.names(),
        open_period=settings.open_period,
    )


async def roll(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/roll: Telegram's die. /roll a | b | c: the die picks one of them."""
    message = update.effective_message
    if message is None:
        return
    options = parse_roll(context.args)
    if options is None:
        await reply(message, ROLL_USAGE)
        return
    if not options:
        plain = await _first_die(message)
        if plain is not None:
            log.info(
                "dice_rolled", chat_id=message.chat_id, options=0, value=_value(plain), rolls=1
            )
        return

    # Defused by the parse: echoed back as the bot's own text, which a reply
    # to it can quote to a model.
    faces = faces_for(len(options))
    rolled: list[int] = []
    first = await _first_die(message)
    if first is None:
        return
    die = first
    for attempt in range(MAX_ROLLS):
        if attempt:
            # Each roll replies to the one before, so a re-roll reads as one.
            die = await reply_dice(die, DiceEmoji.DICE)
        rolled.append(_value(die))
        await _sleep(SETTLE_SECONDS)
        if rolled[-1] in faces:
            break
    await reply(die, verdict(options, rolled))
    picked = faces.get(rolled[-1])
    log.info(
        "dice_rolled",
        chat_id=message.chat_id,
        options=len(options),
        value=rolled[-1],
        rolls=len(rolled),
        picked=picked,
    )


async def _first_die(message: Message) -> Message | None:
    """The first die, or None when Telegram refused it and the chat was told so.

    As with a poll: a group that does not let the bot send dice is said
    plainly, never with Telegram's text, rather than reaching the error
    handler as an unhandled exception.
    """
    try:
        return await reply_dice(message, DiceEmoji.DICE)
    except BadRequest as exc:
        log.warning("dice_refused", chat_id=message.chat_id, error=str(exc)[:200])
        await reply(message, DICE_REFUSED)
        return None


def _value(die: Message) -> int:
    """The face Telegram rolled, read from the message it sent. 0 if absent."""
    return die.dice.value if die.dice is not None else 0
