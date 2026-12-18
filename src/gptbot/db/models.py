"""Database schema.

Deliberately small: a row per stored message, and nothing else. Anything that
can be recomputed from Telegram or from settings is not persisted.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    false,
    true,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

Role = Literal["user", "assistant"]

# What a usage row was. Both were billed and both count against the monthly
# budget; only a reply is a reply. See UsageRecord.kind. Rows from /learn's
# daily read, removed 2026-10-06, still say "learn" and still count.
UsageKind = Literal[
    "reply",
    "reminder",
    "chime_check",
    "chime",
    "chime_react",
    "chime_follow",
    "image",
    "drawing",
    "smoke",
    "compare",
    "note",
    "catchup",
    "wrapped",
    "rsvp",
    "birthday",
    "cache_warm",
    "lookback",
    "persona",
    "failed",
]
REPLY: UsageKind = "reply"
REMINDER: UsageKind = "reminder"
# Deciding whether to chime in, and chiming in. Both billed; neither is an
# answer to someone who asked. The rows are also what the cooldown and the
# daily caps count, so they survive a deploy.
CHIME_CHECK: UsageKind = "chime_check"
CHIME: UsageKind = "chime"
# A chime check that chose to react with an emoji (Phase 31): the check's own
# row, billed like any check, under a kind of its own so the reactions' daily
# cap is counted from it and survives a deploy. A check of either kind counts
# towards the daily checks. The reaction itself costs nothing.
CHIME_REACT: UsageKind = "chime_react"
# Answering something said back to the bot without a tag (Phase 53). Apart from
# CHIME, so neither uses up the other's daily cap.
CHIME_FOLLOW: UsageKind = "chime_follow"
# A picture the image model drew. Its own row beside the reply that came with
# it, so the budget counts its cost and the daily cap counts pictures.
IMAGE: UsageKind = "image"
# A picture Claude drew with code (Phase 45), recorded even when it came to
# nothing, since it was billed. Counted apart from the image model's: it costs
# several times as much, so it has a smaller daily cap.
DRAWING: UsageKind = "drawing"
# The one-line call that checks a model answers before /modellist pins it.
# Billed like any completion, so the budget counts it; until 2026-11-24 it
# recorded nothing.
SMOKE: UsageKind = "smoke"
# One of the two answers to a /compare. Billed and counted by the budget, but
# not a reply: /stats and "last reply came from" leave it out.
COMPARE: UsageKind = "compare"
# Writing a chat's daily note of what it discussed (Phase 23). Billed and
# counted; not a reply.
NOTE: UsageKind = "note"
# Summarising a monitored group's kept messages for someone who asked with
# /catchup (Phase 32). Billed and counted; not a reply.
CATCHUP: UsageKind = "catchup"
# Writing a /wrapped recap's paragraph (Phase 34). Billed and counted; not a
# reply.
WRAPPED: UsageKind = "wrapped"
# Reading an /rsvp's deadline (Phase 37), the way /remind reads a time. Billed
# and counted; not a reply.
RSVP: UsageKind = "rsvp"
# Writing a birthday greeting (Phase 38). Billed and counted; not a reply.
BIRTHDAY: UsageKind = "birthday"
# Keeping a chat's Claude cache alive between replies (Phase 44). Billed and
# counted; nothing was written and nobody saw it.
CACHE_WARM: UsageKind = "cache_warm"
# Reading a group's old conversations for a look back (Phase 51, llm/lookback.py).
# One row for all the readings of one question. Billed and counted; not a reply.
LOOKBACK: UsageKind = "lookback"
# Summing up a character someone saved with /persona (Phase 52). Billed and
# counted; not a reply.
PERSONA: UsageKind = "persona"
# A request that was billed and gave no answer (llm/billed.py). Counted by the
# budget and the credit; not a reply, and not a completion anyone saw.
FAILED: UsageKind = "failed"

# An answer to an /rsvp (Phase 37): the three buttons.
RsvpChoice = Literal["in", "maybe", "out"]
RSVP_CHOICES: tuple[RsvpChoice, ...] = ("in", "maybe", "out")


# A heads-up about the Claude credit (Phase 19): this cycle's spend passed the
# warning share, the credit ran out, or Claude is back. See CreditNotice.
NoticeKind = Literal["warn", "out", "back"]


class Base(DeclarativeBase):
    pass


def utcnow() -> dt.datetime:
    return dt.datetime.now(tz=dt.UTC)


class UsageRecord(Base):
    """One completed reply, for /stats.

    Separate from `messages` because it answers a different question: messages
    are conversational context and get cleared by /reset, usage is a running
    record of what the bot has spent and must survive that.

    No user ID, on purpose. Nothing read it, and because the table outlives
    /reset and /forgetme it was a permanent record of who talked to the bot
    and when. Dropped in migration 0015; spend is counted per chat.
    """

    __tablename__ = "usage"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # What OpenRouter says this reply cost, in USD, read from usage.cost on the
    # response rather than computed from tokens and a price table: the price in
    # this repo's own documents was wrong by a factor of two for a week.
    #
    # Nullable on purpose, and null is not zero. A free model genuinely costs
    # 0.0, while a row written before this column existed has an unknown cost,
    # and a budget that reads the second as the first understates any month
    # spanning the migration. SUM ignores nulls, which is the wanted behaviour.
    cost: Mapped[float | None] = mapped_column(Float, nullable=True)

    # How many of prompt_tokens OpenRouter served from its prompt cache, which
    # bills at a tenth of the input rate on the primary. Stored since 0016
    # because the hit rate decides whether trimming history saves anything,
    # and the only other place it was ever written was a log each deploy
    # wipes. Null is "not measured", like cost: rows from before the column
    # and replies whose usage was estimated. Zero is a measured miss.
    cached_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Prompt tokens written to the cache, and the provider OpenRouter routed
    # the answering request to ("anthropic" on a Claude row). Both since 0022,
    # null before and when unreported: a cache lives with one provider, and
    # the log that recorded both resets on every deploy, which twice lost the
    # evidence for whether a chat's replies stayed where their cache was.
    cache_write_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # What a reply used, since 0028, for the owner's weekly summary: the web
    # searches its turn ran (the bot's on OpenRouter or Claude's own), whether
    # a PDF rode it, and whether Claude read it for a link. Written on reply
    # rows only; null before 0028 and on every other kind, never zero.
    web_searches: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pdf: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    link_read: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    # What this row was: a reply to someone, or the completion that read a
    # /remind request. Both were billed, so the monthly budget counts both,
    # but /stats and "last reply came from" count replies only. Without this,
    # setting a reminder inflated the reply count and could make /model report
    # a parsing call as the model that last answered the chat.
    kind: Mapped[str] = mapped_column(
        String(16), nullable=False, default=REPLY, server_default=REPLY
    )

    streamed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (
        Index("ix_usage_chat_recent", "chat_id", "id"),
        # The budget asks "what has everything cost this month", which is a
        # scan by time across every chat rather than within one.
        Index("ix_usage_cost_recent", "created_at"),
    )


class ChatPreference(Base):
    """What one chat has chosen about how it is served.

    One row per chat that has ever chosen; no row means auto, search on, the
    default voice, not monitored, and not chiming in. A table
    rather than in-memory state on the Application, because that dies on every
    deploy and a pin that silently reverts is the kind of failure nobody
    reports and everybody blames on the model.
    """

    __tablename__ = "chat_preferences"

    chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)

    # The model this chat has pinned to the head of the chain. Nullable so a
    # cleared pin can keep its row, which it must when search is off: deleting
    # the row to mean auto would switch search back on with it.
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Whether the model may search the web in this chat, set by /search. It
    # only narrows LLM_WEB_SEARCH: with that off nothing searches, whatever
    # this says. On by default, so a row that exists for a pin behaves like a
    # chat that never chose.
    web_search: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )

    # The /persona voice this chat talks in, by key, or null for the default.
    # A key rather than the text, so editing a voice in chat/persona.py reaches
    # every chat on it, and a key that no longer exists degrades on read.
    # "saved:<id>" is a row of `saved_personas`.
    persona: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # The voice someone here wrote with `/persona custom <text>`, in force when
    # `persona` is "custom". Kept when the chat switches to a preset, so it can
    # be switched back to; replaced by the next one written. Capped where it is
    # written (chat/persona.py MAX_CUSTOM_CHARS): it is sent every turn.
    persona_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Whether /monitor is on (named watch from before the command was renamed,
    # 2026-09-22): the bot keeps this group's messages that are not
    # addressed to it, in `chatter`, as context. Off by default, and only ever
    # on for a group allowlisted as a whole; see handlers/monitor.py.
    watch: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )

    # Whether /chime is on: after a lull, the bot may join in unasked. Only
    # ever on while monitoring is, and /monitor off turns it off too.
    chime: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )

    # The IANA zone /remind reads clock times in here, set by /timezone, or
    # null for REMINDER_TIMEZONE. Validated on read, like a pin.
    timezone: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # How hard Claude thinks in this chat, set by /effort, or null for
    # LLM_CLAUDE_EFFORT. Validated on read, like a pin.
    claude_effort: Mapped[str | None] = mapped_column(String(16), nullable=True)

    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class CreditNotice(Base):
    """A heads-up about the Claude credit, sent to one chat (Phase 19).

    The job reads these so each notice goes once: a warning once a credit
    cycle, an "out" once until a "back" follows it. A deploy forgets the
    credit wall, so without them it would repeat an "out" or lose one. A few
    rows a month, never purged.
    """

    __tablename__ = "credit_notices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    kind: Mapped[str] = mapped_column(String(8), nullable=False)

    # Midnight UTC on the reset day that began the cycle it was sent in. Read
    # through db.reminders.utc, as SQLite hands times back naive.
    cycle_start: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sent_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (Index("ix_credit_notices_chat", "chat_id", "sent_at"),)


class Reminder(Base):
    """A reminder waiting to go off.

    Deleted once sent, cancelled, or undeliverable, so a row always means
    "still pending". The delivery job reads this table rather than keeping
    timers in memory, which is what lets a reminder survive a deploy.
    """

    __tablename__ = "reminders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)

    # Who set it: the ID for the mention when it fires and for who may cancel
    # it, the first name for the mention's text.
    user_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    name: Mapped[str | None] = mapped_column(String(128), nullable=True)

    text: Mapped[str] = mapped_column(Text, nullable=False)

    # UTC. SQLite keeps it without the offset and hands it back naive, so read
    # it through db.reminders.utc.
    due_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # The /remind message, so the reminder arrives as a reply to it.
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    # A series (migration 0021, 2026-11-23): one of chat/reminders.REPEATS, or
    # since Phase 24 "days:03" (chosen weekdays) or "every:120" (a gap in
    # minutes), or null for a reminder that goes off once and is deleted. A
    # series is moved to its next time after each send instead, until it is
    # cancelled or passes `ends_at`.
    repeat: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # The IANA zone it was set in, which its wall-clock time is kept in across
    # daylight saving. Kept on the row, so changing /timezone later does not
    # move a series already running.
    timezone: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # UTC. The time the series is counted from: its clock time, weekday and
    # day of the month. Set only on a series.
    anchor_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # UTC. The last moment a series may go off (migration 0024), or null for
    # a series that runs until cancelled.
    ends_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (
        # The delivery job asks "what is due" every few seconds, across chats.
        Index("ix_reminders_due", "due_at"),
        Index("ix_reminders_chat", "chat_id", "due_at"),
    )


class Memory(Base):
    """A fact about someone in one chat, kept with /remember.

    Stored as typed and never rewritten by a model, so what the model reads is
    what the person wrote. Per chat on purpose: a fact told in a direct chat
    must never surface in a group. Every row in a chat rides on every turn
    there, which is why the size is capped when a fact is stored.
    """

    __tablename__ = "memories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)

    # The author: who may delete it, and whose name the model reads it under.
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    name: Mapped[str | None] = mapped_column(String(128), nullable=True)

    text: Mapped[str] = mapped_column(Text, nullable=False)

    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (Index("ix_memories_chat", "chat_id", "user_id"),)


class ChatTraffic(Base):
    """Per chat, per UTC day: the messages the bot saw and was not addressed in.

    Counts only, never text or a user ID (core/traffic.py). One row per chat
    per day, so it grows by a few hundred rows a year and needs no purge.
    """

    __tablename__ = "chat_traffic"

    chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    day: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    messages: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    characters: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # At least five messages since the last lull, then 90 quiet seconds: what an
    # unprompted reply would be checked on (PROJECT_PLAN.md 5.6, Phase 13).
    lulls: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class Chatter(Base):
    """A group message not addressed to the bot, kept because the chat has /monitor on.

    Never conversation: it is not in `messages`, /reset leaves it alone, and it
    reaches the model only as context on an addressed turn. Kept at most 24
    hours and 500 rows per chat by a purge job, deleted at once by /monitor off,
    and never kept from someone who ran /optout. Telegram does not tell a bot
    when a message is deleted, which is why the window is short.
    """

    __tablename__ = "chatter"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # "Name (@handle, id N)" when it was sent, with no language, premium flag
    # or role: an admin's aside to a friend is not an instruction to the bot.
    speaker: Mapped[str] = mapped_column(String(255), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    # So an edit can find the row, and /retry can leave out what came after.
    telegram_message_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # When it was sent, from Telegram, in UTC. SQLite hands it back naive, so
    # read it through db.reminders.utc.
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("ix_chatter_chat_recent", "chat_id", "id"),
        Index("ix_chatter_message", "chat_id", "telegram_message_id"),
        # The purge asks "what is older than the window", across every chat.
        Index("ix_chatter_created", "created_at"),
    )


class ArchivedMessage(Base):
    """A group message kept for good, in a chat on ARCHIVE_CHAT_IDS (Phase 51).

    Loaded from a Telegram export and added to as people write. Outside
    HISTORY_KEEP_DAYS, the purges and /reset: deleted by the sender's
    /forgetme and an owner's /optout. Found only when the model searches for
    it, and shown to Claude models alone. Never the bot's own messages.
    """

    __tablename__ = "archive"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # "Name (@handle, id N)", as chatter has it: no role.
    speaker: Mapped[str] = mapped_column(String(255), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    # What makes loading an export twice, or over what was saved live, add
    # nothing. Cleared when a group becomes a supergroup, which renumbers.
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # When it was sent, in UTC. Read it through db.reminders.utc.
    sent_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("ix_archive_message", "chat_id", "telegram_message_id", unique=True),
        Index("ix_archive_sent", "chat_id", "sent_at"),
        Index("ix_archive_person", "chat_id", "user_id", "sent_at"),
    )


class ArchiveForgotten(Base):
    """When someone last had their messages deleted from a chat's archive.

    An export still holds them, so without this the next one loaded would
    bring them back. Written whether or not the chat has an archive yet.
    """

    __tablename__ = "archive_forgotten"

    chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    user_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    forgotten_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ChatOptOut(Base):
    """Someone who ran /optout in a chat: nothing they say there is kept as chatter.

    Only their messages not addressed to the bot. Talking to the bot is still
    conversation, stored like anyone else's.
    """

    __tablename__ = "chat_optouts"

    chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    user_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class StoredMessage(Base):
    """One turn of a conversation, either from a person or from the bot."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Telegram chat IDs are 64-bit and negative for groups, so BigInteger
    # rather than Integer. SQLite stores both as INTEGER, but the column type
    # documents the intent and keeps a future Postgres migration honest.
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)

    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)

    # Display name of the person who sent it, for group attribution. Null for
    # the bot's own messages and for direct chats, where there is no ambiguity.
    speaker: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Telegram's own message ID, so a reply can be matched to what it quotes.
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    # Which model wrote a bot reply, as the response reported it. Null for a
    # person's message and for replies stored before the column existed.
    # /retry reads it to ask a different model. Deliberately not read from the
    # usage table: other completions, such as parsing a reminder, land there
    # too, so its latest row is not always the reply on screen.
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Which voice gave a bot reply (chat/persona.py voice_id), or null for a
    # person's message. A reply in another is never shown to the model as its
    # own (Phase 54).
    voice: Mapped[str | None] = mapped_column(String(32), nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (
        # Every read is "the most recent N rows for one chat", which this
        # serves directly. Descending on id so the window is a prefix scan.
        Index("ix_messages_chat_recent", "chat_id", "id"),
    )


class DailyNote(Base):
    """A few lines on what a chat discussed one UTC day (Phase 23, PROJECT_PLAN.md 5.14).

    Topics, never people: written by a model told to name nobody, from
    `messages` only (never `chatter`, which is promised 24 hours), with
    opted-out members left out. Searched by recall through `notes_fts`, and
    deleted with the conversation it came from: the retention purge, /reset,
    and, for every day they spoke, /forgetme or /optout of anyone who spoke.
    """

    __tablename__ = "daily_notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    day: Mapped[dt.date] = mapped_column(Date, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (Index("ix_daily_notes_chat_day", "chat_id", "day", unique=True),)


class Quote(Base):
    """A line saved to a chat's quote book with /quote (Phase 30, PROJECT_PLAN.md 5.18).

    Kept until someone deletes it, the owner's choice: outside
    HISTORY_KEEP_DAYS, untouched by the hourly purge and by /reset. Deleted by
    the Delete button under it, and with every other quote of its speaker by
    their /forgetme or an owner's /optout of them. Never sent to a model.

    The one exception to storing only what is addressed to the bot: the line
    is someone else's, saved because a member asked, so it is defused like any
    member's text (chat/defuse.py) before it is stored.
    """

    __tablename__ = "quotes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)

    # Who said it, as Telegram showed them when it was saved. The handle is
    # kept for `/quote @name` and never printed, since a printed @handle pings.
    speaker_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    username: Mapped[str | None] = mapped_column(String(64), nullable=True)

    text: Mapped[str] = mapped_column(Text, nullable=False)

    # Who saved it, so they may delete it. Null for an anonymous admin, and
    # cleared when the saver runs /forgetme, which keeps the quote itself: the
    # words are the speaker's, not theirs.
    saved_by: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # The quoted message, for reference. A repeat is caught by speaker and
    # text instead (chat/quotes.py refusal), so a line reposted is caught too.
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # When it was said, from Telegram, and when the book last posted it, so a
    # random pick can avoid the last few shown. Read through db.reminders.utc.
    said_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    shown_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (Index("ix_quotes_chat_speaker", "chat_id", "speaker_id"),)


class ChatMigration(Base):
    """A group that became a supergroup, and so changed its chat ID (5.19).

    Telegram gives a supergroup a new ID, and every per-chat row is moved to it
    when the migration update arrives (db/chat_moves.py). This row is what
    keeps the new ID allowed when its old one is on ALLOWED_CHAT_IDS, read at
    startup, until the owner updates the setting. One per old ID: a chat
    migrates once. No `chat_id` column on purpose, so a move never moves it.
    """

    __tablename__ = "chat_migrations"

    old_chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    new_chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    migrated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class WeeklySummary(Base):
    """A week whose usage summary went to the owner (Phase 35, PROJECT_PLAN.md 5.20).

    Keyed by that week's Monday in REMINDER_TIMEZONE, so a deploy or a restart
    never sends a week twice, and a bot that was down on Monday sends at its
    next pass that week. No `chat_id` column on purpose: a supergroup move has
    nothing to carry. A row a week, never purged. /report writes none.
    """

    __tablename__ = "weekly_summaries"

    week_start: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    sent_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Rsvp(Base):
    """An /rsvp: a question with In, Maybe and Out buttons (Phase 37, PROJECT_PLAN.md 5.22).

    Created in a group on ALLOWED_CHAT_IDS. With a deadline, the close job
    takes the buttons off at that time and posts the final count once, as a
    reply to it; without one it stays open. Either way the hourly purge
    deletes it, with its answers, HISTORY_KEEP_DAYS after it was made.
    """

    __tablename__ = "rsvps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # Defused, at most chat/rsvp.MAX_TITLE characters.
    title: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # The bot's message carrying the buttons, set once it is sent. Null until
    # then, and after a supergroup move (the message stays in the old chat).
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # UTC. None for an RSVP that never closes by itself.
    deadline_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # When the close job finished with it: the count posted, or refused for good.
    closed_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (Index("ix_rsvps_deadline", "closed_at", "deadline_at"),)


class RsvpAnswer(Base):
    """One person's answer to an /rsvp. Their name is shown, so it is not anonymous.

    Carries the chat as well as the RSVP, so a supergroup move carries it, and
    /forgetme and /optout find a person's answers in a chat without a join.
    Deleted explicitly with its RSVP: SQLite enforces no foreign keys here.
    """

    __tablename__ = "rsvp_answers"

    rsvp_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    user_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # The first name Telegram showed, defused, as the list shows it.
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    choice: Mapped[str] = mapped_column(String(8), nullable=False)
    answered_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (Index("ix_rsvp_answers_chat_user", "chat_id", "user_id"),)


class Birthday(Base):
    """A member's birthday in one chat (Phase 38, PROJECT_PLAN.md 5.23).

    Set by the person with /birthday, or for them by the bot's owner or the
    group's owner replying to them. Day and month only: no year, so no age.
    Kept until deleted, the owner's choice: /birthday off, /forgetme, or an
    owner's /optout of them. On the day, in the chat's timezone, the bot
    wishes them happy birthday in the group once.
    """

    __tablename__ = "birthdays"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # The first name Telegram showed when it was set, defused.
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    month: Mapped[int] = mapped_column(Integer, nullable=False)
    day: Mapped[int] = mapped_column(Integer, nullable=False)
    # Who set it: the person, or an owner who set it for them.
    set_by: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # The last year greeted, in the chat's own calendar, so a deploy or a
    # changed timezone never greets twice. Null until the first greeting.
    greeted_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (Index("ix_birthdays_chat_user", "chat_id", "user_id", unique=True),)


class Announcement(Base):
    """A changelog release posted to a group with /announce (Phase 41).

    One row per group per version, written once the post went out, so a
    second /announce never repeats a release in a group that had it. Keyed by
    chat, so a supergroup move carries it; no Telegram message ID kept.
    """

    __tablename__ = "announcements"

    chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    version: Mapped[str] = mapped_column(String(32), primary_key=True)
    sent_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class WorkspaceFile(Base):
    """A file in one of Claude's sandboxes that a follow-up may change (Phase 43).

    One row per file made there or sent to it, so the sandbox can be named
    again on a later turn. Only where the file is: never its contents, which
    the API keeps with the sandbox for up to 30 days. `name` is the file's own.
    Found by the message that carried it, or as the person's most recent.
    Keyed by chat, so a supergroup move carries it and clears the message ID.
    """

    __tablename__ = "workspace_files"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False, index=True)
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    container_id: Mapped[str] = mapped_column(String(128), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # When the sandbox was first seen, which its 30 days count from.
    born_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    used_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class SavedPersona(Base):
    """A whole character someone saved here from a file with /persona (Phase 52).

    Kept until someone deletes it: outside HISTORY_KEEP_DAYS, and untouched by
    /reset. Defused like any member's text before it is stored. The text is in
    the system prompt of every reply while the chat is on it; `card`, a few
    lines, is what /persona shows and a chime check is given.
    """

    __tablename__ = "saved_personas"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False, index=True)
    # Who saved it, so they may change or delete it. Null for an anonymous
    # admin, and cleared by their /forgetme, which leaves the chat the character.
    user_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    card: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    # A deleted row's ID is never given out again: an old /persona keyboard
    # names one, and must not switch a chat to some later character.
    __table_args__ = ({"sqlite_autoincrement": True},)


class ModelPrice(Base):
    """What the OpenRouter listing last said about one model the bot can reach.

    The price watch's baseline, kept in the database because a deploy follows
    every change and an in-memory one would start over each time, missing a
    reprice made while the bot was down. Prices are the listing's own strings
    (dollars per token), compared as written: a router lists -1, and a price
    read as a number could change without the listing changing. No chat ID: a
    model is the bot's, not a chat's.
    """

    __tablename__ = "model_prices"

    model: Mapped[str] = mapped_column(String(200), primary_key=True)
    prompt: Mapped[str | None] = mapped_column(String(32), nullable=True)
    completion: Mapped[str | None] = mapped_column(String(32), nullable=True)
    listed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # Hourly reads in a row that did not list it; two make it unlisted.
    missed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    checked_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    # The latest change, for the owner's weekly summary: what and when.
    change: Mapped[str | None] = mapped_column(String(16), nullable=True)
    changed_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    was_prompt: Mapped[str | None] = mapped_column(String(32), nullable=True)
    was_completion: Mapped[str | None] = mapped_column(String(32), nullable=True)
