"""Keeping Claude's cache alive between replies (Phase 44, PROJECT_PLAN.md 5.30).

Over httpx2.MockTransport, so what is asserted is the request the API would
get. No live calls.
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from sqlalchemy import select

from gptbot import bot
from gptbot.chat import weekly
from gptbot.config import Settings
from gptbot.db.models import CACHE_WARM, UsageRecord
from gptbot.db.session import Database
from gptbot.handlers import cache_warm, commands
from gptbot.handlers import chat as chat_handler
from gptbot.llm.claude import ClaudeClient
from gptbot.llm.image import IMAGE_TOOL
from gptbot.llm.search import SEARCH_TOOL
from gptbot.llm.warming import PING_AFTER, TOO_LATE
from tests.unit.test_bot_wiring import make_settings
from tests.unit.test_claude_client import HEAD, Server, client_for, message, text
from tests.unit.test_image_handler import make_context, make_update

CHAT = -100
TOOLS = [SEARCH_TOOL, IMAGE_TOOL]
TURNS: list[dict[str, Any]] = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Marlo (id 3): the bike is fixed"},
    {"role": "assistant", "content": "Nice work."},
    {"role": "user", "content": "Marlo (id 3): what did I fix?"},
]
PHOTO = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def pinged(*, read: int = 4000, wrote: int = 0) -> dict[str, Any]:
    """What a ping is answered with: no content, and only the cache in the usage."""
    return message(
        [],
        stop_reason="max_tokens",
        input_tokens=8,
        output_tokens=0,
        cache_read_input_tokens=read,
        cache_creation_input_tokens=wrote,
    )


def warm_client(server: Any, *, pings: int = 2, ttl: Any = "1h") -> ClaudeClient:
    return client_for(server, warm_pings=pings, cache_ttl=ttl)


async def replied(
    client: ClaudeClient, turns: list[dict[str, Any]] = TURNS, **options: Any
) -> dt.datetime:
    """One reply in CHAT, and when it was asked for."""
    asked = dt.datetime.now(tz=dt.UTC)
    options = {"tools": TOOLS, "chat_id": CHAT, **options}
    await client.complete(HEAD, turns, max_tokens=2000, effort="low", **options)
    return asked


class TestThePing:
    async def test_it_is_the_last_request_up_to_the_history_and_asks_for_nothing(self) -> None:
        server = Server(message([text("The bike.")]), pinged())
        client = warm_client(server)
        asked = await replied(client)

        (ping,) = await client.keep_warm(asked + PING_AFTER + dt.timedelta(minutes=1))

        reply, sent = server.requests
        assert sent["max_tokens"] == 0
        assert sent["messages"][:-1] == reply["messages"][:-1]
        assert "what did I fix" not in str(sent["messages"])
        same = ("model", "system", "tools", "output_config", "fallbacks")
        assert {key: sent.get(key) for key in same} == {key: reply.get(key) for key in same}
        assert "diagnostics" in reply and "diagnostics" not in sent
        assert (ping.chat_id, ping.model, ping.cached_tokens) == (CHAT, HEAD, 4000)
        assert ping.cost is not None and ping.cost < 0.002

    async def test_only_shortly_before_the_hour_is_up(self) -> None:
        """Later than that the entry may be gone, and a ping would pay to write it."""
        server = Server(message([text("a")]), message([text("b")]))
        client = warm_client(server)
        asked = await replied(client)
        assert await client.keep_warm(asked + PING_AFTER - dt.timedelta(minutes=1)) == []

        assert await client.keep_warm(asked + TOO_LATE + dt.timedelta(seconds=1)) == []
        assert await client.keep_warm(asked + PING_AFTER + dt.timedelta(minutes=1)) == []

        assert len(server.requests) == 1

    async def test_each_ping_buys_another_until_the_limit(self) -> None:
        server = Server(message([text("a")]), pinged(), pinged())
        client = warm_client(server, pings=2)
        when = await replied(client)

        counts = []
        for _ in range(4):
            when += PING_AFTER + dt.timedelta(minutes=1)
            counts.append(len(await client.keep_warm(when)))

        assert counts == [1, 1, 0, 0]

    @pytest.mark.parametrize("answer", [pinged(read=0, wrote=4000), pinged(read=0), None])
    async def test_one_that_renewed_nothing_is_the_last(
        self, answer: dict[str, Any] | None
    ) -> None:
        refused = {"type": "error", "error": {"type": "api_error", "message": "x"}}
        server = Server(message([text("a")]), answer or httpx2.Response(500, json=refused))
        client = warm_client(server, pings=6)
        asked = await replied(client)

        first = await client.keep_warm(asked + PING_AFTER + dt.timedelta(minutes=1))
        second = await client.keep_warm(asked + 2 * PING_AFTER + dt.timedelta(minutes=2))

        # Billed, so recorded, unless it was refused.
        assert len(first) == (0 if answer is None else 1)
        assert second == []

    @pytest.mark.parametrize(
        ("zone", "sent"),
        [
            ("Asia/Tokyo", False),
            ("America/Chicago", True),
            (None, True),
            # Never raises: the job would lose every other chat's ping.
            ("Nowhere/Town", True),
        ],
    )
    async def test_none_once_the_search_tools_date_has_changed(
        self, zone: str | None, sent: bool
    ) -> None:
        """The tool carries its place's date, so past that midnight nothing cached is readable."""
        server = Server(message([text("a")]), pinged())
        location = {"city": "Town", "timezone": zone} if zone else None
        client = client_for(server, warm_pings=2, cache_ttl="1h", search_location=location)
        await replied(client)
        (kept,) = client._warm.values()  # noqa: SLF001
        kept.used_at = dt.datetime(2026, 1, 5, 14, 30, tzinfo=dt.UTC)  # 23:30 in Tokyo.

        pings = await client.keep_warm(kept.used_at + PING_AFTER + dt.timedelta(minutes=1))

        assert len(pings) == sent
        assert len(server.requests) == 1 + sent
        assert bool(client._warm) is sent  # noqa: SLF001


class TestWhatIsKept:
    @pytest.mark.parametrize(
        "options", [{"tools": None}, {"tools": TOOLS, "withdraw": True}, {"chat_id": None}]
    )
    async def test_only_the_front_the_next_reply_will_read(self, options: dict[str, Any]) -> None:
        """Not a lean answer, a chime, a /compare, or a request of no chat's."""
        client = warm_client(Server(message([text("a")])))

        asked = await replied(client, **options)

        assert await client.keep_warm(asked + PING_AFTER + dt.timedelta(minutes=1)) == []

    async def test_a_photo_leaves_the_last_text_turns_entry(self) -> None:
        """An image gives the history a cache entry no later text turn reads."""
        server = Server(message([text("a")]), message([text("A cat.")]), pinged())
        client = warm_client(server)
        asked = await replied(client)
        shown = [*TURNS[:-1], {"role": "user", "content": [{"type": "text", "text": "?"}, PHOTO]}]
        await replied(client, shown)

        await client.keep_warm(asked + PING_AFTER + dt.timedelta(minutes=1))

        assert server.requests[2]["messages"][:-1] == server.requests[0]["messages"][:-1]
        assert "image" not in str(server.requests[2]["messages"])

    async def test_an_answer_from_another_model_keeps_nothing(self) -> None:
        client = warm_client(Server(message([text("a")], model="claude-opus-4-8")))

        asked = await replied(client)

        assert await client.keep_warm(asked + PING_AFTER + dt.timedelta(minutes=1)) == []

    @pytest.mark.parametrize("options", [{"pings": 0}, {"ttl": "5m"}])
    async def test_nothing_when_it_is_off_or_the_cache_lasts_five_minutes(
        self, options: dict[str, Any]
    ) -> None:
        client = warm_client(Server(message([text("a")])), **options)

        asked = await replied(client)

        assert await client.keep_warm(asked + PING_AFTER + dt.timedelta(minutes=1)) == []

    async def test_reset_drops_the_conversation(self, database: Database) -> None:
        client = warm_client(Server(message([text("a")])))
        asked = await replied(client, chat_id=7)
        context = make_context(MagicMockless(), database)
        context.application.bot_data[chat_handler.CLAUDE_KEY] = client

        with pytest.MonkeyPatch.context() as patched:

            async def quiet(*args: Any, **kwargs: Any) -> None:
                return None

            patched.setattr(commands, "reply", quiet)
            await commands.reset(make_update(context.bot, "/reset"), context)

        assert await client.keep_warm(asked + PING_AFTER + dt.timedelta(minutes=1)) == []


class MagicMockless:
    """A chain /reset never looks at."""


class TestTheJob:
    async def _run(self, database: Database, client: Any) -> list[UsageRecord]:
        bot_data = {chat_handler.CLAUDE_KEY: client, chat_handler.DB_KEY: database}
        await cache_warm.keep_warm(SimpleNamespace(application=SimpleNamespace(bot_data=bot_data)))
        async with database.session() as db:
            return list((await db.execute(select(UsageRecord))).scalars())

    async def test_what_a_ping_cost_is_recorded_and_never_as_a_reply(
        self, database: Database, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = warm_client(Server(message([text("a")]), pinged()))
        await replied(client)
        (kept,) = client._warm.values()  # noqa: SLF001
        kept.used_at -= PING_AFTER + dt.timedelta(minutes=1)

        (row,) = await self._run(database, client)

        assert (row.kind, row.chat_id, row.completion_tokens) == (CACHE_WARM, CHAT, 0)
        assert row.cost is not None and row.cost > 0
        assert row.model.startswith("anthropic:")

    async def test_without_claude_it_does_nothing(self, database: Database) -> None:
        assert await self._run(database, None) == []

    def test_the_weekly_summary_names_it(self) -> None:
        assert CACHE_WARM in dict(weekly.OTHER_KINDS)

    def test_it_is_off_unless_asked_for(self) -> None:
        assert Settings.model_fields["llm_claude_cache_warm_pings"].default == 0

    @pytest.mark.parametrize("pings", [0, 2])
    def test_the_job_runs_only_when_it_is_on(self, pings: int) -> None:
        application = bot.build(
            make_settings(
                llm_primary_model=HEAD,
                anthropic_api_key="test-key",
                llm_claude_cache_warm_pings=pings,
            )
        )
        assert application.job_queue is not None
        names = {job.callback.__name__ for job in application.job_queue.jobs()}
        assert ("keep_warm" in names) is bool(pings)
