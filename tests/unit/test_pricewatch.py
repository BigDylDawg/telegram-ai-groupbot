"""Noticing a reprice or a model leaving the listing (llm/pricewatch.py, 0032)."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy import select

from gptbot import bot
from gptbot.chat import weekly
from gptbot.db import preferences
from gptbot.db import weekly as records
from gptbot.db.models import ModelPrice
from gptbot.db.prices import Seen
from gptbot.db.session import Database
from gptbot.handlers import chat as chat_handler
from gptbot.llm import pricewatch
from gptbot.llm.catalogue import Catalogue
from gptbot.llm.chain import ModelChain
from gptbot.llm.client import OpenRouterClient

NOW = dt.datetime(2026, 12, 2, 12, tzinfo=dt.UTC)
CARBON = "google/gemini-4-carbon"


def entry(prompt: str = "0.000002", completion: str = "0.00001") -> dict[str, Any]:
    return {"id": CARBON, "pricing": {"prompt": prompt, "completion": completion}}


class TestObserve:
    def test_a_first_sighting_says_nothing(self) -> None:
        assert pricewatch.observe(None, entry()) == (Seen("0.000002", "0.00001"), None)

    def test_the_same_price_says_nothing(self) -> None:
        assert pricewatch.observe(Seen("0.000002", "0.00001"), entry())[1] is None

    def test_a_new_price_is_a_reprice(self) -> None:
        """Carbon on 2026-12-01: $2/$10 to $4/$20, every endpoint alike."""
        state, change = pricewatch.observe(
            Seen("0.000002", "0.00001"), entry("0.000004", "0.00002")
        )
        assert change == pricewatch.REPRICED
        assert state == Seen("0.000004", "0.00002")

    def test_a_router_listing_minus_one_is_compared_as_written(self) -> None:
        assert pricewatch.observe(Seen("-1", "-1"), entry("-1", "-1"))[1] is None

    def test_one_miss_is_a_blink_and_two_are_gone(self) -> None:
        listed = Seen("0", "0")
        once, change = pricewatch.observe(listed, None)
        assert change is None and once.listed and once.missed == 1
        twice, change = pricewatch.observe(once, None)
        assert change == pricewatch.UNLISTED and not twice.listed
        thrice, change = pricewatch.observe(twice, None)
        assert change is None and not thrice.listed

    def test_a_miss_then_a_sighting_starts_the_count_again(self) -> None:
        once, _ = pricewatch.observe(Seen("0", "0"), None)
        back, change = pricewatch.observe(once, entry("0", "0"))
        assert change is None and back.missed == 0

    def test_back_after_going_is_relisted(self) -> None:
        state, change = pricewatch.observe(Seen("0", "0", listed=False, missed=3), entry())
        assert change == pricewatch.RELISTED and state.listed


def test_prices_read_per_million_and_odd_ones_as_unknown() -> None:
    assert pricewatch.price_pair("0.000004", "0.00002") == "$4.00/$20.00"
    assert pricewatch.price_pair("-1", None) == "?/?"
    assert pricewatch.price_pair("free", "0") == "?/$0.00"


def test_claude_entries_are_never_watched() -> None:
    assert pricewatch.watched(["anthropic:claude-opus-5-5", CARBON], ["x/pin", ""]) == {
        CARBON,
        "x/pin",
    }


class TestTheWatch:
    async def test_it_seeds_then_notices_and_records_for_the_week(
        self, database: Database, capsys: pytest.CaptureFixture[str]
    ) -> None:
        await pricewatch.watch(database, {CARBON: entry()}, {CARBON}, NOW)
        assert "model_repriced" not in capsys.readouterr().out

        later = NOW + dt.timedelta(hours=1)
        await pricewatch.watch(database, {CARBON: entry("0.000004", "0.00002")}, {CARBON}, later)

        assert "model_repriced" in capsys.readouterr().out
        async with database.session() as db:
            figures = await records.read(db, since=NOW, now=later)
        assert figures.price_changes == (
            (CARBON, "repriced", "0.000002", "0.00001", "0.000004", "0.00002"),
        )
        assert weekly.model_lines(figures) == [
            f"- {CARBON}: repriced, $2.00/$10.00 to $4.00/$20.00"
        ]

    async def test_a_model_gone_two_reads_running_is_said_once(
        self, database: Database, capsys: pytest.CaptureFixture[str]
    ) -> None:
        free = "g/gemma:free"
        await pricewatch.watch(database, {free: entry("0", "0")}, {free}, NOW)
        for hour in (1, 2, 3):
            await pricewatch.watch(database, {}, {free}, NOW + dt.timedelta(hours=hour))

        assert capsys.readouterr().out.count("chain_model_unlisted") == 1
        async with database.session() as db:
            figures = await records.read(db, since=NOW, now=NOW + dt.timedelta(hours=3))
        assert weekly.model_lines(figures) == [f"- {free}: no longer listed"]

    async def test_a_change_from_before_the_week_is_not_shown(self, database: Database) -> None:
        await pricewatch.watch(database, {CARBON: entry()}, {CARBON}, NOW)
        await pricewatch.watch(database, {CARBON: entry("0.000004")}, {CARBON}, NOW)

        async with database.session() as db:
            figures = await records.read(
                db, since=NOW + dt.timedelta(days=1), now=NOW + dt.timedelta(days=8)
            )
        assert figures.price_changes == ()

    async def test_a_database_failure_is_logged_never_raised(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from sqlalchemy.exc import OperationalError

        broken = MagicMock()
        broken.session.side_effect = OperationalError("x", {}, Exception("locked"))

        await pricewatch.watch(broken, {CARBON: entry()}, {CARBON}, NOW)

        assert "price_watch_failed" in capsys.readouterr().out


class TestTheHourlyJob:
    def context(self, database: Database, catalogue: Any) -> MagicMock:
        chain = ModelChain(
            OpenRouterClient("k", client=httpx.AsyncClient()),
            chain=[CARBON, "anthropic:claude-opus-5-5", "g/free:free"],
            max_tokens=2000,
        )
        context = MagicMock()
        context.application.bot_data = {
            chat_handler.CATALOGUE_KEY: catalogue,
            chat_handler.DB_KEY: database,
            chat_handler.CHAIN_KEY: chain,
        }
        return context

    async def test_the_catalogue_job_watches_the_chain_and_the_pins(
        self, database: Database
    ) -> None:
        catalogue = MagicMock(spec=Catalogue)
        catalogue.refresh_tool_models = AsyncMock(return_value=frozenset())
        catalogue.listing.return_value = {CARBON: entry(), "x/pinned": entry("0", "0")}
        async with database.session() as db:
            await preferences.pin_model(db, -100, "x/pinned")

        await bot._refresh_tool_models(self.context(database, catalogue))  # noqa: SLF001

        async with database.session() as db:
            rows = {row.model: row for row in (await db.execute(select(ModelPrice))).scalars()}
        assert set(rows) == {CARBON, "g/free:free", "x/pinned"}
        assert rows["g/free:free"].missed == 1

    async def test_a_failed_read_watches_nothing(self, database: Database) -> None:
        from gptbot.llm.errors import CatalogueUnavailable

        catalogue = MagicMock(spec=Catalogue)
        catalogue.refresh_tool_models = AsyncMock(side_effect=CatalogueUnavailable("down"))
        catalogue.tool_models.return_value = frozenset()

        await bot._refresh_tool_models(self.context(database, catalogue))  # noqa: SLF001

        async with database.session() as db:
            assert (await db.execute(select(ModelPrice))).first() is None
        catalogue.listing.assert_not_called()
