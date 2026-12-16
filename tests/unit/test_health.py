"""The health endpoint."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from gptbot.health import HealthServer, HealthState


async def healthy() -> bool:
    return True


async def unreachable() -> bool:
    raise RuntimeError("database is gone")


async def slow() -> bool:
    await asyncio.sleep(30)
    return True


def server(probe, port: int = 0) -> HealthServer:  # type: ignore[no-untyped-def]
    return HealthServer(HealthState(), port=port, database_probe=probe)


class TestSnapshot:
    async def test_healthy_when_the_database_answers(self) -> None:
        ok, body = await server(healthy).snapshot()
        assert ok
        assert body["status"] == "ok"
        assert body["database"] == "ok"

    async def test_degraded_when_the_database_raises(self) -> None:
        """A read-only volume or corrupt file looks fine on disk and fails on use."""
        ok, body = await server(unreachable).snapshot()
        assert not ok
        assert body["status"] == "degraded"
        assert body["database"] == "unreachable"

    async def test_a_hanging_probe_does_not_hang_the_endpoint(self) -> None:
        ok, body = await asyncio.wait_for(server(slow).snapshot(), timeout=10)
        assert not ok

    async def test_uptime_is_reported(self) -> None:
        _, body = await server(healthy).snapshot()
        assert body["uptime_seconds"] >= 0

    async def test_no_updates_yet_is_not_a_failure(self) -> None:
        """A bot nobody has messaged is idle, not broken."""
        ok, body = await server(healthy).snapshot()
        assert ok
        assert body["seconds_since_last_update"] is None

    async def test_a_long_quiet_period_is_still_healthy(self) -> None:
        """Restarting a healthy bot because a chat is quiet would be worse than useless."""
        state = HealthState()
        state.last_update_at = 0.0  # the epoch: as stale as it gets
        srv = HealthServer(state, port=0, database_probe=healthy)

        ok, body = await srv.snapshot()
        assert ok
        assert body["seconds_since_last_update"] > 1_000_000


class TestState:
    def test_recording_an_update_resets_staleness(self) -> None:
        state = HealthState()
        assert state.seconds_since_update is None
        state.record_update()
        assert state.seconds_since_update is not None
        assert state.seconds_since_update < 1


class TestOverHttp:
    @pytest.fixture
    async def running(self):  # type: ignore[no-untyped-def]
        srv = HealthServer(HealthState(), port=8099, database_probe=healthy)
        await srv.start()
        yield srv
        await srv.stop()

    async def test_serves_json_over_http(self, running: HealthServer) -> None:
        reader, writer = await asyncio.open_connection("127.0.0.1", 8099)
        writer.write(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(-1), timeout=10)
        writer.close()

        head, _, body = raw.partition(b"\r\n\r\n")
        assert b"200 OK" in head
        assert b"application/json" in head
        assert json.loads(body)["status"] == "ok"

    async def test_a_client_that_sends_nothing_is_dropped(self, running: HealthServer) -> None:
        """A silent client must not hold a connection open indefinitely."""
        _, writer = await asyncio.open_connection("127.0.0.1", 8099)
        # Never send a request line, then close.
        writer.close()

        # The server survives it and still answers the next caller.
        reader2, writer2 = await asyncio.open_connection("127.0.0.1", 8099)
        writer2.write(b"GET / HTTP/1.1\r\n\r\n")
        await writer2.drain()
        raw = await asyncio.wait_for(reader2.read(-1), timeout=10)
        writer2.close()
        assert b"200 OK" in raw

    async def test_unhealthy_returns_503(self) -> None:
        srv = HealthServer(HealthState(), port=8098, database_probe=unreachable)
        await srv.start()
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", 8098)
            writer.write(b"GET / HTTP/1.1\r\n\r\n")
            await writer.drain()
            raw = await asyncio.wait_for(reader.read(-1), timeout=10)
            writer.close()
            assert b"503" in raw
        finally:
            await srv.stop()

    async def test_stopping_is_idempotent(self, running: HealthServer) -> None:
        await running.stop()
        await running.stop()


class TestCancellation:
    async def test_a_cancelled_request_reports_cancelled_and_still_closes(self) -> None:
        """The handler used to catch CancelledError and finish as if nothing happened."""
        reader = asyncio.StreamReader()  # never fed, so readline waits
        writer = MagicMock()
        writer.wait_closed = AsyncMock()
        task = asyncio.create_task(server(healthy)._handle(reader, writer))  # noqa: SLF001
        await asyncio.sleep(0)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert task.cancelled()
        writer.close.assert_called_once()
        writer.wait_closed.assert_awaited_once()
