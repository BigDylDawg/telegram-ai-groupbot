"""A minimal HTTP health endpoint.

Raw asyncio rather than a web framework. The bot needs exactly one endpoint
returning a small JSON document, and pulling in a framework for that would add
a dependency, a worker model, and a configuration surface to maintain, all to
avoid about forty lines.

What it reports, and why each matters:

- **database**: a real query, not a file existence check. A volume that has
  become read-only, or a corrupt database, looks fine on disk and fails on the
  first write.
- **last_update**: how long since Telegram sent anything. Deliberately *not*
  treated as unhealthy. A quiet chat is normal, and restarting a healthy bot
  because nobody has spoken to it would be worse than useless.
- **uptime**: makes a restart loop obvious at a glance.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from gptbot.log import get_logger

log = get_logger(__name__)

Probe = Callable[[], Awaitable[bool]]


@dataclass
class HealthState:
    """Shared, mutable view of how the bot is doing."""

    started_at: float = field(default_factory=time.time)
    last_update_at: float | None = None

    def record_update(self) -> None:
        self.last_update_at = time.time()

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self.started_at

    @property
    def seconds_since_update(self) -> float | None:
        if self.last_update_at is None:
            return None
        return time.time() - self.last_update_at


class HealthServer:
    """Serves GET on any path with a JSON status document."""

    def __init__(
        self,
        state: HealthState,
        *,
        port: int,
        database_probe: Probe,
        host: str = "0.0.0.0",  # noqa: S104 - must be reachable from the compose healthcheck
    ) -> None:
        self._state = state
        self._port = port
        self._host = host
        self._probe = database_probe
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, self._host, self._port)
        log.info("health_server_started", port=self._port)

    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        await self._server.wait_closed()
        self._server = None
        log.info("health_server_stopped")

    async def snapshot(self) -> tuple[bool, dict[str, Any]]:
        """Current status, and whether it counts as healthy."""
        try:
            database_ok = await asyncio.wait_for(self._probe(), timeout=5.0)
        except Exception as exc:  # noqa: BLE001 - any probe failure means degraded
            # Deliberately broad: a health endpoint that raises is useless, and
            # every failure mode here (timeout, locked file, corrupt database,
            # disposed engine) means the same thing to a caller.
            log.warning("health_probe_failed", error=str(exc)[:200])
            database_ok = False

        since = self._state.seconds_since_update
        body = {
            "status": "ok" if database_ok else "degraded",
            "database": "ok" if database_ok else "unreachable",
            "uptime_seconds": round(self._state.uptime_seconds, 1),
            # Reported, never fatal: a quiet chat is not a broken bot.
            "seconds_since_last_update": None if since is None else round(since, 1),
        }
        return database_ok, body

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            # Read only the request line. Nothing here varies by header, and a
            # client that never sends one must not hold the connection open.
            try:
                await asyncio.wait_for(reader.readline(), timeout=5.0)
            except TimeoutError:
                return

            healthy, body = await self.snapshot()
            payload = json.dumps(body).encode()
            status = "200 OK" if healthy else "503 Service Unavailable"
            writer.write(
                f"HTTP/1.1 {status}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                "Connection: close\r\n"
                "\r\n".encode()
                + payload
            )
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            # Cancellation is not swallowed here or above: a task that absorbs
            # its own cancel reports a normal finish to whatever cancelled it.
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()
