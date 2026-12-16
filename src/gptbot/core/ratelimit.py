"""Per-user rate limiting.

This exists to protect the shared upstream pool, not to ration access. Free
models on OpenRouter draw on capacity everyone else is drawing on too, and the
probe measured four of six calls throttled during a burst from a single user.
An allowlisted group can now send files as well as text, so one enthusiastic
person can degrade the bot for everyone in the room.

A token bucket rather than a fixed window: it allows a natural burst of a few
messages in a row, which is how people actually talk, while holding the
sustained rate down.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from gptbot.log import get_logger

log = get_logger(__name__)


@dataclass
class Bucket:
    """One user's allowance."""

    tokens: float
    updated_at: float


@dataclass
class RateLimiter:
    """Token buckets keyed by user.

    `capacity` is the burst: how many messages can arrive back to back.
    `per_minute` is the refill rate, so the sustained ceiling.
    """

    capacity: int = 5
    per_minute: float = 12.0
    now: Callable[[], float] = time.monotonic
    _buckets: dict[int, Bucket] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {self.capacity}")
        if self.per_minute <= 0:
            raise ValueError(f"per_minute must be positive, got {self.per_minute}")

    @property
    def _refill_per_second(self) -> float:
        return self.per_minute / 60.0

    def check(self, user_id: int) -> float | None:
        """Consume one token. Returns None if allowed, else seconds to wait.

        Refills lazily rather than on a timer: a bucket only needs updating
        when it is looked at, so idle users cost nothing.
        """
        now = self.now()
        bucket = self._buckets.get(user_id)

        if bucket is None:
            bucket = Bucket(tokens=float(self.capacity), updated_at=now)
            self._buckets[user_id] = bucket
        else:
            elapsed = max(0.0, now - bucket.updated_at)
            bucket.tokens = min(
                float(self.capacity), bucket.tokens + elapsed * self._refill_per_second
            )
            bucket.updated_at = now

        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return None

        needed = 1.0 - bucket.tokens
        return needed / self._refill_per_second

    def forget(self, user_id: int) -> None:
        self._buckets.pop(user_id, None)

    def prune(self, older_than: float = 3600.0) -> int:
        """Drop buckets untouched for a while, so the map cannot grow forever.

        A full bucket carries no information, so discarding it loses nothing:
        the user's next message rebuilds it full anyway.
        """
        cutoff = self.now() - older_than
        stale = [uid for uid, b in self._buckets.items() if b.updated_at < cutoff]
        for uid in stale:
            del self._buckets[uid]
        return len(stale)

    @property
    def tracked_users(self) -> int:
        return len(self._buckets)
