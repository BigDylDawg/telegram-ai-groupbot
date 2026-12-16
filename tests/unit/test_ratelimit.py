"""Token bucket rate limiting."""

from __future__ import annotations

import pytest

from gptbot.core.ratelimit import RateLimiter


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@pytest.fixture
def clock() -> Clock:
    return Clock()


def limiter(clock: Clock, capacity: int = 3, per_minute: float = 60.0) -> RateLimiter:
    return RateLimiter(capacity=capacity, per_minute=per_minute, now=clock)


def test_burst_up_to_capacity_is_allowed(clock: Clock) -> None:
    """People send a few messages in a row. That is normal, not abuse."""
    r = limiter(clock)
    assert [r.check(1) for _ in range(3)] == [None, None, None]


def test_capacity_plus_one_is_refused(clock: Clock) -> None:
    r = limiter(clock)
    for _ in range(3):
        r.check(1)
    assert r.check(1) is not None


def test_refusal_reports_a_sensible_wait(clock: Clock) -> None:
    r = limiter(clock, capacity=1, per_minute=60.0)
    r.check(1)
    wait = r.check(1)
    assert wait is not None
    assert 0 < wait <= 1.01


def test_bucket_refills_over_time(clock: Clock) -> None:
    r = limiter(clock, capacity=2, per_minute=60.0)
    r.check(1)
    r.check(1)
    assert r.check(1) is not None

    clock.advance(1.0)
    assert r.check(1) is None


def test_refill_is_capped_at_capacity(clock: Clock) -> None:
    """An idle user does not accumulate an unlimited allowance."""
    r = limiter(clock, capacity=3, per_minute=60.0)
    clock.advance(3600)
    assert [r.check(1) for _ in range(3)] == [None, None, None]
    assert r.check(1) is not None


def test_users_are_limited_independently(clock: Clock) -> None:
    """One noisy person must not silence everyone else in the group."""
    r = limiter(clock, capacity=1)
    assert r.check(1) is None
    assert r.check(1) is not None
    assert r.check(2) is None


def test_sustained_rate_matches_the_configured_ceiling(clock: Clock) -> None:
    r = limiter(clock, capacity=1, per_minute=60.0)
    allowed = 0
    for _ in range(20):
        if r.check(1) is None:
            allowed += 1
        clock.advance(1.0)
    assert 18 <= allowed <= 20


def test_forget_clears_a_user(clock: Clock) -> None:
    r = limiter(clock, capacity=1)
    r.check(1)
    r.forget(1)
    assert r.check(1) is None


def test_prune_drops_idle_buckets(clock: Clock) -> None:
    """The map must not grow without bound in a busy group."""
    r = limiter(clock)
    for uid in range(10):
        r.check(uid)
    assert r.tracked_users == 10

    clock.advance(7200)
    assert r.prune(older_than=3600) == 10
    assert r.tracked_users == 0


def test_prune_keeps_recent_buckets(clock: Clock) -> None:
    r = limiter(clock)
    r.check(1)
    clock.advance(10)
    r.check(2)
    assert r.prune(older_than=3600) == 0


def test_pruning_a_used_bucket_does_not_grant_a_free_burst(clock: Clock) -> None:
    """Pruning only removes idle buckets, which have refilled to full anyway."""
    r = limiter(clock, capacity=1, per_minute=1.0)
    r.check(1)
    clock.advance(30)
    r.prune(older_than=3600)
    assert r.check(1) is not None


@pytest.mark.parametrize(("capacity", "per_minute"), [(0, 10.0), (-1, 10.0)])
def test_invalid_capacity_is_refused(capacity: int, per_minute: float) -> None:
    with pytest.raises(ValueError, match="capacity"):
        RateLimiter(capacity=capacity, per_minute=per_minute)


def test_invalid_rate_is_refused() -> None:
    with pytest.raises(ValueError, match="per_minute"):
        RateLimiter(capacity=1, per_minute=0)
