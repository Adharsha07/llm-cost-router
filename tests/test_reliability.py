from llmrouter.reliability import (CLOSED, HALF_OPEN, OPEN, CircuitBreaker,
                                   NoBreaker, RetryPolicy)


def test_backoff_doubles_and_is_capped():
    rp = RetryPolicy(base_ms=100, cap_ms=1000)
    waits = [rp.backoff_ms(a, "k") for a in range(1, 8)]
    for attempt, w in enumerate(waits, start=1):
        ceiling = min(1000, 100 * 2 ** (attempt - 1))
        assert ceiling / 2 <= w <= ceiling
    assert max(waits) <= 1000


def test_backoff_is_deterministic_but_differs_by_key():
    rp = RetryPolicy()
    assert rp.backoff_ms(2, "a") == rp.backoff_ms(2, "a")
    assert len({rp.backoff_ms(3, f"k{i}") for i in range(20)}) > 5


def test_breaker_opens_after_threshold_and_blocks():
    b = CircuitBreaker("m", failure_threshold=3, cooldown_ms=1000)
    assert not b.on_failure(0) and not b.on_failure(10)
    assert b.on_failure(20)
    assert b.state == OPEN and b.times_opened == 1
    assert not b.allow(500)


def test_half_open_success_closes():
    b = CircuitBreaker("m", failure_threshold=1, cooldown_ms=1000)
    b.on_failure(0)
    assert b.allow(1000) and b.state == HALF_OPEN
    b.on_success()
    assert b.state == CLOSED and b.allow(1001)


def test_half_open_failure_reopens():
    b = CircuitBreaker("m", failure_threshold=1, cooldown_ms=1000)
    b.on_failure(0)
    b.allow(1500)
    assert b.on_failure(1500)
    assert b.state == OPEN and b.times_opened == 2
    assert not b.allow(2000)


def test_success_resets_the_count():
    b = CircuitBreaker("m", failure_threshold=3)
    b.on_failure(0)
    b.on_failure(1)
    b.on_success()
    assert not b.on_failure(2)
    assert b.state == CLOSED


def test_no_breaker_never_opens():
    b = NoBreaker("m", failure_threshold=1)
    for t in range(10):
        b.on_failure(t)
    assert b.state == CLOSED and b.allow(10)
