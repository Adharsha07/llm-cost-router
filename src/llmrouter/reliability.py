"""Retry with backoff, and a circuit breaker.

Retry with exponential backoff: when a call fails for a reason that might
pass (a 429, a 503, a timeout), wait and try again, doubling the wait each
time, with some jitter so many clients don't all retry at the same instant.

Circuit breaker: if a model keeps failing, stop sending it traffic for a
while. Each request would otherwise burn its whole retry budget against a
dead service before falling back. The breaker has three states:

* closed: normal, calls go through, failures are counted
* open: calls are refused straight away until a cooldown passes
* half-open: after the cooldown, one trial call is let through; success
  closes the breaker, failure opens it again
"""

from __future__ import annotations

from dataclasses import dataclass

from .detrand import unit

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_ms: int = 250
    cap_ms: int = 4_000

    def backoff_ms(self, attempt: int, key: str) -> int:
        """Wait before attempt ``attempt + 1``. "Full jitter": anywhere from
        half to all of the exponential value, picked deterministically."""
        ceiling = min(self.cap_ms, self.base_ms * 2 ** (attempt - 1))
        return int(ceiling * (0.5 + 0.5 * unit("backoff", key, attempt)))


NO_RETRY = RetryPolicy(max_attempts=1)


class CircuitBreaker:
    def __init__(self, name: str, failure_threshold: int = 4, cooldown_ms: int = 30_000):
        self.name = name
        self.failure_threshold = failure_threshold
        self.cooldown_ms = cooldown_ms
        self.state = CLOSED
        self.failures = 0
        self.opened_at = 0
        self.times_opened = 0

    def allow(self, now_ms: int) -> bool:
        if self.state == OPEN:
            if now_ms - self.opened_at >= self.cooldown_ms:
                self.state = HALF_OPEN  # let one trial call through
                return True
            return False
        return True

    def on_success(self) -> None:
        self.state = CLOSED
        self.failures = 0

    def on_failure(self, now_ms: int) -> bool:
        """Count a failure. Returns True if this failure opened the breaker."""
        if self.state == HALF_OPEN:
            self._open(now_ms)
            return True
        self.failures += 1
        if self.state == CLOSED and self.failures >= self.failure_threshold:
            self._open(now_ms)
            return True
        return False

    def _open(self, now_ms: int) -> None:
        self.state = OPEN
        self.opened_at = now_ms
        self.failures = 0
        self.times_opened += 1


class NoBreaker(CircuitBreaker):
    """A breaker that never opens, to measure what the breaker buys you."""

    def on_failure(self, now_ms: int) -> bool:
        return False
