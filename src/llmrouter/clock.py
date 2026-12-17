"""A pretend clock.

Retries wait, timeouts wait, and a strong model takes seconds to answer. If
the code really slept, the 240-request eval would take an hour and the tests
would be slow and flaky. Instead every wait just moves this clock forward, so
a full run finishes in well under a second and timings are exact.

In production you'd swap this for ``time.monotonic()`` and ``time.sleep()``.
"""

from __future__ import annotations


class SimClock:
    def __init__(self, start_ms: int = 0):
        self.now_ms = start_ms

    def advance(self, ms: int) -> None:
        if ms < 0:
            raise ValueError("time only moves forward")
        self.now_ms += int(ms)

    def sleep(self, ms: int) -> None:
        self.advance(ms)
