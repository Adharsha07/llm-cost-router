"""Structured logs: one JSON object per decision.

Every step the router takes (classify, plan, budget check, call attempt,
retry, breaker change, fallback, final result) becomes one line of JSON with
the same core fields: ``ts_ms``, ``request_id``, ``seq`` and ``event``. Lines
like these can be loaded into any log tool, or straight into a warehouse
table, and filtered by request id to replay exactly why a request went where
it did. Printed sentences can't be queried; JSON lines can.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import IO, Iterable

EVENTS = {
    "classified", "planned", "budget_skip", "breaker_skip", "attempt",
    "call_ok", "call_failed", "retry_wait", "breaker_opened", "escalate",
    "fallback", "completed", "failed", "rejected",
}


class EventLog:
    def __init__(self, sink: IO[str] | None = None):
        self.events: list[dict] = []
        self._sink = sink
        self._seq = 0

    def emit(self, event: str, request_id: str, ts_ms: int, **fields) -> dict:
        if event not in EVENTS:
            raise ValueError(f"unknown event type: {event}")
        self._seq += 1
        record = {"seq": self._seq, "ts_ms": ts_ms, "request_id": request_id,
                  "event": event, **fields}
        self.events.append(record)
        if self._sink is not None:
            self._sink.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def for_request(self, request_id: str) -> list[dict]:
        return [e for e in self.events if e["request_id"] == request_id]

    def count(self, event: str) -> int:
        return sum(1 for e in self.events if e["event"] == event)


def read(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def explain(events: Iterable[dict]) -> str:
    """Turn one request's events into a readable story."""
    out = []
    for e in events:
        rest = {k: v for k, v in e.items() if k not in {"seq", "ts_ms", "request_id", "event"}}
        detail = ", ".join(f"{k}={v}" for k, v in sorted(rest.items()))
        out.append(f"{e['ts_ms']:>9} ms  {e['event']:<15} {detail}")
    return "\n".join(out)
