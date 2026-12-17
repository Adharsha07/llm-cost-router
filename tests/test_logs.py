import io
import json

import pytest

from llmrouter.logs import EventLog, explain, read


def test_unknown_event_is_refused():
    with pytest.raises(ValueError):
        EventLog().emit("made_up", "r1", 0)


def test_sink_gets_one_json_line_per_event(tmp_path):
    path = tmp_path / "log.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        log = EventLog(f)
        log.emit("classified", "r1", 0, label="easy")
        log.emit("completed", "r1", 900, model="small")
    rows = read(path)
    assert [r["event"] for r in rows] == ["classified", "completed"]
    assert rows[1] == {"seq": 2, "ts_ms": 900, "request_id": "r1",
                       "event": "completed", "model": "small"}


def test_explain_is_readable():
    sink = io.StringIO()
    log = EventLog(sink)
    log.emit("attempt", "r1", 5, model="small", attempt=1)
    text = explain(log.events)
    assert "attempt" in text and "model=small" in text
    assert json.loads(sink.getvalue())["event"] == "attempt"
