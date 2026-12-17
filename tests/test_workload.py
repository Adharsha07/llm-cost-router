from pathlib import Path

from llmrouter.workload import (ARRIVAL_GAP_MS, KINDS, Request, adhoc, generate,
                                load, save)

ROOT = Path(__file__).resolve().parents[1]


def test_same_seed_same_requests():
    assert generate(50, seed=3) == generate(50, seed=3)
    assert generate(50, seed=3) != generate(50, seed=4)


def test_ids_unique_and_arrivals_evenly_spaced(requests_):
    assert len(requests_) == 240
    assert len({r.id for r in requests_}) == 240
    gaps = {b.arrival_ms - a.arrival_ms for a, b in zip(requests_, requests_[1:])}
    assert gaps == {ARRIVAL_GAP_MS}


def test_every_kind_appears_and_difficulty_in_range(requests_):
    assert {r.kind for r in requests_} == {k for k, _ in KINDS}
    assert all(0 < r.true_difficulty < 1 for r in requests_)
    assert all(r.gold for r in requests_)


def test_save_load_roundtrip(tmp_path, requests_):
    path = tmp_path / "w.jsonl"
    save(requests_[:10], path)
    assert load(path) == requests_[:10]


def test_committed_workload_matches_generator(requests_):
    assert load(ROOT / "data" / "workload.jsonl") == requests_


def test_adhoc_request_has_no_gold():
    r = adhoc("hello", 0.3)
    assert isinstance(r, Request) and r.gold == "" and r.true_difficulty == 0.3
