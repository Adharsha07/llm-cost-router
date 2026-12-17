from llmrouter import models as m
from llmrouter.budget import Budget
from llmrouter.logs import EVENTS, EventLog
from llmrouter.policies import Plan
from llmrouter.reliability import NO_RETRY
from llmrouter.router import Router, RouterConfig
from llmrouter.workload import Request

NO_FAULTS = m.FaultPlan.none()
EASY_PROMPT = "Translate the word 'book' into Spanish."
HARD_PROMPT = ("Find every bug and explain the fix step by step:\n```\n"
               "def f(xs):\n    return sum(xs) / 0\n```")
TERMINAL = {"completed", "failed", "rejected"}


def req(prompt=EASY_PROMPT, difficulty=0.15, rid="t1", at=0, gold="libro"):
    return Request(rid, "test", prompt, at, difficulty, gold)


def fixed(chain, bar=None):
    return lambda guess, budget: Plan(tuple(chain), bar, "test plan")


def test_easy_request_goes_to_small():
    out = Router("classifier", faults=NO_FAULTS).handle(req())
    assert out.status == "ok" and out.model == "small" and out.label == "easy"
    assert out.correct and out.text == "libro"


def test_hard_request_goes_to_large():
    out = Router("classifier", faults=NO_FAULTS).handle(req(HARD_PROMPT, 0.8, gold="x"))
    assert out.model == "large" and out.label == "hard"


def test_fallback_when_main_tier_is_down():
    faults = m.FaultPlan(rate_limit={}, slow_spike={}, outages=(("small", 0, 10**9),))
    log = EventLog()
    out = Router("classifier", faults=faults, log=log).handle(req())
    assert out.status == "ok" and out.model == "medium"
    assert out.fallbacks == 1 and out.failed_calls == 3 and out.retries == 2
    assert log.count("fallback") == 1


def test_breaker_skips_a_dead_tier_for_later_requests():
    faults = m.FaultPlan(rate_limit={}, slow_spike={}, outages=(("small", 0, 10**9),))
    router = Router("classifier", faults=faults,
                    config=RouterConfig(breaker_threshold=3, breaker_cooldown_ms=60_000))
    first = router.handle(req(rid="a", at=0))
    second = router.handle(req(rid="b", at=2000))
    assert first.failed_calls == 3 and second.failed_calls == 0
    assert second.model == "medium"
    assert router.log.count("breaker_opened") == 1
    assert any(e["event"] == "breaker_skip" for e in router.log.for_request("b"))


def test_no_fallback_config_fails_instead():
    faults = m.FaultPlan(rate_limit={}, slow_spike={}, outages=(("small", 0, 10**9),))
    out = Router("classifier", faults=faults,
                 config=RouterConfig(use_fallback=False, retry=NO_RETRY)).handle(req())
    assert out.status == "failed" and out.failed_calls == 1


def test_everything_down_means_failed():
    faults = m.FaultPlan(rate_limit={}, slow_spike={},
                         outages=tuple((t, 0, 10**9) for t in m.TIER_ORDER))
    log = EventLog()
    out = Router("cascade", faults=faults, log=log).handle(req())
    assert out.status == "failed" and out.model is None
    assert log.count("failed") == 1


def test_over_budget_tiers_are_skipped_then_rejected():
    tight = Budget(per_request_usd=1e-9)
    log = EventLog()
    out = Router("classifier", faults=NO_FAULTS, budget=tight, log=log).handle(req())
    assert out.status == "rejected" and out.cost == 0
    assert log.count("budget_skip") == 2 and log.count("rejected") == 1


def test_per_request_cap_moves_hard_request_down_a_tier():
    cap = Budget(per_request_usd=0.03)
    out = Router("classifier", faults=NO_FAULTS, budget=cap).handle(req(HARD_PROMPT, 0.8, gold="x"))
    assert out.status == "ok" and out.model == "medium"


def test_spend_is_recorded_in_budget():
    budget = Budget()
    out = Router("classifier", faults=NO_FAULTS, budget=budget).handle(req())
    assert budget.spent_usd == out.cost > 0


def test_cascade_escalates_on_low_confidence():
    log = EventLog()
    out = Router(fixed(["small", "medium", "large"], bar=1.01), faults=NO_FAULTS,
                 log=log).handle(req())
    # Nothing ever reaches confidence 1.01, so it climbs to the top and keeps that answer.
    assert out.escalations == 2 and out.model == "large"
    assert out.wasted_cost > 0 and out.cost > out.wasted_cost
    assert log.count("escalate") == 2


def test_unsure_answer_is_kept_when_higher_tiers_fail():
    faults = m.FaultPlan(rate_limit={}, slow_spike={}, outages=(("medium", 0, 10**9),))
    out = Router(fixed(["small", "medium"], bar=1.01), faults=faults).handle(req())
    assert out.status == "ok" and out.model == "small"
    assert "unsure" in out.reason


def test_deadline_stops_retrying():
    faults = m.FaultPlan(rate_limit={}, slow_spike={"large": 1.0}, outages=())
    out = Router(fixed(["large"]), faults=faults,
                 config=RouterConfig(deadline_ms=25_000)).handle(req(HARD_PROMPT, 0.8))
    assert out.status == "failed" and out.reason == "deadline passed"
    assert out.attempts == 2  # 20 s timeout, then the deadline cuts it off
    assert out.wasted_cost == out.cost > 0  # timeouts still bill the prompt


def test_bad_request_is_not_retried():
    roomy = Budget(per_request_usd=1.0)
    out = Router(fixed(["small", "large"]), faults=NO_FAULTS, budget=roomy).handle(req("x" * 40_000, 0.2))
    assert out.model == "large" and out.retries == 0 and out.failed_calls == 1


def test_log_events_are_well_formed(requests_):
    log = EventLog()
    router = Router("cascade", log=log)
    for r in requests_[:60]:
        router.handle(r)
    seqs = [e["seq"] for e in log.events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert {e["event"] for e in log.events} <= EVENTS
    for r in requests_[:60]:
        events = log.for_request(r.id)
        assert events[0]["event"] == "classified" and events[1]["event"] == "planned"
        assert [e["event"] for e in events].count("completed") + \
            [e["event"] for e in events].count("failed") + \
            [e["event"] for e in events].count("rejected") == 1
        assert events[-1]["event"] in TERMINAL
        ts = [e["ts_ms"] for e in events]
        assert ts == sorted(ts)


def test_latency_counts_waits_and_calls():
    faults = m.FaultPlan(rate_limit={}, slow_spike={}, outages=(("small", 0, 10**9),))
    log = EventLog()
    out = Router("classifier", faults=faults, log=log).handle(req())
    done = [e for e in log.events if e["event"] == "completed"][0]
    assert out.latency_ms == done["ts_ms"] > 0
