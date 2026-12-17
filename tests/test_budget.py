import pytest

from llmrouter import models as m
from llmrouter.budget import Budget, estimate_cost


def test_estimate_grows_with_tier_and_label():
    p = "Explain something."
    assert estimate_cost(m.TIERS["small"], p, "easy") < estimate_cost(m.TIERS["large"], p, "easy")
    assert estimate_cost(m.TIERS["large"], p, "easy") < estimate_cost(m.TIERS["large"], p, "hard")


def test_per_request_cap():
    b = Budget(per_request_usd=0.01)
    ok, why = b.allows(0.02)
    assert not ok and "per-request cap" in why
    assert b.allows(0.005)[0]


def test_daily_budget_and_recording():
    b = Budget(daily_usd=1.0)
    b.record(0.95)
    ok, why = b.allows(0.06)
    assert not ok and "past" in why
    assert b.allows(0.04)[0]
    assert b.remaining_usd == pytest.approx(0.05)


def test_soft_limit_pressure():
    b = Budget(daily_usd=10.0, soft_limit=0.8)
    b.record(7.9)
    assert not b.under_pressure
    b.record(0.2)
    assert b.under_pressure
