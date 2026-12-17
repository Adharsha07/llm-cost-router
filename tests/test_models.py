import pytest

from llmrouter import models as m


def test_cost_math():
    spec = m.TIERS["large"]
    assert spec.cost(1_000_000, 0) == pytest.approx(15.0)
    assert spec.cost(1000, 1000) == pytest.approx(0.015 + 0.075)


def test_tiers_get_pricier_slower_and_stronger():
    s, md, lg = (m.TIERS[t] for t in m.TIER_ORDER)
    assert s.price_out < md.price_out < lg.price_out
    assert s.capability < md.capability < lg.capability
    assert s.ms_per_token < md.ms_per_token < lg.ms_per_token


def test_p_correct_shape():
    assert m.p_correct(0.5, 0.5) == pytest.approx(0.5)
    assert m.p_correct(0.9, 0.2) > 0.99
    assert m.p_correct(0.3, 0.9) < 0.01


def test_token_count():
    assert m.count_tokens("abcd" * 10) == 10
    assert m.count_tokens("") == 1


def test_call_is_deterministic():
    model = m.FakeModel(m.TIERS["medium"], m.FaultPlan.none())
    a = model.call("r010", "hello there", 0.5, "gold", 0, 1)
    b = model.call("r010", "hello there", 0.5, "gold", 0, 1)
    assert a == b
    assert a.text in ("gold", "wrong:medium:r010")
    assert a.correct == (a.text == "gold")


def test_outage_only_inside_window():
    faults = m.FaultPlan(rate_limit={}, slow_spike={}, outages=(("medium", 1000, 2000),))
    model = m.FakeModel(m.TIERS["medium"], faults)
    with pytest.raises(m.ServerError):
        model.call("r1", "hi", 0.3, "g", 1500, 1)
    assert model.call("r1", "hi", 0.3, "g", 2000, 1).model == "medium"
    other = m.FakeModel(m.TIERS["small"], faults)
    assert other.call("r1", "hi", 0.3, "g", 1500, 1).model == "small"


def test_rate_limits_happen_at_roughly_the_set_rate():
    faults = m.FaultPlan(rate_limit={"small": 0.2}, slow_spike={}, outages=())
    model = m.FakeModel(m.TIERS["small"], faults)
    hits = 0
    for i in range(500):
        try:
            model.call(f"r{i}", "hi", 0.2, "g", 0, 1)
        except m.RateLimited:
            hits += 1
    assert 70 < hits < 130


def test_slow_spike_becomes_timeout_with_input_tokens():
    faults = m.FaultPlan(rate_limit={}, slow_spike={"large": 1.0}, outages=())
    model = m.FakeModel(m.TIERS["large"], faults)
    with pytest.raises(m.CallTimeout) as info:
        model.call("r1", "x" * 400, 0.9, "g", 0, 1)
    assert info.value.tokens_in == m.SYSTEM_PROMPT_TOKENS + 100


def test_prompt_too_long_is_not_retryable():
    model = m.FakeModel(m.TIERS["small"], m.FaultPlan.none())
    with pytest.raises(m.BadRequest) as info:
        model.call("r1", "x" * 40_000, 0.2, "g", 0, 1)
    assert info.value.retryable is False


def test_confidence_tracks_correctness_on_average():
    model = m.FakeModel(m.TIERS["medium"], m.FaultPlan.none())
    right, wrong = [], []
    for i in range(400):
        r = model.call(f"r{i}", "hi", 0.7, "g", 0, 1)
        (right if r.correct else wrong).append(r.confidence)
    assert right and wrong
    assert sum(right) / len(right) > sum(wrong) / len(wrong) + 0.2
