import json

import pytest

from llmrouter import evaluate as ev
from llmrouter import models as m
from llmrouter.budget import Budget


@pytest.fixture(scope="module")
def reports(requests_):
    return {r.name: r for r in ev.compare(requests_)}


def test_percentile():
    assert ev.percentile([5, 1, 3, 2, 4], 50) == 3
    assert ev.percentile(list(range(1, 101)), 95) == 95
    assert ev.percentile([], 50) == 0


def test_runs_are_reproducible(requests_):
    a, _ = ev.run_policy("cascade", requests_)
    b, _ = ev.run_policy("cascade", requests_)
    assert a == b


def test_oracle_is_the_best_possible(reports):
    oracle = reports["oracle (not achievable)"]
    for name, r in reports.items():
        assert oracle.quality >= r.quality, name
    assert oracle.cost_per_correct < reports["always-large (no daily budget)"].cost_per_correct


def test_classifier_routing_saves_money_for_little_quality(reports):
    big = reports["always-large (no daily budget)"]
    clf = reports["classifier"]
    assert clf.cost_usd < 0.7 * big.cost_usd
    assert clf.quality >= big.quality - 0.08
    assert clf.quality >= 0.85


def test_cheap_model_alone_is_not_enough(reports):
    small = reports["always-small"]
    assert small.quality < 0.7
    assert small.quality_by_label["hard"] < 0.05


def test_daily_budget_runs_out_for_always_large(reports):
    capped = reports["always-large"]
    assert capped.rejected > 0
    # The check uses an *estimate*, so the last call can overshoot a little
    # (a short prompt guessed easy that turns out to need a long answer).
    assert 3.00 <= capped.cost_usd <= 3.00 * 1.01


def test_budget_aware_spends_less_than_classifier(reports):
    assert reports["budget-aware"].cost_usd < reports["classifier"].cost_usd


def test_no_failed_requests_with_reliability_on(reports):
    for name in ("classifier", "cascade", "budget-aware"):
        assert reports[name].failed == 0, name


def test_ablation_each_layer_helps(requests_):
    none, retries, fallback, full = ev.ablation(requests_)
    assert none.failed > retries.failed > fallback.failed == 0
    assert fallback.quality > none.quality
    assert full.failed_calls < fallback.failed_calls
    assert full.breaker_opens > 0


def test_cascade_bar_trades_cost_for_quality(requests_):
    sweep = ev.cascade_sweep(requests_)
    costs = [r.cost_usd for r in sweep]
    escal = [r.escalations for r in sweep]
    assert costs == sorted(costs) and escal == sorted(escal)
    assert sweep[-1].quality > sweep[0].quality


def test_no_faults_means_no_failed_calls(requests_):
    r, _ = ev.run_policy("classifier", requests_, faults=m.FaultPlan.none())
    assert r.failed_calls == 0 and r.retries == 0 and r.fallbacks == 0


def test_json_and_tables(reports):
    rows = json.loads(ev.to_json(list(reports.values())))
    assert {"quality", "cost_usd", "p95_ms"} <= set(rows[0])
    table = ev.format_table(list(reports.values()), "t")
    assert "classifier" in table and "$/correct" in table


def test_run_policy_with_tiny_budget_rejects_everything(requests_):
    r, _ = ev.run_policy("classifier", requests_[:20], budget=Budget(daily_usd=0.0))
    assert r.rejected == 20 and r.cost_usd == 0
