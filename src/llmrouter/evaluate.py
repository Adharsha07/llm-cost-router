"""Measure quality vs cost vs latency for each routing policy.

Every policy sees the same 240 requests and the same faults (rate limits,
slow spikes, and a 2-minute outage of the medium tier), so the numbers can be
compared directly. Quality is the share of requests answered correctly;
failed and rejected requests count as wrong.

Two extra views:

* an *oracle*: for each request, the cheapest tier that would have got it
  right. No real router can know this; it shows the best possible tradeoff.
* a *reliability ablation*: the classifier policy with retries, fallback and
  the circuit breaker switched off one by one, to show what each one buys.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field

from . import models as m
from .budget import Budget
from .classifier import LABELS, classify, true_label
from .detrand import unit
from .logs import EventLog
from .policies import PolicyFn, make_cascade
from .reliability import NO_RETRY, RetryPolicy
from .router import Outcome, Router, RouterConfig
from .workload import Request


@dataclass
class Report:
    name: str
    n: int
    correct: int
    quality: float
    cost_usd: float
    cost_per_correct: float
    wasted_usd: float
    p50_ms: int
    p95_ms: int
    mean_ms: int
    failed: int
    rejected: int
    retries: int
    fallbacks: int
    escalations: int
    failed_calls: int
    breaker_opens: int
    by_model: dict[str, int] = field(default_factory=dict)
    quality_by_label: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def percentile(values: list[int], pct: float) -> int:
    """Nearest-rank percentile: the value below which ``pct``% of values fall."""
    if not values:
        return 0
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * pct // 100))  # ceiling without math.ceil
    return int(ordered[int(rank) - 1])


def summarize(name: str, requests: list[Request], outcomes: list[Outcome],
              breaker_opens: int = 0) -> Report:
    n = len(outcomes)
    correct = sum(1 for o in outcomes if o.status == "ok" and o.correct)
    cost = sum(o.cost for o in outcomes)
    lat = [o.latency_ms for o in outcomes]
    by_label: dict[str, list[bool]] = {label: [] for label in LABELS}
    for r, o in zip(requests, outcomes):
        by_label[true_label(r.true_difficulty)].append(o.status == "ok" and o.correct)
    return Report(
        name=name, n=n, correct=correct,
        quality=round(correct / n, 4) if n else 0.0,
        cost_usd=round(cost, 4),
        cost_per_correct=round(cost / correct, 5) if correct else float("inf"),
        wasted_usd=round(sum(o.wasted_cost for o in outcomes), 4),
        p50_ms=percentile(lat, 50), p95_ms=percentile(lat, 95),
        mean_ms=int(sum(lat) / n) if n else 0,
        failed=sum(o.status == "failed" for o in outcomes),
        rejected=sum(o.status == "rejected" for o in outcomes),
        retries=sum(o.retries for o in outcomes),
        fallbacks=sum(o.fallbacks for o in outcomes),
        escalations=sum(o.escalations for o in outcomes),
        failed_calls=sum(o.failed_calls for o in outcomes),
        breaker_opens=breaker_opens,
        by_model=dict(sorted(Counter(o.model or o.status for o in outcomes).items())),
        quality_by_label={k: round(sum(v) / len(v), 3) if v else 0.0 for k, v in by_label.items()},
    )


def run_policy(policy: str | PolicyFn, requests: list[Request], *, faults: m.FaultPlan | None = None,
               budget: Budget | None = None, config: RouterConfig | None = None,
               log: EventLog | None = None, name: str | None = None) -> tuple[Report, list[Outcome]]:
    router = Router(policy, budget=budget if budget is not None else Budget(),
                    faults=faults, config=config, log=log)
    outcomes = [router.handle(r) for r in requests]
    opens = sum(b.times_opened for b in router.breakers.values())
    label = name or (policy if isinstance(policy, str) else "custom")
    return summarize(label, requests, outcomes, opens), outcomes


def oracle(requests: list[Request]) -> Report:
    """Cheapest tier that would answer correctly, with no faults. Not achievable."""
    outcomes = []
    for r in requests:
        chosen = None
        for tier in m.TIER_ORDER:
            spec = m.TIERS[tier]
            if unit("answer", r.id, tier) < m.p_correct(spec.capability, r.true_difficulty):
                chosen = tier
                break
        tier = chosen or "large"
        model = m.FakeModel(m.TIERS[tier], m.FaultPlan.none())
        resp = model.call(r.id, r.prompt, r.true_difficulty, r.gold, 0, 1)
        outcomes.append(Outcome(r.id, "ok", true_label(r.true_difficulty), tier, resp.text,
                                resp.correct, resp.confidence, resp.cost, 0.0, resp.latency_ms, 1))
    return summarize("oracle (not achievable)", requests, outcomes)


POLICY_ORDER = ["always-small", "always-large", "classifier", "cascade", "budget-aware"]


def compare(requests: list[Request], *, faults: m.FaultPlan | None = None,
            daily_usd: float = 3.00, with_oracle: bool = True) -> list[Report]:
    reports = [run_policy(p, requests, faults=faults, budget=Budget(daily_usd=daily_usd))[0]
               for p in POLICY_ORDER]
    # The same "always large" policy with no daily cap, to show what full
    # quality would cost if money were no object.
    reports.insert(2, run_policy("always-large", requests, faults=faults,
                                 budget=Budget(daily_usd=1e9, per_request_usd=1e9),
                                 name="always-large (no daily budget)")[0])
    if with_oracle:
        reports.append(oracle(requests))
    return reports


ABLATIONS: list[tuple[str, RouterConfig]] = [
    ("no retry, no fallback, no breaker",
     RouterConfig(retry=NO_RETRY, use_fallback=False, use_breaker=False)),
    ("retries only", RouterConfig(retry=RetryPolicy(), use_fallback=False, use_breaker=False)),
    ("retries + fallback", RouterConfig(retry=RetryPolicy(), use_fallback=True, use_breaker=False)),
    ("retries + fallback + breaker", RouterConfig()),
]


def ablation(requests: list[Request], *, faults: m.FaultPlan | None = None,
             policy: str = "classifier") -> list[Report]:
    return [run_policy(policy, requests, faults=faults, config=cfg, name=label,
                       budget=Budget(daily_usd=100.0))[0]
            for label, cfg in ABLATIONS]


SWEEP_BARS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)


def cascade_sweep(requests: list[Request], *, faults: m.FaultPlan | None = None,
                  bars: tuple[float, ...] = SWEEP_BARS) -> list[Report]:
    """The cascade's one knob: how unsure an answer must be to move up a tier.
    A higher bar escalates more often: better quality, more cost and wait."""
    return [run_policy(make_cascade(bar), requests, faults=faults,
                       budget=Budget(daily_usd=100.0), name=f"cascade, bar {bar}")[0]
            for bar in bars]


def classifier_accuracy(requests: list[Request]) -> tuple[float, dict[str, dict[str, int]]]:
    """Share of requests whose guessed label matches the true one, plus a
    confusion table: true label -> guessed label -> count."""
    table: dict[str, dict[str, int]] = {t: {g: 0 for g in LABELS} for t in LABELS}
    hits = 0
    for r in requests:
        t, g = true_label(r.true_difficulty), classify(r.prompt).label
        table[t][g] += 1
        hits += t == g
    return round(hits / len(requests), 4), table


def format_table(reports: list[Report], title: str) -> str:
    head = (f"{'policy':<34}{'quality':>8}{'cost $':>9}{'$/correct':>11}"
            f"{'p50 s':>7}{'p95 s':>7}{'mean s':>7}{'failed':>7}{'bad calls':>10}{'fallbk':>7}{'escal':>6}")
    lines = [title, head, "-" * len(head)]
    for r in reports:
        lines.append(
            f"{r.name:<34}{r.quality:>8.1%}{r.cost_usd:>9.3f}{r.cost_per_correct:>11.5f}"
            f"{r.p50_ms / 1000:>7.1f}{r.p95_ms / 1000:>7.1f}{r.mean_ms / 1000:>7.2f}"
            f"{r.failed + r.rejected:>7}{r.failed_calls:>10}{r.fallbacks:>7}{r.escalations:>6}")
    return "\n".join(lines)


def format_confusion(acc: float, table: dict[str, dict[str, int]]) -> str:
    lines = [f"Difficulty classifier: {acc:.1%} of labels match the hidden truth",
             f"{'true / guessed':<16}" + "".join(f"{g:>8}" for g in LABELS)]
    for t in LABELS:
        lines.append(f"{t:<16}" + "".join(f"{table[t][g]:>8}" for g in LABELS))
    return "\n".join(lines)


def to_json(reports: list[Report]) -> str:
    return json.dumps([r.as_dict() for r in reports], indent=2, sort_keys=True)
