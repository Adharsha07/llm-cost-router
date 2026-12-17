"""Command line: ``llmrouter gen | models | route | eval | explain``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import evaluate as ev
from . import logs
from . import models as m
from .budget import Budget
from .classifier import classify
from .logs import EventLog
from .policies import POLICIES
from .router import Router
from .workload import DEFAULT_SEED, DEFAULT_SIZE, adhoc, generate, load, save

DEFAULT_DATA = Path("data/workload.jsonl")


def _requests(path: str | None):
    if path:
        return load(path)
    if DEFAULT_DATA.exists():
        return load(DEFAULT_DATA)
    return generate()


def _faults(args) -> m.FaultPlan:
    return m.FaultPlan.none() if args.no_faults else m.FaultPlan()


def cmd_gen(args) -> int:
    reqs = generate(args.n, args.seed)
    save(reqs, args.out)
    print(f"wrote {len(reqs)} requests to {args.out}")
    return 0


def cmd_models(args) -> int:
    print(f"{'tier':<8}{'$ / 1M in':>11}{'$ / 1M out':>12}{'timeout s':>11}{'capability':>12}")
    for name in m.TIER_ORDER:
        s = m.TIERS[name]
        print(f"{name:<8}{s.price_in:>11.2f}{s.price_out:>12.2f}{s.timeout_ms / 1000:>11.0f}{s.capability:>12.2f}")
    print("Prices and speeds are made up, in a realistic ratio. No real model is called.")
    return 0


def cmd_route(args) -> int:
    guess = classify(args.prompt)
    log = EventLog()
    router = Router(args.policy, faults=_faults(args), log=log)
    out = router.handle(adhoc(args.prompt, guess.score))
    if args.json:
        for e in log.events:
            print(json.dumps(e, sort_keys=True))
    else:
        print(logs.explain(log.events))
        print(f"\nresult: {out.status} via {out.model or '-'}, "
              f"${out.cost:.5f}, {out.latency_ms / 1000:.2f} s")
    return 0 if out.status == "ok" else 1


def cmd_eval(args) -> int:
    reqs = _requests(args.data)
    faults = _faults(args)

    if args.policy:
        if args.log:
            Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        sink = open(args.log, "w", encoding="utf-8") if args.log else None
        try:
            report, _ = ev.run_policy(args.policy, reqs, faults=faults,
                                      budget=Budget(daily_usd=args.daily_budget),
                                      log=EventLog(sink))
        finally:
            if sink:
                sink.close()
        if args.json:
            print(ev.to_json([report]))
        else:
            print(ev.format_table([report], f"Policy {args.policy} on {len(reqs)} requests"))
            print(f"answered by: {report.by_model}")
            print(f"quality by true difficulty: {report.quality_by_label}")
            if args.log:
                print(f"decision log: {args.log}")
        problems = []
        if args.min_quality is not None and report.quality < args.min_quality:
            problems.append(f"quality {report.quality:.1%} is below {args.min_quality:.1%}")
        if args.max_cost is not None and report.cost_usd > args.max_cost:
            problems.append(f"cost ${report.cost_usd:.3f} is above ${args.max_cost:.3f}")
        if args.max_failed is not None and report.failed + report.rejected > args.max_failed:
            problems.append(f"{report.failed + report.rejected} requests failed or were rejected")
        for p in problems:
            print(f"GATE FAILED: {p}", file=sys.stderr)
        return 1 if problems else 0

    reports = ev.compare(reqs, faults=faults, daily_usd=args.daily_budget)
    ablation = ev.ablation(reqs, faults=faults)
    sweep = ev.cascade_sweep(reqs, faults=faults)
    acc, table = ev.classifier_accuracy(reqs)
    if args.json:
        print(json.dumps({
            "policies": [r.as_dict() for r in reports],
            "ablation": [r.as_dict() for r in ablation],
            "cascade_sweep": [r.as_dict() for r in sweep],
            "classifier_accuracy": acc, "confusion": table,
        }, indent=2, sort_keys=True))
        return 0
    print(ev.format_table(reports, f"Routing policies on {len(reqs)} requests, "
                                   f"daily budget ${args.daily_budget:.2f}, "
                                   f"faults {'off' if args.no_faults else 'on'}"))
    print()
    print(ev.format_table(ablation, "Reliability ablation (classifier policy)"))
    print()
    print(ev.format_table(sweep, "Cascade confidence bar sweep"))
    print()
    print(ev.format_confusion(acc, table))
    return 0


def cmd_explain(args) -> int:
    events = [e for e in logs.read(args.log) if e["request_id"] == args.request]
    if not events:
        print(f"no events for {args.request} in {args.log}", file=sys.stderr)
        return 1
    print(logs.explain(events))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmrouter",
                                description="Offline LLM request router with budgets and fallbacks.")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="write the request workload to a JSONL file")
    g.add_argument("--n", type=int, default=DEFAULT_SIZE)
    g.add_argument("--seed", type=int, default=DEFAULT_SEED)
    g.add_argument("--out", default=str(DEFAULT_DATA))
    g.set_defaults(func=cmd_gen)

    md = sub.add_parser("models", help="show the three fake model tiers")
    md.set_defaults(func=cmd_models)

    r = sub.add_parser("route", help="route one prompt and print every decision")
    r.add_argument("prompt")
    r.add_argument("--policy", choices=sorted(POLICIES), default="classifier")
    r.add_argument("--no-faults", action="store_true")
    r.add_argument("--json", action="store_true", help="print raw JSON log lines")
    r.set_defaults(func=cmd_route)

    e = sub.add_parser("eval", help="compare policies, or gate one policy")
    e.add_argument("--policy", choices=sorted(POLICIES))
    e.add_argument("--data", help="JSONL workload (default: data/workload.jsonl)")
    e.add_argument("--daily-budget", type=float, default=3.00)
    e.add_argument("--no-faults", action="store_true")
    e.add_argument("--json", action="store_true")
    e.add_argument("--log", help="write the JSON decision log here (with --policy)")
    e.add_argument("--min-quality", type=float)
    e.add_argument("--max-cost", type=float)
    e.add_argument("--max-failed", type=int)
    e.set_defaults(func=cmd_eval)

    x = sub.add_parser("explain", help="replay one request's decisions from a log")
    x.add_argument("log")
    x.add_argument("--request", required=True)
    x.set_defaults(func=cmd_explain)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
