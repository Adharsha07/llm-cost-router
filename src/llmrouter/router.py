"""The router: one request in, one answer (or a clear failure) out.

For each request it:

1. guesses the difficulty (``classifier.classify``)
2. asks the policy for a plan: which tiers, in what order
3. for each tier in the plan:
   a. skips it if the cost estimate breaks a budget
   b. skips it if that tier's circuit breaker is open
   c. calls it, retrying failures with backoff
   d. if the call fails for good, falls back to the next tier
   e. in a cascade, moves up a tier when the answer comes back unsure
4. logs every one of those decisions as a JSON event

The request ends as ``ok``, ``failed`` (every tier errored, or the deadline
passed) or ``rejected`` (every tier was too expensive).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import models as m
from .budget import Budget, estimate_cost
from .classifier import classify
from .clock import SimClock
from .logs import EventLog
from .policies import POLICIES, Plan, PolicyFn
from .reliability import CircuitBreaker, NoBreaker, RetryPolicy, OPEN
from .workload import Request

# Time a failed call takes before we hear back, by error type.
_FAIL_MS = {"rate_limited": 60, "server_error": 120, "bad_request": 40}


@dataclass
class Outcome:
    request_id: str
    status: str                  # ok | failed | rejected
    label: str                   # guessed difficulty
    model: str | None = None
    text: str = ""
    correct: bool = False        # hidden label, filled from the fake model
    confidence: float | None = None
    cost: float = 0.0            # everything this request spent
    wasted_cost: float = 0.0     # spend on timed-out calls and discarded answers
    latency_ms: int = 0
    attempts: int = 0
    retries: int = 0
    failed_calls: int = 0
    fallbacks: int = 0
    escalations: int = 0
    reason: str = ""


@dataclass
class RouterConfig:
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    use_breaker: bool = True
    use_fallback: bool = True
    deadline_ms: int = 45_000
    breaker_threshold: int = 4
    breaker_cooldown_ms: int = 30_000


class Router:
    def __init__(self, policy: str | PolicyFn = "classifier", *,
                 budget: Budget | None = None,
                 faults: m.FaultPlan | None = None,
                 config: RouterConfig | None = None,
                 log: EventLog | None = None):
        self.policy: PolicyFn = POLICIES[policy] if isinstance(policy, str) else policy
        self.budget = budget if budget is not None else Budget()
        self.models = m.build_models(faults)
        self.config = config if config is not None else RouterConfig()
        self.log = log if log is not None else EventLog()
        breaker_cls = CircuitBreaker if self.config.use_breaker else NoBreaker
        self.breakers = {
            name: breaker_cls(name, self.config.breaker_threshold, self.config.breaker_cooldown_ms)
            for name in m.TIERS
        }

    # ------------------------------------------------------------------ #
    def handle(self, req: Request) -> Outcome:
        clock = SimClock(req.arrival_ms)
        guess = classify(req.prompt)
        self.log.emit("classified", req.id, clock.now_ms, label=guess.label,
                      score=guess.score, signals=guess.signals)
        plan: Plan = self.policy(guess, self.budget)
        chain = plan.chain if self.config.use_fallback else plan.chain[:1]
        self.log.emit("planned", req.id, clock.now_ms, chain=list(chain),
                      escalate_below=plan.escalate_below, reason=plan.reason)

        out = Outcome(request_id=req.id, status="failed", label=guess.label)
        held: m.Response | None = None  # an unsure answer kept in case nothing better comes
        budget_skips = 0
        tried_any = False

        for i, tier in enumerate(chain):
            spec = m.TIERS[tier]
            has_next = i + 1 < len(chain)

            estimate = estimate_cost(spec, req.prompt, guess.label)
            ok, why = self.budget.allows(estimate)
            if not ok:
                budget_skips += 1
                self.log.emit("budget_skip", req.id, clock.now_ms, model=tier,
                              estimate_usd=round(estimate, 6), reason=why)
                continue

            if not self.breakers[tier].allow(clock.now_ms):
                self.log.emit("breaker_skip", req.id, clock.now_ms, model=tier,
                              reason="circuit open, not calling")
                if has_next:
                    out.fallbacks += 1
                continue

            tried_any = True
            resp = self._call_with_retries(req, tier, clock, out, estimate)
            if resp is None:
                if clock.now_ms - req.arrival_ms >= self.config.deadline_ms:
                    out.reason = "deadline passed"
                    break
                if has_next:
                    out.fallbacks += 1
                    self.log.emit("fallback", req.id, clock.now_ms, from_model=tier,
                                  to_model=chain[i + 1], reason="call failed (retries used up or circuit opened)")
                continue

            unsure = plan.escalate_below is not None and resp.confidence < plan.escalate_below
            if unsure and has_next:
                out.escalations += 1
                if held is not None:
                    out.wasted_cost += held.cost
                held = resp
                self.log.emit("escalate", req.id, clock.now_ms, from_model=tier,
                              to_model=chain[i + 1], confidence=resp.confidence,
                              bar=plan.escalate_below)
                continue

            if held is not None:
                out.wasted_cost += held.cost
            held = None
            self._finish(out, resp, clock, req)
            return out

        if held is not None:  # nothing better came back; use the unsure answer
            self._finish(out, held, clock, req, note="kept an unsure answer, later tiers failed")
            return out

        out.latency_ms = clock.now_ms - req.arrival_ms
        if not tried_any and budget_skips:
            out.status = "rejected"
            out.reason = "every tier was over budget"
            self.log.emit("rejected", req.id, clock.now_ms, reason=out.reason)
        else:
            out.status = "failed"
            out.reason = out.reason or "every tier failed"
            self.log.emit("failed", req.id, clock.now_ms, reason=out.reason,
                          cost_usd=round(out.cost, 6), latency_ms=out.latency_ms)
        return out

    # ------------------------------------------------------------------ #
    def _call_with_retries(self, req: Request, tier: str, clock: SimClock,
                           out: Outcome, estimate: float) -> m.Response | None:
        model = self.models[tier]
        breaker = self.breakers[tier]
        retry = self.config.retry
        for attempt in range(1, retry.max_attempts + 1):
            if clock.now_ms - req.arrival_ms >= self.config.deadline_ms:
                return None
            if attempt > 1:
                # A timed-out attempt already cost money, so check again.
                ok, why = self.budget.allows(estimate)
                if not ok:
                    self.log.emit("budget_skip", req.id, clock.now_ms, model=tier,
                                  estimate_usd=round(estimate, 6), reason="retry: " + why)
                    return None
            out.attempts += 1
            self.log.emit("attempt", req.id, clock.now_ms, model=tier, attempt=attempt)
            try:
                resp = model.call(req.id, req.prompt, req.true_difficulty, req.gold,
                                  clock.now_ms, attempt)
            except m.ModelError as err:
                out.failed_calls += 1
                if isinstance(err, m.CallTimeout):
                    clock.advance(model.spec.timeout_ms)
                    wasted = model.spec.cost(getattr(err, "tokens_in", 0), 0)
                    out.cost += wasted
                    out.wasted_cost += wasted
                    self.budget.record(wasted)
                else:
                    clock.advance(_FAIL_MS.get(err.kind, 100))
                self.log.emit("call_failed", req.id, clock.now_ms, model=tier,
                              attempt=attempt, error=err.kind, message=str(err))
                if breaker.on_failure(clock.now_ms):
                    self.log.emit("breaker_opened", req.id, clock.now_ms, model=tier,
                                  cooldown_ms=breaker.cooldown_ms)
                last = attempt == retry.max_attempts
                if not err.retryable or last or breaker.state == OPEN:
                    return None
                wait = retry.backoff_ms(attempt, f"{req.id}:{tier}")
                out.retries += 1
                self.log.emit("retry_wait", req.id, clock.now_ms, model=tier,
                              attempt=attempt, wait_ms=wait)
                clock.sleep(wait)
                continue

            clock.advance(resp.latency_ms)
            breaker.on_success()
            out.cost += resp.cost
            self.budget.record(resp.cost)
            self.log.emit("call_ok", req.id, clock.now_ms, model=tier, attempt=attempt,
                          latency_ms=resp.latency_ms, tokens_in=resp.tokens_in,
                          tokens_out=resp.tokens_out, cost_usd=round(resp.cost, 6),
                          confidence=resp.confidence)
            return resp
        return None

    def _finish(self, out: Outcome, resp: m.Response, clock: SimClock, req: Request,
                note: str = "") -> None:
        out.status = "ok"
        out.model = resp.model
        out.text = resp.text
        out.correct = resp.correct
        out.confidence = resp.confidence
        out.latency_ms = clock.now_ms - req.arrival_ms
        out.reason = note
        self.log.emit("completed", req.id, clock.now_ms, model=resp.model,
                      confidence=resp.confidence, cost_usd=round(out.cost, 6),
                      latency_ms=out.latency_ms, attempts=out.attempts,
                      fallbacks=out.fallbacks, escalations=out.escalations)
