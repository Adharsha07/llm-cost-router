"""Three fake LLM tiers that behave like real hosted models, offline.

Each fake model has a price per million tokens, a speed, a timeout and a
"capability". Whether it answers a request correctly depends on how hard the
request really is compared with that capability, and is decided by
``detrand.unit`` so the result is the same every run.

Faults are injected the same way: short rate-limit errors, slow responses
that blow past the timeout, and a planned outage window for one tier. That's
what the retry, fallback and circuit breaker code in ``reliability.py`` and
``router.py`` is there to survive.

Prices and speeds are made up but in a realistic ratio: the strong tier costs
about 30x the cheap tier and is several times slower.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .detrand import unit

SYSTEM_PROMPT_TOKENS = 120


class ModelError(Exception):
    """Base class for a failed model call."""

    retryable = True
    kind = "error"


class RateLimited(ModelError):
    kind = "rate_limited"  # HTTP 429


class ServerError(ModelError):
    kind = "server_error"  # HTTP 5xx, including a full outage


class CallTimeout(ModelError):
    kind = "timeout"  # gave up waiting


class BadRequest(ModelError):
    retryable = False  # HTTP 400: trying again won't help
    kind = "bad_request"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    price_in: float      # USD per 1M input tokens
    price_out: float     # USD per 1M output tokens
    base_ms: int         # time to first token
    ms_per_token: float  # time per output token
    timeout_ms: int
    capability: float    # 0-1, higher answers harder requests
    max_input_tokens: int

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return tokens_in * self.price_in / 1e6 + tokens_out * self.price_out / 1e6


# Tier order matters: cheapest first.
TIERS: dict[str, ModelSpec] = {
    "small": ModelSpec("small", 0.50, 1.50, 200, 4.0, 6_000, 0.48, 8_000),
    "medium": ModelSpec("medium", 3.00, 15.00, 400, 9.0, 12_000, 0.70, 32_000),
    "large": ModelSpec("large", 15.00, 75.00, 800, 14.0, 20_000, 0.94, 128_000),
}
TIER_ORDER = ["small", "medium", "large"]


@dataclass(frozen=True)
class FaultPlan:
    """What goes wrong, and when. All rates are per call attempt."""

    rate_limit: dict[str, float] = field(default_factory=lambda: {
        "small": 0.05, "medium": 0.03, "large": 0.02})
    slow_spike: dict[str, float] = field(default_factory=lambda: {
        "small": 0.01, "medium": 0.02, "large": 0.05})
    # (tier, start_ms, end_ms): every call to that tier in this window fails.
    outages: tuple[tuple[str, int, int], ...] = (("medium", 150_000, 270_000),)
    seed: int = 18

    @staticmethod
    def none() -> "FaultPlan":
        return FaultPlan(rate_limit={}, slow_spike={}, outages=())


@dataclass(frozen=True)
class Response:
    model: str
    text: str
    correct: bool        # hidden: only evaluate.py may read this
    confidence: float    # the model's own guess at how sure it is
    tokens_in: int
    tokens_out: int
    latency_ms: int
    cost: float


def count_tokens(text: str) -> int:
    """Rough token count: about 4 characters per token, as for English text."""
    return max(1, math.ceil(len(text) / 4))


def output_tokens(difficulty: float) -> int:
    """Harder requests get longer answers."""
    return int(20 + 700 * difficulty ** 2)


def p_correct(capability: float, difficulty: float) -> float:
    """Chance of a right answer. 50% when capability equals difficulty."""
    return 1 / (1 + math.exp(-12 * (capability - difficulty)))


class FakeModel:
    """Stand-in for an API client. ``call`` returns a Response or raises."""

    def __init__(self, spec: ModelSpec, faults: FaultPlan | None = None):
        self.spec = spec
        self.faults = faults if faults is not None else FaultPlan()

    def latency(self, request_id: str, attempt: int, difficulty: float) -> int:
        out = output_tokens(difficulty)
        jitter = 0.8 + 0.4 * unit(self.faults.seed, "jitter", request_id, self.spec.name, attempt)
        ms = (self.spec.base_ms + self.spec.ms_per_token * out) * jitter
        spike = self.faults.slow_spike.get(self.spec.name, 0.0)
        if unit(self.faults.seed, "spike", request_id, self.spec.name, attempt) < spike:
            ms *= 4  # a stuck request
        return int(ms)

    def in_outage(self, now_ms: int) -> bool:
        return any(t == self.spec.name and s <= now_ms < e for t, s, e in self.faults.outages)

    def call(self, request_id: str, prompt: str, difficulty: float, gold: str,
             now_ms: int, attempt: int) -> Response:
        name = self.spec.name
        tokens_in = SYSTEM_PROMPT_TOKENS + count_tokens(prompt)
        if tokens_in > self.spec.max_input_tokens:
            raise BadRequest(f"{name}: prompt too long ({tokens_in} tokens)")
        if self.in_outage(now_ms):
            raise ServerError(f"{name}: 503 service unavailable")
        if unit(self.faults.seed, "429", request_id, name, attempt) < self.faults.rate_limit.get(name, 0.0):
            raise RateLimited(f"{name}: 429 too many requests")

        latency = self.latency(request_id, attempt, difficulty)
        if latency > self.spec.timeout_ms:
            err = CallTimeout(f"{name}: no response after {self.spec.timeout_ms} ms")
            err.tokens_in = tokens_in  # the provider still read the prompt
            raise err

        tokens_out = output_tokens(difficulty)
        correct = unit("answer", request_id, name) < p_correct(self.spec.capability, difficulty)
        u = unit("confidence", request_id, name)
        # Right answers tend to come with high confidence, wrong ones lower,
        # with overlap, just like real model self-reports.
        confidence = 0.55 + 0.45 * u if correct else 0.25 + 0.5 * u
        text = gold if correct else f"wrong:{name}:{request_id}"
        return Response(
            model=name, text=text, correct=correct, confidence=round(confidence, 3),
            tokens_in=tokens_in, tokens_out=tokens_out, latency_ms=latency,
            cost=self.spec.cost(tokens_in, tokens_out),
        )


def build_models(faults: FaultPlan | None = None) -> dict[str, FakeModel]:
    return {name: FakeModel(spec, faults) for name, spec in TIERS.items()}
