"""Spending limits: one cap per request and one budget per day.

Before a call, the router *estimates* the cost from the prompt length and the
expected answer length. If the estimate breaks the per-request cap or would
push the day over budget, that tier is skipped. After the call the *actual*
cost is recorded. This "check before, record after" pattern is how API
gateways keep a runaway loop from spending a month's budget in an hour.
"""

from __future__ import annotations

from dataclasses import dataclass

from .classifier import EASY, HARD, MEDIUM
from .models import SYSTEM_PROMPT_TOKENS, ModelSpec, count_tokens

# Expected answer length per guessed difficulty (tokens). Deliberately a bit
# pessimistic, so estimates err on the side of "too expensive".
EXPECTED_OUT = {EASY: 60, MEDIUM: 300, HARD: 750}


def estimate_cost(spec: ModelSpec, prompt: str, label: str) -> float:
    tokens_in = SYSTEM_PROMPT_TOKENS + count_tokens(prompt)
    return spec.cost(tokens_in, EXPECTED_OUT[label])


@dataclass
class Budget:
    per_request_usd: float = 0.08
    daily_usd: float = 3.00
    soft_limit: float = 0.8  # share of the daily budget where policies start saving
    spent_usd: float = 0.0

    def allows(self, estimate: float) -> tuple[bool, str]:
        if estimate > self.per_request_usd:
            return False, f"estimate ${estimate:.4f} is over the ${self.per_request_usd:.2f} per-request cap"
        if self.spent_usd + estimate > self.daily_usd:
            return False, (f"estimate ${estimate:.4f} would take today's spend past "
                           f"${self.daily_usd:.2f} (spent ${self.spent_usd:.4f})")
        return True, "ok"

    def record(self, actual: float) -> None:
        self.spent_usd += actual

    @property
    def under_pressure(self) -> bool:
        return self.spent_usd >= self.soft_limit * self.daily_usd

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.daily_usd - self.spent_usd)
