"""Routing policies: given a request, which models do we try, in what order?

A policy returns a ``Plan``: an ordered list of tiers (the first is the main
choice, the rest are fallbacks if it fails) and, optionally, a confidence bar.
With a bar set, the router also moves to the next tier when the answer comes
back unsure, not only when the call fails. That's a *cascade*.

Policies:

* ``always-small``  cheapest model for everything (fallback: medium)
* ``always-large``  strongest model for everything (fallback: medium)
* ``classifier``    guess difficulty, pick the matching tier
* ``cascade``       start small, move up when the answer looks unsure
* ``budget-aware``  like ``classifier``, but steps down a tier once 80% of
                    the day's budget is spent
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .budget import Budget
from .classifier import EASY, HARD, MEDIUM, Guess


@dataclass(frozen=True)
class Plan:
    chain: tuple[str, ...]
    escalate_below: float | None
    reason: str


PolicyFn = Callable[[Guess, Budget], Plan]

# Main tier first, then where to go if it fails. Hard requests fall back to a
# weaker model rather than failing outright: a decent answer beats an error.
_BY_LABEL = {
    EASY: ("small", "medium"),
    MEDIUM: ("medium", "large", "small"),
    HARD: ("large", "medium"),
}
_STEP_DOWN = {HARD: MEDIUM, MEDIUM: EASY, EASY: EASY}

CASCADE_BAR = 0.7


def always_small(guess: Guess, budget: Budget) -> Plan:
    return Plan(("small", "medium"), None, "always small")


def always_large(guess: Guess, budget: Budget) -> Plan:
    return Plan(("large", "medium"), None, "always large")


def by_classifier(guess: Guess, budget: Budget) -> Plan:
    return Plan(_BY_LABEL[guess.label], None, f"classified {guess.label} (score {guess.score})")


def make_cascade(bar: float = CASCADE_BAR) -> PolicyFn:
    """Build a cascade policy that moves up a tier when confidence < ``bar``."""

    def cascade(guess: Guess, budget: Budget) -> Plan:
        # Skip the small model when the request is clearly hard: it would
        # almost certainly be wrong, and we'd pay for it and wait anyway.
        if guess.label == HARD:
            return Plan(("medium", "large"), bar, "cascade from medium (classified hard)")
        return Plan(("small", "medium", "large"), bar, "cascade from small")

    return cascade


cascade = make_cascade()


def budget_aware(guess: Guess, budget: Budget) -> Plan:
    if budget.under_pressure:
        label = _STEP_DOWN[guess.label]
        return Plan(_BY_LABEL[label], None,
                    f"classified {guess.label}, routed as {label} to save budget "
                    f"(${budget.spent_usd:.2f} of ${budget.daily_usd:.2f} spent)")
    return by_classifier(guess, budget)


POLICIES: dict[str, PolicyFn] = {
    "always-small": always_small,
    "always-large": always_large,
    "classifier": by_classifier,
    "cascade": cascade,
    "budget-aware": budget_aware,
}
