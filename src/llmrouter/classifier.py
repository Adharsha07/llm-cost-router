"""Guess how hard a request is from its text alone.

Real routers do this with a small, cheap model or a trained classifier. This
one is a transparent set of hand-written signals so you can read exactly why a
request got its label. It is right most of the time and wrong in two
predictable ways that the evaluation shows: long pasted text that asks an easy
question looks hard, and a short proof looks easy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EASY, MEDIUM, HARD = "easy", "medium", "hard"
LABELS = (EASY, MEDIUM, HARD)

# Words that usually mean several reasoning steps.
_HARD_WORDS = re.compile(
    r"\b(step by step|reasoning|prove|bug|debug|fix|constraints?|schedule|"
    r"optimi[sz]e|derive|why the)\b", re.I)
# Words that usually mean writing a paragraph or a query.
_MEDIUM_WORDS = re.compile(
    r"\b(summari[sz]e|explain|write|sql|query|draft|compare|example)\b", re.I)
# Words that usually mean a one-word or one-line answer.
_EASY_WORDS = re.compile(
    r"\b(translate|positive or negative|yes or no|what date|which day|spell)\b", re.I)


@dataclass(frozen=True)
class Guess:
    label: str
    score: float  # 0 = clearly easy, 1 = clearly hard
    signals: list[str] = field(default_factory=list)


def classify(prompt: str) -> Guess:
    """Return a difficulty label, a 0-1 score and the signals that fired."""
    score = 0.3
    signals: list[str] = []

    words = len(prompt.split())
    if words > 120:
        score += 0.35
        signals.append(f"long prompt ({words} words)")
    elif words > 40:
        score += 0.15
        signals.append(f"medium-length prompt ({words} words)")

    if "```" in prompt:
        score += 0.25
        signals.append("contains a code block")

    hard_hits = {m.group(0).lower() for m in _HARD_WORDS.finditer(prompt)}
    if hard_hits:
        score += min(0.4, 0.15 * len(hard_hits))
        signals.append("hard words: " + ", ".join(sorted(hard_hits)))

    medium_hits = {m.group(0).lower() for m in _MEDIUM_WORDS.finditer(prompt)}
    if medium_hits:
        score += 0.12
        signals.append("medium words: " + ", ".join(sorted(medium_hits)))

    easy_hits = {m.group(0).lower() for m in _EASY_WORDS.finditer(prompt)}
    if easy_hits:
        score -= 0.25
        signals.append("easy words: " + ", ".join(sorted(easy_hits)))

    numbers = len(re.findall(r"\d+", prompt))
    if numbers >= 3:
        score += 0.1
        signals.append(f"{numbers} numbers")

    score = round(min(1.0, max(0.0, score)), 3)
    if score < 0.4:
        label = EASY
    elif score < 0.7:
        label = MEDIUM
    else:
        label = HARD
    return Guess(label=label, score=score, signals=signals)


def true_label(difficulty: float) -> str:
    """Bucket a hidden true difficulty the same way, for scoring the classifier."""
    if difficulty < 0.4:
        return EASY
    if difficulty < 0.7:
        return MEDIUM
    return HARD
