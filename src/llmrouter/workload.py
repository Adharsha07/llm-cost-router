"""A fake but realistic stream of LLM requests.

Each request carries a prompt plus two hidden labels that only the evaluation
may look at: its true difficulty (a number from 0 to 1) and its gold answer.
The router never sees these; it has to guess difficulty from the prompt text,
the same way a real gateway would.

Most kinds of request are what they look like. Two kinds are traps on purpose:
``long_easy`` (a long pasted document with a yes/no question) and
``short_hard`` (a one-line proof). They show where a text-based difficulty
guess goes wrong.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_SEED = 18
DEFAULT_SIZE = 240
ARRIVAL_GAP_MS = 2_000  # one request every 2 seconds of simulated time


@dataclass(frozen=True)
class Request:
    id: str
    kind: str
    prompt: str
    arrival_ms: int
    # Hidden labels, used only by evaluate.py.
    true_difficulty: float
    gold: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


_REVIEWS = [
    "The battery lasts all day and the screen is lovely",
    "Arrived broken and support never answered",
    "Exactly what I ordered, fast shipping",
    "Stopped working after a week, very disappointed",
    "Great value, would buy again",
    "The strap snapped on the first wear",
]
_POSITIVE = {0, 2, 4}

_WORDS = [("apple", "manzana"), ("house", "casa"), ("water", "agua"),
          ("book", "libro"), ("friend", "amigo"), ("window", "ventana")]

_DATES = ["March 3, 2026", "July 19, 2025", "January 8, 2027", "October 30, 2026"]

_TABLES = [("orders", "order_id, customer_id, total, created_at"),
           ("employees", "emp_id, name, dept, salary"),
           ("tickets", "ticket_id, status, priority, opened_at")]

_TOPICS = ["vector databases", "idempotent data pipelines", "the CAP theorem",
           "gradient descent", "OAuth refresh tokens", "Snowflake micro-partitions"]

_PROOFS = ["Prove that the square root of 2 is irrational.",
           "Prove there are infinitely many primes.",
           "Prove that every tree with n nodes has n - 1 edges.",
           "Show that the halting problem is undecidable."]

_FILLER = (
    "Our customer wrote in about their account. They described the onboarding "
    "steps, the dashboard layout, the colours of the charts, a meeting they had "
    "with their team, the weather in their city, the export button and several "
    "minor typos on the settings page. They also listed the browsers they use. "
)


def _make(kind: str, rng: random.Random, i: int) -> tuple[str, float, str]:
    """Return (prompt, base difficulty, gold answer) for one request kind."""
    if kind == "sentiment":
        k = rng.randrange(len(_REVIEWS))
        gold = "positive" if k in _POSITIVE else "negative"
        return f"Is this review positive or negative? '{_REVIEWS[k]}'", 0.18, gold
    if kind == "translate":
        en, es = rng.choice(_WORDS)
        return f"Translate the word '{en}' into Spanish.", 0.15, es
    if kind == "extract_date":
        d = rng.choice(_DATES)
        return f"What date is mentioned here? 'The contract renews on {d}.'", 0.22, d
    if kind == "summarize":
        topic = rng.choice(_TOPICS)
        return (f"Summarize the following notes in three bullet points for a "
                f"manager. Notes: our team evaluated {topic}, compared two "
                f"vendors, ran a two week pilot, found the second vendor "
                f"cheaper but slower to support, and needs a decision by "
                f"Friday."), 0.48, f"summary:{topic}"
    if kind == "sql":
        table, cols = rng.choice(_TABLES)
        return (f"Write a SQL query on table {table} ({cols}) that returns the "
                f"top 5 rows by the third column for the last 30 days, "
                f"grouped and ordered correctly."), 0.55, f"sql:{table}"
    if kind == "explain":
        topic = rng.choice(_TOPICS)
        return (f"Explain {topic} to a new data analyst, with one concrete "
                f"example and one common mistake to avoid."), 0.50, f"explain:{topic}"
    if kind == "math_word":
        a, b, c = rng.randint(3, 9), rng.randint(12, 40), rng.randint(2, 6)
        gold = str((a * b - c * 7) * 2)
        return (f"A warehouse ships {a} pallets a day, each with {b} boxes. "
                f"Every day {c} batches of 7 boxes are returned. After "
                f"subtracting the returns, the boxes are counted again in a "
                f"second shift that doubles the total. Step by step, how many "
                f"boxes are counted per day? Show your reasoning."), 0.80, gold
    if kind == "debug":
        return ("This Python function should return the running average but "
                "drifts on long inputs. Find every bug and explain the fix:\n"
                "```\ndef running_avg(xs):\n    total = 0\n    for i, x in "
                "enumerate(xs):\n        total += x\n        yield total / i\n"
                "```"), 0.78, "off-by-one:i+1"
    if kind == "plan":
        n = rng.randint(4, 7)
        return (f"Schedule {n} interviews across 3 rooms so that no "
                f"interviewer has back-to-back slots, the senior panel is "
                f"before lunch, and remote candidates get the afternoon. "
                f"Explain the constraints you used and why the schedule is "
                f"valid."), 0.84, f"schedule:{n}"
    if kind == "long_easy":
        mention = rng.random() < 0.5
        tail = "They asked for a refund. " if mention else ""
        return (_FILLER * 3 + tail + "Reply with just yes or no: does the "
                "message mention a refund?"), 0.20, "yes" if mention else "no"
    if kind == "short_hard":
        return rng.choice(_PROOFS), 0.86, "proof"
    raise ValueError(f"unknown kind: {kind}")


# (kind, weight). Weights roughly match a real mix: lots of easy traffic,
# a fair amount of medium, a smaller share of hard requests.
KINDS: list[tuple[str, int]] = [
    ("sentiment", 14), ("translate", 10), ("extract_date", 10),
    ("summarize", 12), ("sql", 10), ("explain", 10),
    ("math_word", 7), ("debug", 6), ("plan", 6),
    ("long_easy", 8), ("short_hard", 7),
]


def generate(n: int = DEFAULT_SIZE, seed: int = DEFAULT_SEED) -> list[Request]:
    """Build ``n`` requests. Same ``n`` and ``seed`` always give the same list."""
    rng = random.Random(seed)
    kinds = [k for k, _ in KINDS]
    weights = [w for _, w in KINDS]
    out: list[Request] = []
    for i in range(n):
        kind = rng.choices(kinds, weights)[0]
        prompt, base, gold = _make(kind, rng, i)
        noise = rng.uniform(-0.05, 0.05)
        difficulty = round(min(0.98, max(0.02, base + noise)), 3)
        out.append(Request(
            id=f"r{i + 1:03d}", kind=kind, prompt=prompt,
            arrival_ms=i * ARRIVAL_GAP_MS, true_difficulty=difficulty, gold=gold,
        ))
    return out


def save(requests: list[Request], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.to_json() + "\n" for r in requests), encoding="utf-8")


def load(path: str | Path) -> list[Request]:
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    return [Request(**json.loads(line)) for line in rows if line.strip()]


def adhoc(prompt: str, difficulty: float) -> Request:
    """Wrap a prompt typed on the command line. Nobody knows its true answer."""
    return Request(id="adhoc", kind="adhoc", prompt=prompt, arrival_ms=0,
                   true_difficulty=difficulty, gold="")
