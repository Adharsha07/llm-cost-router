# llm-cost-router

**Send each LLM request to the cheapest model that can handle it, stay inside a budget, and keep answering when a model goes down.**

A small, offline Python project that sits between an app and three model tiers (small, medium, large). It guesses how hard each request is, picks a tier, checks the cost against a per-request cap and a daily budget, retries failures with backoff, falls back to another tier, stops calling a broken tier with a circuit breaker, and writes every decision as a JSON log line. An eval runs 240 requests through five routing policies and reports quality, cost and latency side by side.

No API key, no installs beyond the Python standard library. The three models are deterministic fakes, so every run gives the same numbers.

## The idea in plain words

Most apps send every request to one model. If that model is the strongest one, you pay top price for "translate *house* into Spanish". If it's the cheapest one, hard questions come back wrong. A **router** is a thin layer that looks at each request and decides where it should go, the same way a hospital triage nurse sends a sprained ankle and a heart attack to different places.

Routing is only half the job. Hosted models rate-limit you, time out, and have outages. A router that ships to production also needs:

| Piece | Plain-words job | What goes wrong without it |
|---|---|---|
| **Difficulty classifier** | Guess from the text whether a request is easy, medium or hard | Everything goes to one tier: too expensive or too weak |
| **Routing policy** | Turn that guess into an ordered list of models to try | No plan B when the first model fails |
| **Budgets** | Estimate the cost *before* calling; skip a tier that breaks the per-request cap or the day's budget | One bad loop spends the month's money in an afternoon |
| **Retry with backoff** | Wait and try again after a 429, 503 or timeout, waiting longer each time | Brief hiccups become user-facing errors |
| **Fallback** | When a tier fails for good, try the next one in the plan | An outage of one model is an outage of your app |
| **Circuit breaker** | After repeated failures, stop calling that tier for 30 s | Every request wastes its retries on a dead service |
| **Cascade** | Try a cheap model first, move up only when its answer looks unsure | You pay for the big model even when the small one was right |
| **Structured logs** | One JSON line per decision, keyed by request id | Nobody can answer "why did this request cost $0.05 and take 9 s?" |
| **Eval** | Same requests, same faults, every policy, one table | You argue about routing from gut feeling |

## Results

`llmrouter eval` on the committed 240-request workload, with faults on (rate limits, slow responses, and a 2-minute outage of the medium tier) and a $3.00 daily budget:

| Policy | Quality | Cost | Cost per correct answer | p50 latency | p95 latency | Failed or rejected |
|---|---:|---:|---:|---:|---:|---:|
| always-small | 60.4% | $0.09 | $0.0006 | 0.8 s | 2.4 s | 0 |
| always-large | 68.3% | $3.01 | $0.0184 | 1.5 s | 8.9 s | 67 (budget ran out) |
| always-large, no daily budget | 95.4% | $4.21 | $0.0184 | 3.1 s | 10.0 s | 0 |
| **classifier** | **90.0%** | **$2.58** | **$0.0119** | 2.0 s | 8.8 s | 0 |
| cascade (bar 0.7) | 90.8% | $2.82 | $0.0130 | 1.3 s | 14.8 s | 0 |
| budget-aware | 87.5% | $2.46 | $0.0117 | 1.8 s | 8.8 s | 0 |
| oracle (not achievable) | 97.5% | $2.08 | $0.0089 | 0.9 s | 8.7 s | 0 |

What the numbers say:

* **The cheap model alone is not enough.** 60% quality; it gets 97% of easy requests right and 0% of hard ones.
* **The strong model for everything blows the budget.** With a $3/day cap it runs out of money and rejects the last 67 requests. With no cap it reaches 95% quality for $4.21.
* **Routing by difficulty keeps most of the quality for 39% less money**: 90.0% for $2.58 against 95.4% for $4.21.
* **The cascade's bar is a dial.** At 0.75 it beats "always large" on both quality and cost (96.7% for $3.33), but its p95 latency goes from 10 s to 15 s, because unsure requests wait for two or three models in a row.
* **The oracle shows the headroom.** Knowing the cheapest model that would be right gets 97.5% for $2.08. The gap to the classifier is mostly the classifier's mistakes.

Reliability ablation (the classifier policy with each layer switched on in turn, same faults):

| Setup | Quality | Failed requests | Calls that errored | Mean latency |
|---|---:|---:|---:|---:|
| no retry, no fallback, no breaker | 74.6% | 38 | 38 | 2.58 s |
| retries only | 79.6% | 25 | 88 | 2.88 s |
| retries + fallback | 90.0% | 0 | 88 | 3.19 s |
| retries + fallback + circuit breaker | 90.0% | 0 | **19** | 3.10 s |

Retries fix the brief errors but not the outage. Fallback fixes the outage. The breaker gives the same quality while sending **78% fewer calls to a tier that's down**, which is what keeps a struggling provider from being hammered while it recovers.

Cascade confidence bar sweep (higher bar = escalate more often):

| Bar | Quality | Cost | p95 latency | Escalations |
|---:|---:|---:|---:|---:|
| 0.50 | 79.2% | $1.58 | 12.7 s | 36 |
| 0.60 | 85.4% | $2.15 | 14.5 s | 75 |
| 0.70 | 90.8% | $2.82 | 14.8 s | 131 |
| 0.75 | 96.7% | $3.33 | 15.2 s | 177 |
| 0.80 | 96.7% | $3.62 | 15.2 s | 211 |

The difficulty classifier matches the hidden true label 90% of the time. Its two known blind spots are built into the workload on purpose: a long pasted email with a yes/no question looks harder than it is (15 easy requests sent to medium), and a one-line proof looks easy (9 hard requests sent too low).

## Architecture and flow

### Architecture diagram

The parts of the package, and how a request and its log lines move between them.

```mermaid
flowchart TB
    subgraph INPUTS["Inputs"]
        WL[("data/workload.jsonl<br/>240 requests, seed 18<br/>workload.py generate()")]
        CLIP["One prompt from the command line<br/>llmrouter route &quot;...&quot;"]
    end

    subgraph ROUTER["router.py: Router.handle()"]
        CLS["classifier.py classify()<br/>text signals to easy / medium / hard + score"]
        POL["policies.py<br/>always-small, always-large, classifier,<br/>cascade, budget-aware<br/>returns Plan(chain, escalate_below)"]
        BUD["budget.py<br/>estimate_cost(), Budget.allows()<br/>per-request cap + daily budget"]
        BRK["reliability.py CircuitBreaker<br/>one per tier: closed, open, half-open"]
        RET["reliability.py RetryPolicy<br/>3 attempts, exponential backoff + jitter"]
        CLK["clock.py SimClock<br/>waits move a pretend clock"]
    end

    subgraph MODELS["models.py: fake model tiers"]
        SM["small<br/>$0.50 / $1.50 per 1M tokens<br/>capability 0.48"]
        MD["medium<br/>$3 / $15 per 1M tokens<br/>capability 0.70"]
        LG["large<br/>$15 / $75 per 1M tokens<br/>capability 0.94"]
        FP["FaultPlan<br/>429s, slow spikes past the timeout,<br/>medium outage 150 s to 270 s"]
    end

    subgraph OUT["Outputs"]
        LOG[("logs.py EventLog<br/>one JSON line per decision")]
        OC["Outcome<br/>status, model, cost, latency,<br/>retries, fallbacks, escalations"]
        EVAL["evaluate.py<br/>compare(), ablation(), cascade_sweep(),<br/>oracle(), classifier_accuracy()"]
        CLI["cli.py<br/>tables, --json, quality and cost gate"]
        EXP["llmrouter explain<br/>replay one request from the log"]
    end

    WL --> CLS
    CLIP --> CLS
    CLS --> POL
    POL --> BUD
    BUD --> BRK
    BRK --> RET
    RET <--> SM
    RET <--> MD
    RET <--> LG
    FP -.-> SM
    FP -.-> MD
    FP -.-> LG
    CLK -.-> RET
    CLK -.-> BRK
    CLS --> LOG
    POL --> LOG
    BUD --> LOG
    BRK --> LOG
    RET --> LOG
    RET --> OC
    OC --> EVAL
    EVAL --> CLI
    LOG --> EXP
    CLI -->|"exit 1 if quality, cost or failures miss the bar"| GATE{{"CI gate"}}
```

### One request, step by step

```mermaid
flowchart TD
    A["Request arrives<br/>clock set to its arrival time"] --> B["classify(prompt)<br/>label + score + signals"]
    B --> C["policy(guess, budget)<br/>ordered chain of tiers,<br/>optional confidence bar"]
    C --> D{"Next tier<br/>in the chain?"}
    D -- "none left" --> Z1{"Kept an unsure<br/>answer earlier?"}
    Z1 -- "yes" --> OK
    Z1 -- "no, every tier over budget" --> REJ["status: rejected"]
    Z1 -- "no, tiers errored" --> FAIL["status: failed"]
    D -- "yes" --> E{"Cost estimate within<br/>per-request cap and<br/>daily budget?"}
    E -- "no" --> E1["log budget_skip"] --> D
    E -- "yes" --> F{"Circuit breaker<br/>for this tier open?"}
    F -- "open" --> F1["log breaker_skip"] --> D
    F -- "closed or half-open" --> G["call the model<br/>(attempt n)"]
    G --> H{"Result?"}
    H -- "429, 503 or timeout" --> I["log call_failed,<br/>count failure on breaker"]
    I --> J{"Retryable, attempts left,<br/>breaker still closed,<br/>deadline not passed?"}
    J -- "yes" --> K["wait: backoff with jitter<br/>(budget checked again)"] --> G
    J -- "no" --> L["log fallback"] --> D
    H -- "bad request (prompt too long)" --> L
    H -- "answer" --> M["record actual cost,<br/>breaker on_success"]
    M --> N{"Cascade bar set and<br/>confidence below it,<br/>and a higher tier left?"}
    N -- "yes" --> O["log escalate,<br/>hold this answer"] --> D
    N -- "no" --> OK["status: ok<br/>log completed with<br/>model, cost, latency"]
```

## Quick start

```bash
git clone https://github.com/Adharsha07/llm-cost-router.git
cd llm-cost-router
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                        # 82 tests, under a second
llmrouter eval                   # the comparison tables above
llmrouter models                 # the three tiers and their prices
```

Route one prompt and watch every decision:

```text
$ llmrouter route "Prove that the square root of 2 is irrational." --policy cascade
        0 ms  classified      label=medium, score=0.45, signals=['hard words: prove']
        0 ms  planned         chain=['small', 'medium', 'large'], escalate_below=0.7, reason=cascade from small
        0 ms  attempt         attempt=1, model=small
      991 ms  call_ok         attempt=1, confidence=0.659, cost_usd=0.000307, latency_ms=991, model=small, ...
      991 ms  escalate        bar=0.7, confidence=0.659, from_model=small, to_model=medium
      991 ms  attempt         attempt=1, model=medium
     3036 ms  call_ok         attempt=1, confidence=0.717, cost_usd=0.002811, latency_ms=2045, model=medium, ...
     3036 ms  completed       attempts=2, confidence=0.717, cost_usd=0.003119, escalations=1, ...

result: ok via medium, $0.00312, 3.04 s
```

Gate one policy (this is what CI runs) and replay a request from the outage window:

```text
$ llmrouter eval --policy classifier --min-quality 0.85 --max-cost 3.00 --max-failed 0 --log runs/classifier.jsonl
$ llmrouter explain runs/classifier.jsonl --request r082
   162000 ms  classified      label=medium, score=0.42, signals=['medium words: query, sql, write']
   162000 ms  planned         chain=['medium', 'large', 'small'], escalate_below=None, reason=classified medium (score 0.42)
   162000 ms  breaker_skip    model=medium, reason=circuit open, not calling
   162000 ms  attempt         attempt=1, model=large
   165388 ms  call_ok         attempt=1, confidence=0.705, cost_usd=0.018075, latency_ms=3388, model=large, ...
   165388 ms  completed       attempts=1, confidence=0.705, cost_usd=0.018075, escalations=0, fallbacks=1, ...
```

The medium tier was down, its breaker was already open, so the router went straight to the large tier without wasting a single call on medium.

### Commands

| Command | What it does |
|---|---|
| `llmrouter gen [--n 240] [--seed 18] [--out data/workload.jsonl]` | Write the request workload |
| `llmrouter models` | Show the three tiers |
| `llmrouter route "<prompt>" [--policy P] [--no-faults] [--json]` | Route one prompt and print its decision trail |
| `llmrouter eval` | Policy comparison, reliability ablation, cascade sweep, classifier confusion table |
| `llmrouter eval --policy P [--min-quality Q] [--max-cost C] [--max-failed N] [--log FILE]` | Run one policy; exit 1 if it misses a bar |
| `llmrouter explain FILE --request ID` | Replay one request from a JSON log |
| any of the above with `--json` | Machine-readable output |

## How it works

**Workload** (`workload.py`). 240 requests of 11 kinds: sentiment, translation and date lookups (easy); summaries, SQL and explanations (medium); multi-step maths, debugging and scheduling (hard); plus two trap kinds. Each request carries a hidden true difficulty and a gold answer that only the eval reads. Requests arrive every 2 s of simulated time.

**Fake models** (`models.py`). Each tier has a price per million input and output tokens, a speed, a timeout and a capability. The chance of a right answer is a logistic curve of capability minus true difficulty; whether this particular call is right comes from a hash of the request id and model name, so it never changes between runs. Models report a confidence that tends to be higher when they're right, with overlap, like real self-reported confidence. Faults come from the same hashing: 2 to 5% rate limits per tier, occasional 4x slow responses that pass the timeout, and the medium tier down from 150 s to 270 s.

**Classifier** (`classifier.py`). A readable score built from signals: prompt length, code blocks, "hard" words (prove, step by step, debug, constraints), "medium" words (summarize, explain, SQL), "easy" words (translate, yes or no), and how many numbers appear. Every guess comes with the list of signals that fired, which goes into the log.

**Budgets** (`budget.py`). Before each call (and again before each retry) the router estimates cost from the prompt's token count and an expected answer length for the guessed difficulty. A tier is skipped if the estimate is over the $0.08 per-request cap or would take the day past its budget. After the call the real cost is recorded. Because the check is an estimate, the last call of the day can go slightly over (0.4% in the always-large run); in production the fix is to also send `max_tokens`.

**Reliability** (`reliability.py`, `router.py`). Up to 3 attempts per tier. The wait before a retry doubles each time (up to 250 ms, then up to 500 ms, capped at 4 s) with "full jitter", a random share of that wait, so many clients never retry in lockstep. A bad request (prompt longer than the model's context) is never retried. A timed-out call still bills its input tokens, which shows up as wasted spend. Each tier has a breaker that opens after 4 failures in a row, refuses calls for 30 s, then lets one trial call through. A 45 s deadline per request stops a request from retrying forever.

**Simulated clock** (`clock.py`). Waiting, backoff and model latency move a pretend clock instead of sleeping, so the full eval runs in well under a second and latency numbers are exact.

**Logs** (`logs.py`). 14 event types (`classified`, `planned`, `budget_skip`, `breaker_skip`, `attempt`, `call_ok`, `call_failed`, `retry_wait`, `breaker_opened`, `escalate`, `fallback`, `completed`, `failed`, `rejected`), each a flat JSON object with `seq`, `ts_ms`, `request_id` and `event`. Every request ends with exactly one of the last three, which the tests check.

**Eval** (`evaluate.py`). Every policy gets a fresh budget and fresh breakers, and sees the same requests and the same faults. Failed and rejected requests count as wrong answers. The oracle shows the best possible cost for the quality; the ablation and the sweep show what each design choice buys.

## Project layout

```text
src/llmrouter/
  workload.py     requests with hidden difficulty and gold answers
  classifier.py   difficulty guess from text signals
  models.py       three fake tiers, prices, latency, faults
  budget.py       cost estimate, per-request cap, daily budget
  reliability.py  retry with backoff, circuit breaker
  clock.py        simulated clock
  policies.py     five routing policies
  router.py       Router.handle(): the whole decision flow
  logs.py         JSON event log and replay
  evaluate.py     comparison, ablation, cascade sweep, oracle
  cli.py          llmrouter command
data/workload.jsonl   the committed 240-request workload
tests/                82 pytest tests
```

## Plugging in a real model

`Router` only needs each tier to have a `call(request_id, prompt, difficulty, gold, now_ms, attempt)` method that returns a `Response` or raises one of `RateLimited`, `ServerError`, `CallTimeout` or `BadRequest`. Wrap a real SDK client in that shape (map HTTP 429 to `RateLimited`, 5xx to `ServerError`, and so on), read token counts and cost from the API response, and swap `SimClock` for real time. The `difficulty` and `gold` arguments exist only so the fake can decide right or wrong; a real model ignores them, and correctness then has to come from labeled eval data or an LLM judge.

## What's simulated, and what isn't

Simulated: the models, their answers, prices, latencies and faults, and time itself. Real: every line of routing, budgeting, retry, fallback, breaker, logging and eval logic, which is the part that carries over to production unchanged.

## License

MIT
