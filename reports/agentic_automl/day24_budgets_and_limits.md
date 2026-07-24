# Day 24 Budgets, Deadlines, Retry Evidence, and Sandbox Limits

## Outcome

Day 24 adds one shared guard-rail policy across the canonical approval,
tracked, API, and Day 19B advisory paths: token and cost ceilings at the
Claude boundary, a cooperative active-execution deadline over the whole
orchestration, dataset ceilings at ingest, a per-run artifact byte ledger,
and a bounded API shutdown drain.

**Budgets are guard rails, never decision inputs.** Exceeding one refuses or
terminates work with typed, persisted evidence. It never changes a model
decision, metric, retry outcome, or approval response.
`src.modeling.decision.decide_model_action` remains the sole decision
authority, and no existing bound was weakened: `time_budget_seconds`,
`retry_budget`, `GRAPH_RECURSION_LIMIT`, and `SUPERVISOR_RECURSION_LIMIT` are
unchanged. The new ceilings sit outside them, at scopes they never covered.

## Policy and Defaults

`src/budget/` holds the immutable strict-JSON contracts: `BudgetPolicy`,
`UsageRecord`, `BudgetViolation`, `ModelPricing`, plus the `RunDeadline` clock
and `ArtifactLedger`. Every limit is validated in `__post_init__` and
overridable per applicable run; an out-of-range value raises `ValueError`,
which the API maps to 400 exactly like the existing `_validate_*` helpers.

| Limit | Default |
|---|---:|
| Active execution deadline | 300 seconds |
| Dataset rows, combined train and validation | 100,000 |
| Feature columns | 500 |
| Dataset memory | 512 MiB |
| Run-owned artifact bytes | 1 GiB |
| Claude input tokens | 100,000 |
| Claude output tokens | 4,096 |
| Claude cost | USD 1.00 |
| Anthropic request timeout | 30 seconds |
| Anthropic retries | 2 (validated range 0–5) |
| API shutdown drain | 10 seconds |

## Pricing

Pricing is a local constant dated **2026-07-23**, in USD per million tokens:
`claude-opus-4-8` at 5.00 / 25.00, `claude-sonnet-5` at 3.00 / 15.00,
`claude-haiku-4-5` at 1.00 / 5.00. These values will drift from published
rates; the as-of date travels with the evidence so staleness is judgeable.

Cache-creation and cache-read tokens are charged at the ordinary input rate
and remain separately visible in `UsageRecord`. An unknown model ID is an
explicit `UNKNOWN_MODEL_PRICING` condition that refuses the advisory call
before sending — cost can never silently read as zero.

## Claude Accounting and Retry Policy

The advisory client protocol now returns a `GenerationResult` carrying the
parsed output plus all four SDK usage fields; the runner prices it and
persists a `usage` record in the explanation artifact. The advisory-only
authority boundary is unchanged.

Before generation, the runner calls `messages.count_tokens()` with the exact
system prompt, user message, and model — the real tokenizer, never an
estimate. Three distinct pre-flight refusals, each with its own
`ExplanationErrorCode` and the new `ExplanationStatus.REFUSED`, and each
guaranteed to fire before any `messages.parse()` request:

- `input_token_budget_exceeded` — counted input over `max_input_tokens`;
- `cost_budget_exceeded` — counted input plus the configured maximum output
  tokens prices above `max_cost_usd` (worst-case pre-flight);
- `unknown_model_pricing` — no local pricing entry; refused before even the
  count call.

**The timeout correction.** The SDK retries connection errors, 408, 409, 429,
and 5xx — and timeouts — with `max_retries=2` by default, honoring a server
`Retry-After` of up to 60 seconds (verified in the installed SDK source). The
previous code handed the caller `timeout_seconds` as if it were the ceiling;
the real per-operation worst case is

```
timeout x (max_retries + 1) + 60 x max_retries
```

which at the defaults is **210 seconds per SDK operation** — the raw timeout
understated the caller's exposure by roughly a factor of three, before the
retry waits. With both the count and generate calls, the advisory boundary
ceiling is **420 seconds**. Both derived values are persisted in
`budget_evidence`; no custom retry loop was added — `max_retries` is passed
explicitly to the SDK, which owns backoff.

Failed or retried SDK calls that return no usage object are recorded as
**unobservable** (`usage: null`), never as zero tokens. Legacy clients that
predate the protocol (no `count_tokens`) skip pre-flight and are likewise
unobservable.

**Exclusions.** `src/eda/interpret.py` is a legacy standalone path (its own
SDK call, hardcoded `max_tokens=12000`, no timeout) and is deliberately
outside Day 24, as are the Day 13 legacy runners. Documented here rather than
silently half-covered.

## Cooperative Active-Execution Deadline

Every canonical session now carries a `RunDeadline` seeded from the policy.
The clock counts **active execution only**: it starts when the run starts,
pauses at the approval interrupt, and resumes when a validated response is
consumed — a human deliberating overnight consumes none of the budget.

Every supervisor-graph node is wrapped with pre- and post-stage checks:

- **Pre-stage expiry** refuses the stage (it never starts), records
  `RUN_DEADLINE_EXCEEDED` under `error_state["run_budget"]`, and raises a
  typed error that terminates through the existing uncaught-exception summary
  machinery.
- **Post-stage expiry** records the violation but returns the stage's result,
  so evidence already produced is preserved and checkpointed.
- **The supervisor node records but never raises**: its existing
  error-state routing already ends the run gracefully, which is what
  preserves an authoritatively produced decision. A run whose decision stage
  completed keeps its `final_decision` in the summary; the deadline never
  manufactures or replaces one.

**Stated limitation.** Enforcement is cooperative. A blocking stage or SDK
call can overrun before its post-check runs — Python cannot interrupt a
blocking call on a worker thread. FLAML honors its own budget, so the exposed
surface is the non-search stages. Subprocess isolation is the escalation path
if hard enforcement is ever required; it was deliberately not built today.

## Dataset and Artifact Sandboxing

**Dataset ceilings** live in the existing validation authority
(`src/orchestration/input_validation.py`), not a second gate. Three new typed
codes — `DATASET_ROW_LIMIT`, `DATASET_COLUMN_LIMIT`, `DATASET_MEMORY_LIMIT` —
fire in that stable order, with observed and configured values in
strict-JSON details. Prepared splits count combined train-plus-validation
rows, feature columns, and deep DataFrame memory plus target-array bytes; raw
datasets apply the equivalent checks before splitting, excluding the target
column from the column count. Passing `limits=None` preserves exact legacy
behavior for callers outside the canonical paths.

**Artifact ledger.** Each canonical run owns an `ArtifactLedger` bounding
run-owned bytes:

- Payloads the runner serializes itself (approval summaries, tracking
  summaries) are sized first, reserved atomically, written with the existing
  atomic no-overwrite discipline, and committed; a failed write releases the
  reservation.
- Files written by inner authorities (attempt/search/baseline artifacts under
  `attempt_*/agentic_automl/runs/<run_id>`) are measured after each graph
  step and charged exactly once as tree growth. Shared MLflow storage and
  unrelated runs are never counted.
- **Evidence is immutable**: over-quota terminates the run with recorded
  evidence; artifacts are never deleted or rewritten to recover quota.
- A fixed terminal-audit allowance (1 MiB, clamped under tiny quotas) is held
  back from ordinary writes. Terminal audit reservations are never refused —
  the record of the quota violation itself must always be persistable, even
  when inner writes already pushed the committed total past the quota.
- A violation discovered while the run is awaiting approval terminates it
  instead of asking a human to authorize further spend.

Every persisted summary now carries `budget_evidence` — the policy, the
deadline snapshot, and the ledger snapshot — including the fixed-schema
fallback summary, where it degrades to null rather than failing.

## API and Shutdown Behavior

`RunRequest` gains optional `run_deadline_seconds`, `max_dataset_rows`,
`max_feature_columns`, `max_dataset_bytes`, and `max_artifact_bytes`. The
fields carry no pydantic value constraints: `BudgetPolicy.__post_init__` is
the value authority, so a bad value is 400 with the authority's own message
and a bad type is 422 — the same deliberate split Day 23 established.

`RunStatusResponse` gains `budget_evidence`: the run's policy, Claude usage
explicitly `not_applicable` (API approval runs make no advisory call — none
was added), and, once terminal, the persisted summary's budget evidence
verbatim — authoritative artifacts, never recomputed.

**Bounded shutdown.** The Day 23 registry called
`executor.shutdown(wait=True)`, which blocks forever on a hung worker. The
drain now: rejects new work, cancels queued futures, waits at most the
10-second drain (overridable), then marks every record still running as
failed with `WORKER_ABANDONED_AT_SHUTDOWN` — distinguishing cancelled queued
work from an abandoned in-flight worker — and returns without joining.
Cancelled futures are handled explicitly (the done-callback already returns
early on `future.cancelled()` rather than calling `future.exception()`).
Terminal records are never rewritten. Stated limitation: Python cannot kill
an in-flight thread, so interpreter exit may still wait on a truly wedged
non-daemon worker; tests always release blocked fake workers in `finally`.

## Verification

```
python -m pytest tests -q
465 passed
```

The 65-test `tests/budget/` suite covers: contract immutability, strict JSON,
the defaults table, validation rejections, pricing arithmetic including
cache-token treatment and the unknown-model violation; pre-flight refusals
proven to never reach `messages.parse()`; all four usage fields surviving to
the persisted artifact; the 210/420-second derivations recorded as evidence;
explicit SDK retry options; pre-stage refusal versus post-stage evidence
preservation; pause excluding approval waiting time (fake clocks, no
wall-clock sleeps); dataset ceilings per code with stable precedence and
caller-frame immutability; ledger reservation/commit/release, growth charged
exactly once, the never-refused terminal reserve, and a full-runner quota
violation with immutable planted evidence; API budget overrides reaching the
session factory, 400-versus-422 separation, running and terminal budget
evidence, `not_applicable` Claude usage, and the bounded drain abandoning a
hung worker and marking cancelled queued work. No test waits unbounded.

One pre-existing test was updated to the new adapter contract
(`test_real_adapter_uses_structured_parse_without_tools`): the SDK client now
pins `max_retries` explicitly and returns a usage-bearing result — that is
the Day 24 change itself, not a regression.

## Residual Risks

- The deadline is cooperative; a single pathological non-search stage can
  overrun until its post-stage check. Subprocess isolation is the named
  escalation path.
- Pricing constants drift; the as-of date is the staleness signal.
- Attempt-tree accounting measures after each graph step, so a stage can
  transiently exceed the quota on disk before the violation terminates the
  run — bytes are recorded, never trimmed.
- `count_tokens` does not include structured-output formatting overhead, so
  the pre-flight input count slightly understates the billed prompt.
- The abandoned-worker drain leaves the thread running detached; its session
  may still write its own artifacts before dying with the process.
