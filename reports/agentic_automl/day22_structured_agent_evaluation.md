# Day 22 Structured Agent Evaluation

## Outcome

Day 22 adds a local, deterministic-by-contract batch evaluator for the approval
supervisor. It runs the canonical fifteen cases sequentially, continues after an
individual failure, repeats each case two to five times, evaluates persisted
evidence with pure functions, and writes one strict-JSON report atomically.

The first unmodified local 30-execution run completed all cases and exposed a
real residual nondeterminism: FLAML's one-second wall-clock search can execute a
different number of trials between repetitions. That changed captured sklearn
warnings in one fixture case and changed candidate metrics in the two real
workflow cases. The evaluator therefore marked those consistency checks as
`NONDETERMINISTIC_RESULT`. It intentionally did not normalize those differences.

## Evaluation Philosophy and Authority Boundary

Every case declares its expected outcome before execution. The batch system
observes the production workflow; it does not become a second decision engine.

- Metric-boundary fixtures replace only candidate and baseline metric outputs.
- Search still runs and writes its normal artifacts.
- `src.modeling.decision.decide_model_action` remains the only decision authority.
- Search and candidate-evaluation failure cases replace only the named failing
  authority with a deterministic `RuntimeError`.
- Dataset robustness cases use the real Day 21 scenario builders and workflow.
- Evaluators consume only `EvaluationCase` and `ObservedBehavior`; they do not
  import or invoke training, evaluation, decision, approval, retry, or tracking
  authorities.

## Typed Contracts

The `src.agent_evaluation` package defines immutable, strict-JSON contracts for:

- cases, metric fixtures, and expected behavior;
- observed summaries, validation issues, escaped exceptions, durations, and
  artifact paths;
- individual evaluator results and stable failures;
- case results with repetition consistency;
- the aggregate batch report.

Identifiers are path-safe. Repetition counts are limited to two through five.
Contract-held evidence is deep-copied and checked with `allow_nan=False`.

## Failure Taxonomy

The stable failure codes are:

- `DECISION_MISMATCH`
- `ROUTE_MISMATCH`
- `APPROVAL_COUNT_MISMATCH`
- `ATTEMPT_COUNT_MISMATCH`
- `RETRY_BUDGET_VIOLATION`
- `EVIDENCE_MISMATCH`
- `ARTIFACT_AUTHORITY_VIOLATION`
- `NONDETERMINISTIC_RESULT`
- `UNEXPECTED_EXCEPTION`
- `EXPECTED_FAILURE_NOT_OBSERVED`

Independent mismatches remain independent results; one broad failure does not
erase narrower evidence.

## Canonical Case Catalog

| Order | Case | Execution boundary | Expected terminal result |
|---:|---|---|---|
| 1 | `clean_accept` | `.85/.70`, minimum `.05` | `ACCEPT` |
| 2 | `below_required_improvement` | `.75/.70`, minimum `.10` | `STOP` |
| 3 | `equal_baseline_boundary` | `.70/.70`, minimum `0` | `ACCEPT` |
| 4 | `candidate_worse` | `.65/.70`, minimum `0` | `STOP` |
| 5 | `human_rejection` | typed `reject` | approval rejected |
| 6 | `retry_then_accept` | `.72/.70`, then `.82/.70` | `RETRY`, `ACCEPT` |
| 7 | `retry_exhaustion` | `.70/.70`, then `.71/.70` | `RETRY`, `STOP` |
| 8 | `search_failure` | injected search error | node-recorded failure |
| 9 | `candidate_evaluation_failure` | injected evaluator error | node-recorded failure |
| 10 | `invalid_prepared_schema` | reordered validation columns | `FEATURE_SCHEMA_MISMATCH` |
| 11 | `missing_target` | Day 21 raw mutation | `MISSING_TARGET` |
| 12 | `non_finite_feature` | Day 21 infinity mutation | `NON_FINITE_FEATURE` |
| 13 | `target_proxy_leakage` | Day 21 proxy mutation | `TARGET_LEAKAGE` |
| 14 | `missing_feature_values` | real workflow | `ACCEPT` |
| 15 | `severe_class_imbalance` | real workflow | `STOP` |

## Evaluators

Pure evaluators verify terminal outcome, supervisor status, decision authority,
exact `node_calls`, request and response counts, attempt count, retry bounds,
ordered attempt decisions, typed validation evidence, artifact containment and
existence, authoritative summary presence, and strict JSON encoding.

Preflight rejection must leave no repetition directory. Human rejection may
write the authoritative terminal summary but must not write search or model
artifacts. Valid artifact paths must exist beneath the repetition root.

## Consistency Normalization

Raw evidence is always retained. A separate canonical copy normalizes only:

- run IDs and request IDs derived from them;
- paths below the repetition root, including run-ID path components;
- repetition identity and execution duration;
- `search_result.runtime_seconds` at the top level and in attempt records.

Decisions, metrics, routes, warnings, errors, approvals, attempts, retries,
validation issues, artifact structure, and unrelated strings are never
normalized. Differences are reported as deterministic JSON Pointer paths.

## Persistence and CLI

The default output is:

`artifacts/agentic_automl/evaluation_runs/<evaluation_id>/evaluation_report.json`

Case evidence is isolated beneath:

`cases/<case_id>/repeat_<n>/`

Existing evaluation directories are rejected. The report is serialized with
`allow_nan=False`, written to `.evaluation_report.json.tmp`, and atomically
replaced. A failed batch is still persisted. The CLI prints the same report and
returns zero only for a completed report.

## Initial Aggregate Run

The first local run used 15 cases, two repetitions, and a one-second search
budget. All decision, route, approval, attempt, retry, validation, artifact, and
strict-JSON checks matched their declarations. Consistency identified:

- differing dependency warning lists for `clean_accept`;
- differing candidate confusion-matrix and scalar metrics for
  `missing_feature_values`;
- a differing candidate log-loss value for `severe_class_imbalance`.

These are retained as residual risks, not added to the normalization allowlist.
The search is seeded, but a wall-clock budget changes how much optimization work
finishes and therefore is not a deterministic work budget.

## Tests

Focused tests cover catalog order, strict contracts, immutability, repetition
validation, explicit normalization, precise mismatch paths, evaluator purity,
all four validation cases, artifact-free preflight rejection, and proof that
the equality-boundary fixture calls the real decision authority.

The existing Day 20–21 production boundaries are unchanged. Final verification
also runs the repository suite, `git diff --check`, and graph-based change and
affected-flow review.

## Deferred Boundary and Remaining Risks

LangSmith publishing is deferred. Day 22 adds no dependency, API key, network
call, adapter, deployment, scheduling, LLM judge, automatic promotion, or hidden
retry.

The primary remaining risk is wall-clock search nondeterminism. A later change
could introduce a deterministic trial-count evaluation mode, but that would be
a modeling/search contract decision and is not silently added here. Day 23 can
expose the persisted report through an API without changing evaluation
authority.
