# Day 21A: Deterministic Adversarial Dataset Evaluation

## Checkpoint

Day 21A adds an observational robustness harness over the existing Day 20A
approval supervisor. It runs eleven deterministic synthetic-data scenarios,
automatically supplies typed approvals, and records the pipeline's current
behavior without repairing it.

The production approval CLI and default synthetic runner remain unchanged.
The additive prepared-split factory reuses the same `GraphState`, compiled
approval graph, checkpointer, policy, artifact layout, and summary builder.

## Execution Flow

```text
fresh Day 13 dataset
        |
deterministic mutation
        |
existing train/validation split
        |
Day 20A approval session -> typed approve -> existing supervisor
        |
approval_summary.json, or exact escaped/preflight error
        |
invariant evaluation -> robustness_report.json
```

Every scenario has its own artifact root and project run ID. Pre-split failures
are classified as validation rejections. Graph node failures retain the Day 20A
error state. Escaped exceptions are captured by the harness but are not turned
into synthetic Day 20A summaries.

## Observed Matrix

| Scenario | Observed outcome |
|---|---|
| Clean control | Completed |
| Missing feature values | Completed |
| Positive and negative infinity | Search node recorded failure |
| Mixed numeric and string values | Completed |
| Validation-only categories | Completed |
| High-cardinality categories | Completed |
| Constant and near-constant features | Completed |
| Five-percent positive class | Completed |
| Missing target | Pre-graph validation rejection |
| Malformed target | Pre-graph validation rejection |
| Target-derived `target_proxy` | Uncaught terminal-summary exception |

The result is an expected-behavior baseline, not a declaration that every
behavior is safe. Known false safety properties remain listed as weaknesses
even when they match the Day 21A expectation.

## Invariants

Each scenario evaluates:

- Run-ID consistency across summaries, audits, results, and registered paths.
- Target-free raw, engineered, and final feature boundaries.
- Attempts and approval pauses bounded by retry policy.
- Equality between `final_decision` and the existing deterministic decision
  result; the harness never produces a decision.
- Strict JSON serialization with non-finite JSON numbers rejected.
- Existence and scenario-root ownership of registered artifacts.
- Equality between returned terminal evidence and the persisted Day 20A
  summary.

Checks that require graph execution are marked not applicable for pre-graph
rejections. Expected and actual values are both retained, so later hardening can
change the expectation deliberately rather than silently rewriting history.

## Observed Weaknesses

### Non-Finite Numeric Values

Infinity reaches model-search preprocessing and produces a controlled Search
error. The supervisor terminates safely and writes a complete Day 20A summary,
but the pipeline cannot sanitize or reject this input before Training.

### Missing And Malformed Targets

Both are rejected by the existing split boundary before a Day 20A session
exists. Their original exception types and messages are preserved in the
robustness report, but no structured per-run approval summary is available.

### Target-Proxy Leakage

`target_proxy` is not rejected at the raw feature boundary. Training,
evaluation, baseline comparison, and deterministic decision-making execute and
write model artifacts. Final feature-name validation then raises while the
Day 20A terminal summary is being built.

Consequences recorded by the harness:

- The target-free feature-boundary invariant is false.
- No authoritative `approval_summary.json` is written.
- Search and baseline files remain as orphan evidence without a registered
  terminal manifest.
- The exception escapes the Day 20A session rather than becoming a normal
  node-recorded failure.

These findings are intentionally not fixed in Day 21A. Raw-boundary leakage
validation, structured input rejection, non-finite-value policy, and
crash-safe terminal-summary construction belong to Day 21B.

## Persistence And Boundaries

The complete report is written atomically to:

```text
artifacts/agentic_automl/adversarial_runs/<evaluation_id>/robustness_report.json
```

An existing evaluation directory is rejected before any scenario executes.
The harness uses no real data, LLM, MLflow, web interface, API, MCP endpoint,
deployment integration, or provider routing.
