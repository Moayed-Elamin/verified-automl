# Day 14E Runnable Workflow

## Checkpoint status

Day 14E adds a public synthetic-data runner around the existing deterministic
LangGraph workflow. The runner is an execution and evidence-persistence layer;
it does not reproduce profiling, feature engineering, preprocessing, search,
evaluation, baseline, decision, or retry behavior.

The original Day 13 handoff used the Day 14E label for an optional advisory LLM
explanation layer. For the active roadmap, the runnable workflow takes the Day
14E label and the explanation layer is deferred to a later checkpoint.

## Public interface

`scripts/run_orchestration_graph.py` exposes both:

- `run_orchestration_workflow(...) -> dict[str, Any]` for Python callers;
- a command-line interface with artifact-root, run-ID, time-budget,
  retry-budget, and minimum-improvement options.

The runner uses deterministic synthetic classification data, an explicit
target-free train/validation split, ROC AUC, the `lrl1` estimator, random seed
42, threshold 0.5, a three-second default search budget, no retries by default,
and no required improvement above the verified baseline.

## Evidence contract

Each successful run writes:

```text
artifacts/agentic_automl/orchestration_runs/<run_id>/orchestration_summary.json
```

The summary records the graph stage and decision, node order, attempt and retry
counts, feature boundaries, final search configuration, typed modeling
results, errors, warnings, and every per-attempt artifact path registered by
the graph. Existing run evidence is never overwritten.

## Scope boundary

This checkpoint does not add CSV ingestion, real customer data, LLM reasoning,
human approval, API or MCP exposure, tracing infrastructure, or multi-agent
behavior. Deterministic Python remains authoritative for metrics and decisions.

## Validation

The public runner tests cover a real first-attempt workflow, a forced complete
retry cycle, target-leakage boundaries, per-attempt artifact preservation,
JSON round-tripping, CLI output, input validation, generated run IDs, and
overwrite protection. The full repository test suite passes; the profiler's
existing date-inference warnings remain visible and unchanged.
