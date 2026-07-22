# Day 18B: Runnable Multi-Agent Supervisor

## Checkpoint

Day 18B adds a public synthetic-data runner for the compiled Day 18A LangGraph
supervisor. The runner provides the same bounded inputs and deterministic
defaults as Day 14E while preserving the four role boundaries introduced in
Day 18A.

## Runnable Interface

The public Python entry point is:

```python
run_agent_supervisor(
    artifact_root="artifacts",
    run_id=None,
    time_budget_seconds=3.0,
    retry_budget=0,
    minimum_improvement=0.0,
)
```

The command-line equivalent is:

```powershell
python scripts/run_agent_supervisor.py `
  --artifact-root artifacts `
  --time-budget-seconds 3 `
  --retry-budget 0 `
  --minimum-improvement 0
```

Generated run IDs use `day18b-<12 hex>`. Supplied IDs and numeric policy values
are validated before any graph work or artifact creation.

## Execution Design

The runner imports Day 14E's deterministic synthetic dataset, target-free split,
validation helpers, JSON conversion, and fixed modeling defaults. It constructs
the unchanged `GraphState`, compiles the Day 18A supervisor, and invokes that
compiled graph exactly once.

The supervisor continues to own role routing:

1. Data Agent profiles training data and records data-quality evidence.
2. Feature Agent performs approved feature engineering and preprocessing setup.
3. Training Agent performs bounded FLAML model search.
4. Evaluation Agent independently evaluates the candidate and baseline, then
   applies the existing deterministic decision gate.
5. A `RETRY` crosses back through the supervisor retry node to the Training
   Agent. `ACCEPT` and `STOP` terminate the graph.

No runner code duplicates profiling, feature engineering, preprocessing, model
search, evaluation, baseline, decision, or retry behavior.

## Authoritative Summary

Each run writes one JSON document to:

```text
artifacts/agentic_automl/supervisor_runs/<run_id>/supervisor_summary.json
```

The document includes run and policy values, dataset and feature boundaries,
typed modeling results, deterministic node calls, ordered agent calls, the typed
handoff audit, retry history, warnings, errors, registered artifact paths, and
the summary path itself. The CLI prints the same JSON document.

The runner rejects an existing summary directory or any possible per-attempt
model directory before execution. A graph that terminates normally with
recorded errors still produces a JSON-safe failed-run summary; evidence from
stages that did not run is represented by `null` or empty collections.

## Authority Boundaries

- Verified metrics and `ACCEPT`, `RETRY`, or `STOP` decisions remain outputs of
  the deterministic modeling and decision functions.
- The typed handoff audit is reconstructed from authoritative graph evidence
  after execution and does not modify `GraphState`.
- Agents cannot replace verified metrics, invent evidence, bypass retry limits,
  or choose unrestricted hyperparameters through this runner.
- The Day 14E flat-graph runner remains unchanged as a regression path.

## Verification Scope

Focused coverage exercises successful execution, cross-role retry, failed-run
persistence, run-ID consistency, artifact existence, target leakage guards,
JSON round-tripping, CLI output, invalid inputs, overwrite protection, one-time
supervisor construction, and deterministic decision/ROC-AUC parity with Day 14E.

## Deferred Work

CSV ingestion, customer datasets, LLM or Claude calls, human approval, MLflow,
API or MCP interfaces, deployment, adversarial testing, and multi-provider
infrastructure remain outside this checkpoint.
