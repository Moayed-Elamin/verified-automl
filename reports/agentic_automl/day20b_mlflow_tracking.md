# Day 20B: Passive MLflow Experiment Tracking

## Checkpoint

Day 20B adds optional experiment tracking around the terminal Day 20A approval
workflow. The persisted Day 20A `approval_summary.json` remains authoritative.
MLflow receives a selected projection of that file only after the workflow has
completed, failed, or been rejected.

Tracking is disabled by default. Disabled runs do not import MLflow, create a
database, or create an MLflow artifact directory.

## Authority Boundary

The tracked runner delegates `start()` and `resume()` to one unchanged Day 20A
session. It writes nothing while an approval is pending. At a terminal event it
reloads `approval_summary.json` from disk and passes that parsed JSON to the
tracking boundary.

```text
Day 20A graph -> approval_summary.json -> passive tracker -> tracking_summary.json
       |                 |
       |                 +-- authoritative workflow evidence
       +-- sole owner of routing, approval, retry, metrics, and decisions
```

MLflow cannot call graph nodes, approve work, alter search configuration,
recompute metrics, consume retries, or write `final_decision`. A tracking
failure is represented only in `tracking_audit`; copied supervisor, approval,
execution, and decision fields must match the source summary.

## Attempt Evidence

Day 20A summaries now contain ordered `attempt_records`. Each approved Training
attempt captures the exact bounded search configuration shown for approval,
attempt-owned node calls, available typed results, warnings, errors, and
registered artifact-path strings.

The prior attempt is frozen when a retry reaches the next approval interrupt.
The final attempt is frozen at terminal completion. Initial rejection creates
no record, and rejection of a retry preserves completed prior attempts without
inventing an unexecuted attempt. Failed attempts include only stages actually
reached, preventing stale evidence from a previous retry.

## MLflow Hierarchy

One project run produces one parent MLflow run and one nested child per
`attempt_records` entry:

```text
Parent: day20b-<project id>
  +-- Attempt 1: bounded search and verified metrics
  +-- Attempt 2: bounded retry evidence, when present
```

The project run ID is stored as a tag and remains distinct from MLflow's own run
IDs. Duplicate parent runs carrying the same project ID are rejected.

Parent runs record fixed policy parameters, attempt/retry/approval counts,
terminal status tags, the authoritative summary, artifact manifest, feature
boundaries, and diagnostics. Child runs record bounded search parameters,
finite candidate and baseline metrics, decision-driving metrics, lifecycle
tags, and one JSON attempt record.

Deterministically completed attempts, including `RETRY`, terminate `FINISHED`.
Stage-failed attempts terminate `FAILED`. Completed and approval-rejected
parents terminate `FINISHED`; node-failed and uncaught-exception parents
terminate `FAILED`.

## Privacy Boundary

The tracker logs no raw dataframe, target array, prediction array, fitted
preprocessor, model object, credential, prompt text, model binary, or autologged
runtime state. Existing artifact paths are retained as manifest strings; the
referenced NumPy files are not copied into MLflow.

Only the low-level `MlflowClient` API is used. There is no global active-run
state, autologging, model logging, registry operation, or tracing integration.

## Local Runtime

Explicit `--enable-mlflow` activation uses:

```text
SQLite metadata: <artifact_root>/agentic_automl/mlflow/mlflow.db
Artifact store:  <artifact_root>/agentic_automl/mlflow/artifacts
Experiment:      agentic-automl-approval
```

The adapter sets `MLFLOW_DISABLE_TELEMETRY=true` before lazily importing MLflow.
The repository pins `mlflow-skinny` plus the SQL metadata dependencies, avoiding
the full MLflow package's pandas constraint and intentionally omitting the
bundled tracking UI/server.

## Failure Behavior

Initialization, duplicate checking, logging, artifact persistence, and
termination errors produce a JSON-safe failed tracking audit. Any created child
or parent is terminated `FAILED` on a best-effort basis. The already-persisted
Day 20A summary is never rewritten.

The final envelope is written atomically to:

```text
artifacts/agentic_automl/tracking_runs/<run_id>/tracking_summary.json
```

An irrecoverable envelope-write failure may propagate, but the source approval
summary remains intact.

## Deferred Work

Remote tracking servers, a web UI, cloud artifact storage, authentication,
model registry, model deployment, durable approval checkpoints, real datasets,
API or MCP exposure, and provider routing remain deferred.
