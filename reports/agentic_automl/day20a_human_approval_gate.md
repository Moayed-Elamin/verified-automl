# Day 20A: LangGraph Human Approval Gate

## Checkpoint

Day 20A adds a separate approval-enabled supervisor that pauses before every
bounded Training Agent invocation. The original Day 18A supervisor and the Day
18B, Day 19A, and Day 19B runners retain their existing no-approval behavior.

Approval authorizes execution only. It cannot alter search configuration,
metrics, retry limits, artifacts, or deterministic model decisions.

## Graph Flow

The approval graph reuses the existing compiled Data, Feature, Training, and
Evaluation subgraphs.

```text
Data -> Feature -> approval request -> interrupt
                                    -> approve -> Training -> Evaluation
                                    -> reject  -> END

Evaluation RETRY -> retry_node -> approval request -> interrupt -> Training
```

The retry node remains immediately after Evaluation's decision call. Approval
nodes are intentionally absent from the role-node registry, so the existing
handoff audit skips them while preserving the Evaluation RETRY handoff and the
next Training attempt number.

## Contracts And Evidence

`src/agents/approvals.py` defines typed, JSON-safe approval decisions, statuses,
evidence, requests, responses, records, audits, and session events.

Each request is bound to one deterministic ID:

```text
<run_id>:bounded_model_search:attempt_<attempt>
```

The interrupt payload contains the run and request IDs, attempt, current stage,
bounded search action, search configuration, retry counters, completed node
calls, train and validation dimensions, target-free feature columns, warnings,
and prior artifact paths. It includes no raw dataframe, fitted preprocessor,
prediction array, or model object.

Responses are validated before `Command(resume=...)` and again inside the gate.
Malformed, wrong-run, wrong-request, wrong-attempt, stale, duplicate, and
post-terminal responses cannot consume a pending checkpoint through the public
session API.

## Decision Authority

`decision_node` remains the sole producer of `ACCEPT`, `RETRY`, and `STOP`.
The approval gate contains the only additional production assignment to the
live `final_decision` field, and it can assign only `None`:

```text
RETRY from prior attempt -> approved retraining or rejected termination
                         -> clear stale RETRY marker
```

Initial approval and rejection begin with `final_decision=None`. Unexpected
`ACCEPT` or `STOP` evidence at an approval gate is treated as an invariant
failure rather than overwritten.

Human rejection is not a modeling `STOP` and is not a workflow error. It is
represented orthogonally:

```text
supervisor_status = completed
execution_outcome = approval_rejected
approval_status = rejected
final_decision = null
```

## Pause And Resume

`scripts/run_approval_supervisor.py` exposes an
`ApprovalSupervisorSession` created by
`create_approval_supervisor_session(...)`. One session owns one compiled graph,
one `InMemorySaver`, and one `thread_id` equal to the run ID.

The CLI prints each request as formatted JSON, accepts exactly `approve` or
`reject`, and resumes in the same process. Invalid text is reprompted without a
graph call. Automated tests use the graph and session APIs directly rather than
interactive input.

Because the existing `GraphState` contains pandas frames and fitted sklearn
objects, the in-memory saver uses LangGraph's JSON-plus serializer with trusted
in-process pickle fallback and an explicit allowlist for repository contracts.
This serializer is never used for untrusted or durable checkpoint input.

## Persistence

No artifact is written while the graph is paused. Rejection, deterministic
completion, or a terminal graph exception writes one JSON-safe summary to:

```text
artifacts/agentic_automl/approval_runs/<run_id>/approval_summary.json
```

The summary includes approval history, execution outcome, checkpoint metadata,
role handoffs, attempts, retries, feature boundaries, modeling evidence,
warnings, errors, and artifact paths.

## Accepted Limitation

`InMemorySaver` loses a pending approval if the process exits or crashes while
paused. No intermediate snapshot is persisted. Durable, crash-safe approval
recovery requires a trusted database-backed checkpointer and is deferred.

MLflow, real datasets, web UI, API or MCP exposure, deployment, and provider
routing also remain outside Day 20A.
