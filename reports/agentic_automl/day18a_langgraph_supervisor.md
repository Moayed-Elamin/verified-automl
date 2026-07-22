# Day 18A LangGraph Supervisor

## Checkpoint status

Day 18A adds a LangGraph supervisor over four independently compiled role
subgraphs. Parent and children all use the existing `GraphState` schema, so a
compiled child graph is registered directly as one node in the parent graph.
No wrapper function executes a role's internal stages.

The existing flat orchestration graph and Day 14E runner remain unchanged and
continue to provide the regression reference.

## Compiled roles

The supervisor coordinates these child graphs:

```text
Data:       START -> profile -> END
Feature:    START -> feature_engineering -> preprocess -> END
Training:   START -> search -> END
Evaluation: START -> candidate_evaluation -> baseline_evaluation -> decision -> END
```

Feature routes directly to `END` when feature engineering records an error.
Evaluation routes directly to `END` after the first candidate or baseline
evaluation error. These routes preserve the existing node behavior: the node
records the error, does not advance its stage, and returns its evidence.

## Supervisor routing

The normal role order is:

```text
Data -> Feature -> Training -> Evaluation
```

Retry crosses role boundaries. `decision_node` remains inside Evaluation and
is the only source of the `RETRY` verdict. The parent supervisor then invokes
the existing `retry_node` and routes directly back to Training:

```text
Evaluation(RETRY) -> supervisor retry -> Training -> Evaluation
```

Data and Feature do not rerun during this loop. `ACCEPT` and `STOP` terminate
the parent graph. Recorded stage errors, run-ID mismatches, and the unsupported
`awaiting_approval` stage terminate safely without creating a replacement
decision. A recursion limit of 30 remains as a final circuit breaker.

## Authority boundaries

- Existing orchestration nodes remain the only executors of profiling, feature
  engineering, preprocessing, search, evaluation, baseline, decision, and
  retry behavior.
- The supervisor selects the next role from existing stage, error, and decision
  evidence. It does not calculate metrics, alter estimator policy, consume a
  retry, or write a final decision.
- Candidate metrics and baseline metrics remain independently verified by the
  existing deterministic functions.
- Run IDs are checked before role dispatch and after search evidence exists.
- No LLM or external API participates in this checkpoint.

## Handoff audit

`GraphState` is intentionally unchanged so parent and child graphs share the
exact same schema. Typed `AgentHandoff` records are therefore reconstructed
after execution from authoritative `node_calls`, stages, errors, decisions,
attempt counts, and registered artifact evidence. The resulting
`SupervisorAudit` is JSON serializable and does not alter workflow authority.

## Validation boundary

Tests invoke each compiled role independently and exercise the complete parent
graph, early error termination, run-ID rejection, cross-role retry, retry
exhaustion, artifact preservation, audit serialization, and recursion limits.
Parity with the existing flat graph is asserted on the final decision, ROC AUC,
sample count, threshold, and complete baseline evidence. Secondary candidate
metrics such as log loss are not required to be bit-for-bit equal because the
existing FLAML search is time-bounded and may fit slightly different logistic
coefficients in separate runs.

## Deferred work

This checkpoint adds no real dataset, Claude reasoning, human approval,
tracking platform, API or MCP interface, deployment, adversarial testing, or
multi-provider infrastructure.
