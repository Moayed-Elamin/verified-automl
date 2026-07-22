# Day 19A: Evidence-Grounded Multi-Agent Reports

## Checkpoint

Day 19A adds deterministic, typed advisory reports over the authoritative Day
18B supervisor summary. It does not execute or alter profiling, feature work,
model search, evaluation, baseline comparison, retry routing, or decisions.

## Report Shape

Every `SupervisorRunReport` contains exactly four `AgentReport` values in this
order:

1. Data Agent
2. Feature Agent
3. Training Agent
4. Evaluation Agent

There is one report per role, never one report per handoff. Each role report has
an ordered `invocations` list reconstructed from the Day 18A handoff audit. A
normal run has one invocation per role. A retry adds invocation records to the
existing Training and Evaluation reports. A role that never ran has status
`not_executed`, no invocations, and no invented evidence.

## Typed Contracts

`src/agents/reports.py` defines:

- `EvidenceReference`: a resolved summary path and its JSON-safe value.
- `ReportStatement`: a grounded fact, warning, error, or recommendation.
- `AgentInvocationReport`: one handoff-backed role invocation and attempt.
- `AgentReport`: one aggregate report for one of the four roles.
- `SupervisorRunReport`: the complete four-role projection.
- `ReportStatus` and `StatementKind`: bounded report classifications.

All statements require at least one evidence reference. The overall contract
rejects missing, duplicate, or out-of-order role reports.

## Evidence Ownership

Evidence paths are resolved against the supplied Day 18B summary and checked
against a role-specific allowlist. Indexed handoff evidence is also checked to
ensure that the referenced handoff belongs to the requesting role.

Key ownership boundaries include:

- Data: dataset dimensions, target, profile warnings and errors.
- Feature: original, engineered, validation, and final model feature boundaries;
  feature and preprocessing warnings and errors.
- Training: policy, search configuration and result, retry counters, search
  warnings and errors, and `artifact_paths.search`.
- Evaluation: candidate, baseline, decision evidence, evaluation errors, and
  `artifact_paths.baseline_evaluation`.

Missing artifacts remain findings of the role that owns their registry key. A
missing search artifact appears only in the Training report. A missing baseline
artifact appears only in the Evaluation report. No role-agnostic missing-file
finding is generated.

## Fixed Recommendation Rules

Recommendations are generated only by these explicit process rules:

1. A role-owned stage error recommends resolving the recorded error before a
   new run.
2. A role-owned stage warning recommends reviewing the warning before the next
   run. Run-level runtime warnings use the same review-before-next-run rule.
3. Multiple Training invocations recommend comparing configurations and
   artifacts before changing a future search policy.
4. An exhausted nonzero retry budget recommends choosing bounded search and
   retry budgets explicitly if another run is approved.
5. A missing registered artifact recommends restoring or regenerating that
   role-owned evidence before audit use.
6. Invalid candidate or baseline evidence recommends resolving the recorded
   evaluation evidence errors before another run.
7. No recommendation is emitted when no fixed rule applies.

These rules cannot recommend `ACCEPT`, `RETRY`, or `STOP`; characterize a final
decision as correct or incorrect; propose a replacement decision; or bypass the
deterministic gate. `final_decision` is copied only as an authoritative fact.

## Runnable Interface

`scripts/run_agent_reports.py` exposes:

```python
run_agent_reports(
    artifact_root="artifacts",
    run_id=None,
    time_budget_seconds=3.0,
    retry_budget=0,
    minimum_improvement=0.0,
)
```

The runner validates inputs, rejects an existing report directory, invokes
`run_agent_supervisor()` exactly once, builds the typed report, and writes:

```text
artifacts/agentic_automl/agent_reports/<run_id>/agent_report.json
```

The command-line interface prints the identical JSON payload. Generated IDs use
`day19a-<12 hex>`.

## Authority Boundary

The report layer is a pure evidence projection. It does not recompute metrics,
read prediction arrays, rerun search, invoke the supervisor during report
construction, or alter any source summary value. Final-attempt modeling evidence
remains final-attempt evidence; it is not attributed retroactively to earlier
retry attempts.

## Deferred Work

Claude and other LLM calls, free-form explanations, credentials, CSV ingestion,
real customer data, human approval, MLflow, API or MCP interfaces, deployment,
adversarial testing, and provider infrastructure remain outside this checkpoint.
