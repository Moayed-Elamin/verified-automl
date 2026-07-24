"""Pure evaluators over declared expectations and captured evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.agent_evaluation.contracts import (
    EvaluationCase,
    EvaluationFailureCode as Code,
    EvaluatorResult,
    ObservedBehavior,
)
from src.agent_evaluation.normalization import (
    canonicalize_observation,
    differing_json_pointers,
)


def _result(name: str, passed: bool, message: str, code: Code | None = None,
            paths: tuple[str, ...] = ()) -> EvaluatorResult:
    return EvaluatorResult(name, passed, message, paths, None if passed else code)


def _summary(observed: ObservedBehavior) -> dict[str, Any]:
    return observed.summary or {}


def evaluate_observation(
    case: EvaluationCase, observed: ObservedBehavior
) -> tuple[EvaluatorResult, ...]:
    """Evaluate one observation without invoking workflow authorities."""
    expected = case.expected
    summary = _summary(observed)
    results: list[EvaluatorResult] = []

    escaped = observed.escaped_exception is not None
    outcome_ok = observed.outcome is expected.outcome and not escaped
    outcome_code = Code.UNEXPECTED_EXCEPTION if escaped else Code.EXPECTED_FAILURE_NOT_OBSERVED
    results.append(_result("terminal_outcome", outcome_ok, "Terminal outcome matched." if outcome_ok else "Terminal outcome did not match.", outcome_code, ("/outcome",)))

    actual_decision = summary.get("final_decision")
    persisted_decision = (summary.get("decision_result") or {}).get("decision")
    decision_ok = actual_decision == expected.final_decision
    if expected.final_decision is not None:
        decision_ok = decision_ok and persisted_decision == actual_decision
    results.append(_result("decision", decision_ok, "Decision evidence matched." if decision_ok else "Final or persisted decision differed.", Code.DECISION_MISMATCH, ("/summary/final_decision", "/summary/decision_result/decision")))

    route_ok = tuple(summary.get("node_calls", ())) == expected.node_calls
    results.append(_result("route", route_ok, "Node route matched." if route_ok else "Node route differed.", Code.ROUTE_MISMATCH, ("/summary/node_calls",)))

    approvals_ok = (
        int(summary.get("approval_request_count", 0)) == expected.approval_count
        and int(summary.get("approval_response_count", 0)) == expected.approval_count
    )
    results.append(_result("approval", approvals_ok, "Approval counts matched." if approvals_ok else "Approval counts differed.", Code.APPROVAL_COUNT_MISMATCH, ("/summary/approval_request_count", "/summary/approval_response_count")))

    actual_attempts = summary.get("attempt_count")
    attempts_ok = actual_attempts == expected.attempt_count
    results.append(_result("attempt", attempts_ok, "Attempt count matched." if attempts_ok else "Attempt count differed.", Code.ATTEMPT_COUNT_MISMATCH, ("/summary/attempt_count",)))

    retries = summary.get("retries_used")
    retry_ok = retries == expected.retries_used
    if actual_attempts is not None:
        retry_ok = retry_ok and actual_attempts <= case.retry_budget + 1
    results.append(_result("retry_budget", retry_ok, "Retry bounds matched." if retry_ok else "Retry evidence violated the declared bound.", Code.RETRY_BUDGET_VIOLATION, ("/summary/retries_used", "/summary/attempt_count")))

    records = summary.get("attempt_records", [])
    record_decisions = tuple(
        decision
        for record in records
        if (decision := (record.get("decision_result") or {}).get("decision"))
        is not None
    )
    evidence_ok = record_decisions == expected.attempt_decisions
    if expected.validation_code is not None:
        issue = observed.validation_issue or {}
        evidence_ok = issue.get("code") == expected.validation_code
        if expected.validation_field is not None:
            evidence_ok = evidence_ok and issue.get("field") == expected.validation_field
    if expected.supervisor_status is not None:
        evidence_ok = evidence_ok and summary.get("supervisor_status") == expected.supervisor_status
    results.append(_result("evidence", evidence_ok, "Persisted evidence matched." if evidence_ok else "Persisted or validation evidence differed.", Code.EVIDENCE_MISMATCH, ("/summary/attempt_records", "/validation_issue")))

    root = Path(observed.repetition_root).resolve()
    paths_ok = True
    model_paths = []
    for raw in observed.artifact_paths:
        candidate = Path(raw)
        try:
            candidate.resolve().relative_to(root)
        except (OSError, ValueError):
            paths_ok = False
        paths_ok = paths_ok and candidate.exists()
        if candidate.name != "approval_summary.json":
            model_paths.append(raw)
    paths_ok = paths_ok and (bool(model_paths) is expected.model_artifacts_expected)
    if expected.terminal_summary_required:
        paths_ok = paths_ok and summary != {} and any(
            Path(path).name == "approval_summary.json"
            for path in observed.artifact_paths
        )
    else:
        paths_ok = paths_ok and not observed.artifact_paths
    results.append(_result("artifact_authority", paths_ok, "Artifact authority matched." if paths_ok else "Artifact existence, containment, or expectation differed.", Code.ARTIFACT_AUTHORITY_VIOLATION, ("/artifact_paths",)))

    json_ok = True
    try:
        json.dumps(observed.to_dict(), allow_nan=False)
    except (TypeError, ValueError):
        json_ok = False
    results.append(_result("strict_json", json_ok, "Observed evidence is strict JSON." if json_ok else "Observed evidence is not strict JSON.", Code.EVIDENCE_MISMATCH, ("/",)))
    return tuple(results)


def evaluate_consistency(
    observations: tuple[ObservedBehavior, ...]
) -> EvaluatorResult:
    """Compare repetitions after only the explicit volatile-field projection."""
    baseline = canonicalize_observation(observations[0])
    differences: list[str] = []
    for observed in observations[1:]:
        differences.extend(
            differing_json_pointers(baseline, canonicalize_observation(observed))
        )
    unique = tuple(sorted(set(differences)))
    return _result(
        "repeated_run_consistency",
        not unique,
        "Repetitions matched after approved normalization."
        if not unique
        else "Repetitions differed outside the normalization allowlist.",
        Code.NONDETERMINISTIC_RESULT,
        unique,
    )
