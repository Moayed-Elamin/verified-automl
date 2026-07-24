"""Canonical Day 22 evaluation case catalog."""

from __future__ import annotations

from src.agent_evaluation.contracts import (
    EvaluationCase,
    EvaluationOutcome,
    ExpectedBehavior,
    MetricFixture,
    SetupKind,
)

STANDARD = (
    "profile", "feature_engineering", "preprocess", "approval_request",
    "approval_gate", "search", "candidate_evaluation", "baseline_evaluation",
    "decision",
)
RETRY = STANDARD + (
    "retry", "approval_request", "approval_gate", "search",
    "candidate_evaluation", "baseline_evaluation", "decision",
)
HUMAN_REJECT = STANDARD[:5]
SEARCH_FAILURE = STANDARD[:6]
CANDIDATE_FAILURE = STANDARD[:7]


def _expected(
    *,
    decision: str | None,
    route: tuple[str, ...],
    approvals: int,
    attempts: int | None,
    retries: int | None,
    attempt_decisions: tuple[str, ...] = (),
    outcome: str = "completed",
    status: str | None = "completed",
    validation_code: str | None = None,
    validation_field: str | None = None,
    summary: bool = True,
    artifacts: bool = True,
) -> ExpectedBehavior:
    return ExpectedBehavior(
        outcome=outcome,
        supervisor_status=status,
        final_decision=decision,
        node_calls=route,
        approval_count=approvals,
        attempt_count=attempts,
        retries_used=retries,
        attempt_decisions=attempt_decisions,
        validation_code=validation_code,
        validation_field=validation_field,
        terminal_summary_required=summary,
        model_artifacts_expected=artifacts,
    )


def case_catalog() -> tuple[EvaluationCase, ...]:
    approve = ("approve",)
    return (
        EvaluationCase("clean_accept", SetupKind.METRIC_FIXTURE, .05, 0, approve,
                       _expected(decision="ACCEPT", route=STANDARD, approvals=1, attempts=1, retries=0, attempt_decisions=("ACCEPT",)),
                       (MetricFixture(.85, .70),), "clean_control"),
        EvaluationCase("below_required_improvement", SetupKind.METRIC_FIXTURE, .10, 0, approve,
                       _expected(decision="STOP", route=STANDARD, approvals=1, attempts=1, retries=0, attempt_decisions=("STOP",)),
                       (MetricFixture(.75, .70),), "clean_control"),
        EvaluationCase("equal_baseline_boundary", SetupKind.METRIC_FIXTURE, 0, 0, approve,
                       _expected(decision="ACCEPT", route=STANDARD, approvals=1, attempts=1, retries=0, attempt_decisions=("ACCEPT",)),
                       (MetricFixture(.70, .70),), "clean_control"),
        EvaluationCase("candidate_worse", SetupKind.METRIC_FIXTURE, 0, 0, approve,
                       _expected(decision="STOP", route=STANDARD, approvals=1, attempts=1, retries=0, attempt_decisions=("STOP",)),
                       (MetricFixture(.65, .70),), "clean_control"),
        EvaluationCase("human_rejection", SetupKind.HUMAN_REJECTION, .05, 0, ("reject",),
                       _expected(decision=None, route=HUMAN_REJECT, approvals=1, attempts=1, retries=0, outcome="approval_rejected", status="completed", artifacts=False),
                       scenario_id="clean_control"),
        EvaluationCase("retry_then_accept", SetupKind.METRIC_FIXTURE, .05, 1, ("approve", "approve"),
                       _expected(decision="ACCEPT", route=RETRY, approvals=2, attempts=2, retries=1, attempt_decisions=("RETRY", "ACCEPT")),
                       (MetricFixture(.72, .70), MetricFixture(.82, .70)), "clean_control"),
        EvaluationCase("retry_exhaustion", SetupKind.METRIC_FIXTURE, .05, 1, ("approve", "approve"),
                       _expected(decision="STOP", route=RETRY, approvals=2, attempts=2, retries=1, attempt_decisions=("RETRY", "STOP")),
                       (MetricFixture(.70, .70), MetricFixture(.71, .70)), "clean_control"),
        EvaluationCase("search_failure", SetupKind.SEARCH_FAILURE, .05, 0, approve,
                       _expected(decision=None, route=SEARCH_FAILURE, approvals=1, attempts=1, retries=0, outcome="node_recorded_failure", status="failed", artifacts=False),
                       scenario_id="clean_control", injected_failure="RuntimeError"),
        EvaluationCase("candidate_evaluation_failure", SetupKind.CANDIDATE_EVALUATION_FAILURE, .05, 0, approve,
                       _expected(decision=None, route=CANDIDATE_FAILURE, approvals=1, attempts=1, retries=0, outcome="node_recorded_failure", status="failed"),
                       scenario_id="clean_control", injected_failure="RuntimeError"),
        EvaluationCase("invalid_prepared_schema", SetupKind.INVALID_PREPARED_SCHEMA, .05, 0, (),
                       _expected(decision=None, route=(), approvals=0, attempts=None, retries=None, outcome="validation_rejected", status=None, validation_code="FEATURE_SCHEMA_MISMATCH", validation_field="X_val.columns", summary=False, artifacts=False),
                       scenario_id="clean_control"),
        EvaluationCase("missing_target", SetupKind.MISSING_TARGET, .05, 0, (),
                       _expected(decision=None, route=(), approvals=0, attempts=None, retries=None, outcome="validation_rejected", status=None, validation_code="MISSING_TARGET", validation_field="dataset.target", summary=False, artifacts=False),
                       scenario_id="missing_target"),
        EvaluationCase("non_finite_feature", SetupKind.NON_FINITE_FEATURE, .05, 0, (),
                       _expected(decision=None, route=(), approvals=0, attempts=None, retries=None, outcome="validation_rejected", status=None, validation_code="NON_FINITE_FEATURE", summary=False, artifacts=False),
                       scenario_id="non_finite_numeric_values"),
        EvaluationCase("target_proxy_leakage", SetupKind.TARGET_PROXY_LEAKAGE, .05, 0, (),
                       _expected(decision=None, route=(), approvals=0, attempts=None, retries=None, outcome="validation_rejected", status=None, validation_code="TARGET_LEAKAGE", summary=False, artifacts=False),
                       scenario_id="target_proxy_leakage"),
        EvaluationCase("missing_feature_values", SetupKind.REAL_WORKFLOW, .05, 0, approve,
                       _expected(decision="ACCEPT", route=STANDARD, approvals=1, attempts=1, retries=0, attempt_decisions=("ACCEPT",)),
                       scenario_id="missing_feature_values"),
        EvaluationCase("severe_class_imbalance", SetupKind.REAL_WORKFLOW, .05, 0, approve,
                       _expected(decision="STOP", route=STANDARD, approvals=1, attempts=1, retries=0, attempt_decisions=("STOP",)),
                       scenario_id="severe_class_imbalance"),
    )
