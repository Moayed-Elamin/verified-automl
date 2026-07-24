"""Strict contracts for deterministic structured agent evaluation."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from typing import Any

from src.modeling.schemas import SerializableContract, coerce_enum

IDENTIFIER_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")


def _json_copy(value: Any, name: str) -> Any:
    copied = copy.deepcopy(value)
    try:
        json.dumps(copied, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be strict-JSON serializable.") from exc
    return copied


def _identifier(value: Any, name: str) -> str:
    candidate = str(value).strip()
    if not IDENTIFIER_PATTERN.fullmatch(candidate):
        raise ValueError(f"{name} must be a path-safe identifier.")
    return candidate


class SetupKind(str, Enum):
    METRIC_FIXTURE = "metric_fixture"
    HUMAN_REJECTION = "human_rejection"
    SEARCH_FAILURE = "search_failure"
    CANDIDATE_EVALUATION_FAILURE = "candidate_evaluation_failure"
    INVALID_PREPARED_SCHEMA = "invalid_prepared_schema"
    MISSING_TARGET = "missing_target"
    NON_FINITE_FEATURE = "non_finite_feature"
    TARGET_PROXY_LEAKAGE = "target_proxy_leakage"
    REAL_WORKFLOW = "real_workflow"


class EvaluationOutcome(str, Enum):
    COMPLETED = "completed"
    APPROVAL_REJECTED = "approval_rejected"
    NODE_RECORDED_FAILURE = "node_recorded_failure"
    VALIDATION_REJECTED = "validation_rejected"
    UNEXPECTED_EXCEPTION = "unexpected_exception"


class BatchStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"


class EvaluationFailureCode(str, Enum):
    DECISION_MISMATCH = "DECISION_MISMATCH"
    ROUTE_MISMATCH = "ROUTE_MISMATCH"
    APPROVAL_COUNT_MISMATCH = "APPROVAL_COUNT_MISMATCH"
    ATTEMPT_COUNT_MISMATCH = "ATTEMPT_COUNT_MISMATCH"
    RETRY_BUDGET_VIOLATION = "RETRY_BUDGET_VIOLATION"
    EVIDENCE_MISMATCH = "EVIDENCE_MISMATCH"
    ARTIFACT_AUTHORITY_VIOLATION = "ARTIFACT_AUTHORITY_VIOLATION"
    NONDETERMINISTIC_RESULT = "NONDETERMINISTIC_RESULT"
    UNEXPECTED_EXCEPTION = "UNEXPECTED_EXCEPTION"
    EXPECTED_FAILURE_NOT_OBSERVED = "EXPECTED_FAILURE_NOT_OBSERVED"


@dataclass(frozen=True)
class MetricFixture(SerializableContract):
    candidate_roc_auc: float
    baseline_roc_auc: float

    def __post_init__(self) -> None:
        for name in ("candidate_roc_auc", "baseline_roc_auc"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between zero and one.")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class ExpectedBehavior(SerializableContract):
    outcome: EvaluationOutcome | str
    supervisor_status: str | None
    final_decision: str | None
    node_calls: tuple[str, ...]
    approval_count: int
    attempt_count: int | None
    retries_used: int | None
    attempt_decisions: tuple[str, ...] = ()
    validation_code: str | None = None
    validation_field: str | None = None
    terminal_summary_required: bool = True
    model_artifacts_expected: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "outcome", coerce_enum(self.outcome, EvaluationOutcome, "outcome")
        )
        for name in ("approval_count", "attempt_count", "retries_used"):
            value = getattr(self, name)
            if value is None and name != "approval_count":
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
            object.__setattr__(self, name, int(value))
        object.__setattr__(self, "node_calls", tuple(map(str, self.node_calls)))
        object.__setattr__(
            self, "attempt_decisions", tuple(map(str, self.attempt_decisions))
        )


@dataclass(frozen=True)
class EvaluationCase(SerializableContract):
    case_id: str
    setup_kind: SetupKind | str
    minimum_improvement: float
    retry_budget: int
    approval_sequence: tuple[str, ...]
    expected: ExpectedBehavior
    metric_fixtures: tuple[MetricFixture, ...] = ()
    scenario_id: str | None = None
    injected_failure: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _identifier(self.case_id, "case_id"))
        object.__setattr__(
            self,
            "setup_kind",
            coerce_enum(self.setup_kind, SetupKind, "setup kind"),
        )
        if isinstance(self.retry_budget, bool) or self.retry_budget < 0:
            raise ValueError("retry_budget must be a non-negative integer.")
        if not isinstance(self.expected, ExpectedBehavior):
            raise TypeError("expected must be ExpectedBehavior.")
        if any(not isinstance(item, MetricFixture) for item in self.metric_fixtures):
            raise TypeError("metric_fixtures must contain MetricFixture values.")
        object.__setattr__(self, "retry_budget", int(self.retry_budget))
        object.__setattr__(self, "minimum_improvement", float(self.minimum_improvement))
        object.__setattr__(
            self, "approval_sequence", tuple(map(str, self.approval_sequence))
        )


@dataclass(frozen=True)
class ObservedBehavior(SerializableContract):
    repetition: int
    run_id: str
    repetition_root: str
    duration_seconds: float
    outcome: EvaluationOutcome | str
    summary: dict[str, Any] | None = None
    validation_issue: dict[str, Any] | None = None
    escaped_exception: dict[str, str] | None = None
    artifact_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.repetition, bool) or self.repetition < 1:
            raise ValueError("repetition must be a positive integer.")
        object.__setattr__(self, "repetition", int(self.repetition))
        object.__setattr__(self, "run_id", _identifier(self.run_id, "run_id"))
        object.__setattr__(
            self, "outcome", coerce_enum(self.outcome, EvaluationOutcome, "outcome")
        )
        if self.duration_seconds < 0:
            raise ValueError("duration_seconds must be non-negative.")
        for name in ("summary", "validation_issue", "escaped_exception"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _json_copy(value, name))
        object.__setattr__(
            self, "artifact_paths", tuple(map(str, self.artifact_paths))
        )


@dataclass(frozen=True)
class EvaluatorResult(SerializableContract):
    evaluator_name: str
    passed: bool
    message: str
    evidence_paths: tuple[str, ...] = ()
    failure_code: EvaluationFailureCode | str | None = None

    def __post_init__(self) -> None:
        if not str(self.evaluator_name).strip() or not str(self.message).strip():
            raise ValueError("evaluator_name and message must not be empty.")
        if self.passed and self.failure_code is not None:
            raise ValueError("passing evaluator results cannot have a failure code.")
        if not self.passed and self.failure_code is None:
            raise ValueError("failing evaluator results require a failure code.")
        if self.failure_code is not None:
            object.__setattr__(
                self,
                "failure_code",
                coerce_enum(
                    self.failure_code, EvaluationFailureCode, "evaluation failure code"
                ),
            )
        object.__setattr__(
            self, "evidence_paths", tuple(map(str, self.evidence_paths))
        )


@dataclass(frozen=True)
class EvaluationFailure(SerializableContract):
    code: EvaluationFailureCode | str
    evaluator: str
    message: str
    evidence_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "code",
            coerce_enum(self.code, EvaluationFailureCode, "evaluation failure code"),
        )
        object.__setattr__(
            self, "evidence_paths", tuple(map(str, self.evidence_paths))
        )


@dataclass(frozen=True)
class CaseEvaluationResult(SerializableContract):
    case: EvaluationCase
    observations: tuple[ObservedBehavior, ...]
    evaluator_results: tuple[EvaluatorResult, ...]
    consistency_result: EvaluatorResult
    failures: tuple[EvaluationFailure, ...]
    passed: bool


@dataclass(frozen=True)
class BatchEvaluationReport(SerializableContract):
    evaluation_id: str
    status: BatchStatus | str
    policy: dict[str, Any]
    totals: dict[str, Any]
    evaluator_aggregates: dict[str, Any]
    failure_code_counts: dict[str, int]
    case_results: tuple[CaseEvaluationResult, ...]
    report_path: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "evaluation_id", _identifier(self.evaluation_id, "evaluation_id")
        )
        object.__setattr__(
            self, "status", coerce_enum(self.status, BatchStatus, "batch status")
        )
        for name in ("policy", "totals", "evaluator_aggregates"):
            object.__setattr__(self, name, _json_copy(getattr(self, name), name))
        json.dumps(self.to_dict(), allow_nan=False)
