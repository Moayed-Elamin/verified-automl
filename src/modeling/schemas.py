"""Serializable modeling contract objects.

These structures describe model-search inputs, search outputs, verified metrics,
baselines, and accept/retry/stop decisions. They intentionally contain no model
training or metric-computation logic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any
from uuid import uuid4


class TaskType(str, Enum):
    """Supported modeling task types."""

    BINARY_CLASSIFICATION = "binary_classification"


class MetricName(str, Enum):
    """Metric identifiers supported by the modeling contract."""

    ROC_AUC = "roc_auc"
    PR_AUC = "pr_auc"
    LOG_LOSS = "log_loss"
    PRECISION = "precision"
    RECALL = "recall"
    F1 = "f1"


class SearchStatus(str, Enum):
    """Lifecycle state for a model-search result."""

    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"


class BaselineType(str, Enum):
    """Baseline families used for metric comparison."""

    MAJORITY_CLASS = "majority_class"
    STRATIFIED_RANDOM = "stratified_random"


class Decision(str, Enum):
    """Allowed accept/retry/stop outcomes."""

    ACCEPT = "ACCEPT"
    RETRY = "RETRY"
    STOP = "STOP"


def _coerce_enum(value: Any, enum_type: type[Enum], field_name: str) -> Enum:
    """Convert strings to enums while producing narrow validation errors."""
    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(value)
    except ValueError as exc:
        allowed = ", ".join(member.value for member in enum_type)
        raise ValueError(
            f"Unsupported {field_name} {value!r}. Supported values: {allowed}."
        ) from exc


def _validate_probability(field_name: str, value: float | None) -> None:
    """Validate probability-like fields when they are present."""
    if value is None:
        return
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{field_name} must be between 0 and 1 inclusive.")


def _validate_2x2_confusion_matrix(matrix: list[list[int]]) -> None:
    """Validate the binary-classification confusion-matrix shape."""
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("confusion_matrix must be a 2x2 matrix for binary classification.")


def _jsonable(value: Any) -> Any:
    """Convert dataclasses and enums into JSON-serializable Python objects."""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {item.name: _jsonable(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class SerializableContract:
    """Mixin for dictionary and JSON serialization."""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary representation."""
        return _jsonable(self)

    def to_json(self, *, indent: int | None = None) -> str:
        """Return a JSON string representation."""
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class SearchConfig(SerializableContract):
    """Configuration for a binary-classification model search."""

    task: TaskType | str = TaskType.BINARY_CLASSIFICATION
    primary_metric: MetricName | str = MetricName.ROC_AUC
    time_budget_seconds: float = 60.0
    estimator_allowlist: list[str] = field(default_factory=list)
    random_seed: int = 42
    run_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        self.task = _coerce_enum(self.task, TaskType, "task")
        if self.task != TaskType.BINARY_CLASSIFICATION:
            raise ValueError("Only binary_classification is supported.")
        self.primary_metric = _coerce_enum(self.primary_metric, MetricName, "primary_metric")
        if self.time_budget_seconds <= 0:
            raise ValueError("time_budget_seconds must be positive.")
        self.estimator_allowlist = [str(estimator) for estimator in self.estimator_allowlist]
        self.random_seed = int(self.random_seed)
        self.run_id = str(self.run_id)


@dataclass
class SearchResult(SerializableContract):
    """Result produced by a model-search run."""

    run_id: str
    selected_estimator: str | None = None
    best_config: dict[str, Any] = field(default_factory=dict)
    runtime_seconds: float = 0.0
    prediction_artifact_path: str | None = None
    label_artifact_path: str | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    status: SearchStatus | str = SearchStatus.COMPLETED

    def __post_init__(self) -> None:
        self.run_id = str(self.run_id)
        self.status = _coerce_enum(self.status, SearchStatus, "status")
        if self.runtime_seconds < 0:
            raise ValueError("runtime_seconds must be non-negative.")
        self.warnings = [str(warning) for warning in self.warnings]
        self.errors = [str(error) for error in self.errors]


@dataclass
class EvaluationResult(SerializableContract):
    """Verified metric bundle for binary classification."""

    sample_count: int
    positive_class_rate: float | None = None
    roc_auc: float | None = None
    pr_auc: float | None = None
    log_loss: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    confusion_matrix: list[list[int]] = field(default_factory=lambda: [[0, 0], [0, 0]])
    threshold: float = 0.5
    valid: bool = False
    errors: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.sample_count < 0:
            raise ValueError("sample_count must be non-negative.")
        _validate_probability("positive_class_rate", self.positive_class_rate)
        _validate_probability("threshold", self.threshold)
        _validate_2x2_confusion_matrix(self.confusion_matrix)
        self.errors = [str(error) for error in self.errors]


@dataclass
class BaselineResult(SerializableContract):
    """Baseline metric bundle used for candidate comparison."""

    baseline_type: BaselineType | str
    verified_metrics: EvaluationResult

    def __post_init__(self) -> None:
        self.baseline_type = _coerce_enum(self.baseline_type, BaselineType, "baseline_type")
        if not isinstance(self.verified_metrics, EvaluationResult):
            raise TypeError("verified_metrics must be an EvaluationResult.")


@dataclass
class DecisionResult(SerializableContract):
    """Decision contract for model-search outcomes."""

    decision: Decision | str
    reason: str
    candidate_metric: float | None
    baseline_metric: float | None
    minimum_improvement: float
    retries_remaining: int

    def __post_init__(self) -> None:
        self.decision = _coerce_enum(self.decision, Decision, "decision")
        self.reason = str(self.reason)
        if self.retries_remaining < 0:
            raise ValueError("retries_remaining must be non-negative.")
