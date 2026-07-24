"""Strict contracts for the Day 25 unseen-dataset evaluation."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.modeling.schemas import SerializableContract


def _strict_copy(value: Any, field_name: str) -> Any:
    copied = copy.deepcopy(value)
    try:
        json.dumps(copied, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{field_name} must be strict-JSON serializable.") from exc
    return copied


class Day25Status(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class CheckResult(SerializableContract):
    """One evidence-backed system-correctness check."""

    name: str
    passed: bool
    message: str
    evidence_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("name", "message"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"{name} must not be empty.")
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "evidence_paths", tuple(str(item) for item in self.evidence_paths)
        )


@dataclass(frozen=True)
class RepetitionDifference(SerializableContract):
    """One non-normalized difference between two repetitions."""

    path: str
    repetition_1: Any
    repetition_2: Any

    def __post_init__(self) -> None:
        path = str(self.path).strip()
        if not path.startswith("/"):
            raise ValueError("path must be a JSON Pointer.")
        object.__setattr__(self, "path", path)
        object.__setattr__(
            self, "repetition_1", _strict_copy(self.repetition_1, "repetition_1")
        )
        object.__setattr__(
            self, "repetition_2", _strict_copy(self.repetition_2, "repetition_2")
        )


@dataclass(frozen=True)
class RunObservation(SerializableContract):
    """Raw evidence captured for one real supervisor execution."""

    repetition: int
    run_id: str
    repetition_root: str
    duration_seconds: float
    approval_request: dict[str, Any] | None
    summary: dict[str, Any] | None
    validation_issue: dict[str, Any] | None
    escaped_exception: dict[str, str] | None
    artifact_paths: tuple[str, ...]
    independent_evaluation: dict[str, Any] | None
    computed_improvement: float | None
    expected_decision: str | None
    checks: tuple[CheckResult, ...]
    system_correctness: bool

    def __post_init__(self) -> None:
        if self.repetition not in (1, 2):
            raise ValueError("repetition must be one or two.")
        if not str(self.run_id).strip() or not str(self.repetition_root).strip():
            raise ValueError("run_id and repetition_root must not be empty.")
        if self.duration_seconds < 0:
            raise ValueError("duration_seconds must be non-negative.")
        for name in (
            "approval_request",
            "summary",
            "validation_issue",
            "escaped_exception",
            "independent_evaluation",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _strict_copy(value, name))
        if any(not isinstance(item, CheckResult) for item in self.checks):
            raise TypeError("checks must contain CheckResult values.")
        if bool(self.system_correctness) is not all(item.passed for item in self.checks):
            raise ValueError("system_correctness must equal the aggregate check result.")
        object.__setattr__(
            self, "artifact_paths", tuple(str(item) for item in self.artifact_paths)
        )


@dataclass(frozen=True)
class Day25EvaluationReport(SerializableContract):
    """Authoritative aggregate report for the two-run Adult evaluation."""

    evaluation_id: str
    status: Day25Status | str
    system_correctness: bool
    reproducibility: bool
    dataset: dict[str, Any]
    target_mapping: dict[str, int]
    split: dict[str, Any]
    policy: dict[str, Any]
    observations: tuple[RunObservation, ...]
    differences: tuple[RepetitionDifference, ...]
    report_path: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not str(self.evaluation_id).strip() or not str(self.report_path).strip():
            raise ValueError("evaluation_id and report_path must not be empty.")
        status = self.status if isinstance(self.status, Day25Status) else Day25Status(self.status)
        if len(self.observations) != 2:
            raise ValueError("observations must contain exactly two repetitions.")
        if any(not isinstance(item, RunObservation) for item in self.observations):
            raise TypeError("observations must contain RunObservation values.")
        if any(not isinstance(item, RepetitionDifference) for item in self.differences):
            raise TypeError("differences must contain RepetitionDifference values.")
        expected_correctness = all(item.system_correctness for item in self.observations)
        if self.system_correctness is not expected_correctness:
            raise ValueError("system_correctness must match both observations.")
        if self.reproducibility is bool(self.differences):
            raise ValueError("reproducibility must be true exactly when differences are empty.")
        expected_status = (
            Day25Status.COMPLETED
            if self.system_correctness and self.reproducibility
            else Day25Status.FAILED
        )
        if status is not expected_status:
            raise ValueError("status must match correctness and reproducibility.")
        for name in ("dataset", "target_mapping", "split", "policy"):
            object.__setattr__(self, name, _strict_copy(getattr(self, name), name))
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "warnings", tuple(str(item) for item in self.warnings))
        json.dumps(self.to_dict(), allow_nan=False)
