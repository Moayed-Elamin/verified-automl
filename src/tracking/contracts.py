"""Typed, JSON-safe contracts for passive Day 20B experiment tracking."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from typing import Any, Protocol

from src.agents.approvals import ApprovalRequest, ApprovalRunStatus
from src.modeling.schemas import SerializableContract, coerce_enum


class TrackingStatus(str, Enum):
    """Outcome of the optional MLflow boundary."""

    DISABLED = "disabled"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class TrackingError(SerializableContract):
    """One structured failure at a named tracking boundary stage."""

    stage: str
    exception_type: str
    message: str
    attempt: int | None = None

    def __post_init__(self) -> None:
        for name in ("stage", "exception_type", "message"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"{name} must not be empty.")
            object.__setattr__(self, name, value)
        if self.attempt is not None:
            if isinstance(self.attempt, bool) or not isinstance(self.attempt, Integral):
                raise ValueError("attempt must be an integer greater than or equal to one.")
            if int(self.attempt) < 1:
                raise ValueError("attempt must be an integer greater than or equal to one.")
            object.__setattr__(self, "attempt", int(self.attempt))


@dataclass(frozen=True)
class TrackingRunReference(SerializableContract):
    """MLflow identity for one parent or child run."""

    mlflow_run_id: str
    experiment_id: str
    artifact_uri: str
    lifecycle_status: str

    def __post_init__(self) -> None:
        for name in (
            "mlflow_run_id",
            "experiment_id",
            "artifact_uri",
            "lifecycle_status",
        ):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"{name} must not be empty.")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class TrackingAttemptReference(SerializableContract):
    """Nested MLflow run associated with one approved modeling attempt."""

    attempt: int
    run: TrackingRunReference
    parent_mlflow_run_id: str

    def __post_init__(self) -> None:
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, Integral):
            raise ValueError("attempt must be an integer greater than or equal to one.")
        if int(self.attempt) < 1:
            raise ValueError("attempt must be an integer greater than or equal to one.")
        object.__setattr__(self, "attempt", int(self.attempt))
        if not isinstance(self.run, TrackingRunReference):
            raise TypeError("run must be a TrackingRunReference.")
        parent_id = str(self.parent_mlflow_run_id).strip()
        if not parent_id:
            raise ValueError("parent_mlflow_run_id must not be empty.")
        object.__setattr__(self, "parent_mlflow_run_id", parent_id)


@dataclass(frozen=True)
class TrackingAudit(SerializableContract):
    """Complete optional-tracking outcome for one project run."""

    run_id: str
    status: TrackingStatus | str
    enabled: bool
    tracking_uri: str | None
    experiment_name: str
    experiment_id: str | None = None
    parent_run: TrackingRunReference | None = None
    attempt_runs: list[TrackingAttemptReference] = field(default_factory=list)
    errors: list[TrackingError] = field(default_factory=list)

    def __post_init__(self) -> None:
        run_id = str(self.run_id).strip()
        if not run_id:
            raise ValueError("run_id must not be empty.")
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(
            self, "status", coerce_enum(self.status, TrackingStatus, "tracking status")
        )
        object.__setattr__(self, "enabled", bool(self.enabled))
        experiment_name = str(self.experiment_name).strip()
        if not experiment_name:
            raise ValueError("experiment_name must not be empty.")
        object.__setattr__(self, "experiment_name", experiment_name)
        if self.tracking_uri is not None:
            object.__setattr__(self, "tracking_uri", str(self.tracking_uri))
        if self.experiment_id is not None:
            object.__setattr__(self, "experiment_id", str(self.experiment_id))
        if self.parent_run is not None and not isinstance(
            self.parent_run, TrackingRunReference
        ):
            raise TypeError("parent_run must be a TrackingRunReference or None.")
        if any(not isinstance(item, TrackingAttemptReference) for item in self.attempt_runs):
            raise TypeError("attempt_runs must contain TrackingAttemptReference values.")
        if any(not isinstance(item, TrackingError) for item in self.errors):
            raise TypeError("errors must contain TrackingError values.")
        attempts = [item.attempt for item in self.attempt_runs]
        if attempts != sorted(set(attempts)):
            raise ValueError("attempt_runs must be unique and ordered by attempt.")
        if self.status is TrackingStatus.DISABLED:
            if self.enabled or self.parent_run is not None or self.attempt_runs or self.errors:
                raise ValueError("disabled tracking cannot contain runs or errors.")
        elif not self.enabled:
            raise ValueError("completed or failed tracking must be enabled.")
        if self.status is TrackingStatus.COMPLETED and (
            self.parent_run is None or self.errors
        ):
            raise ValueError("completed tracking requires a parent run and no errors.")
        if self.status is TrackingStatus.FAILED and not self.errors:
            raise ValueError("failed tracking requires at least one error.")


@dataclass(frozen=True)
class TrackedApprovalResult(SerializableContract):
    """Authoritative approval evidence plus its passive tracking outcome."""

    run_id: str
    supervisor_status: str
    approval_status: str
    final_decision: str | None
    approval_summary: dict[str, Any]
    tracking_status: TrackingStatus | str
    tracking_audit: TrackingAudit
    tracking_summary_path: str

    def __post_init__(self) -> None:
        summary = copy.deepcopy(self.approval_summary)
        try:
            json.dumps(summary)
        except (TypeError, ValueError) as exc:
            raise TypeError("approval_summary must be JSON-serializable.") from exc
        run_id = str(self.run_id).strip()
        if not run_id or summary.get("run_id") != run_id:
            raise ValueError("run_id must match the authoritative approval summary.")
        for name in ("supervisor_status", "approval_status"):
            value = str(getattr(self, name)).strip()
            if not value or summary.get(name) != value:
                raise ValueError(f"{name} must match the authoritative approval summary.")
            object.__setattr__(self, name, value)
        if summary.get("final_decision") != self.final_decision:
            raise ValueError(
                "final_decision must match the authoritative approval summary."
            )
        status = coerce_enum(self.tracking_status, TrackingStatus, "tracking status")
        if not isinstance(self.tracking_audit, TrackingAudit):
            raise TypeError("tracking_audit must be a TrackingAudit.")
        if self.tracking_audit.run_id != run_id or self.tracking_audit.status is not status:
            raise ValueError("tracking audit identity and status must match the result.")
        path = str(self.tracking_summary_path).strip()
        if not path:
            raise ValueError("tracking_summary_path must not be empty.")
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "approval_summary", summary)
        object.__setattr__(self, "tracking_status", status)
        object.__setattr__(self, "tracking_summary_path", path)


@dataclass(frozen=True)
class TrackedApprovalRunEvent(SerializableContract):
    """Start/resume result for the tracked approval session."""

    run_id: str
    status: ApprovalRunStatus | str
    approval_request: ApprovalRequest | None = None
    result: TrackedApprovalResult | None = None

    def __post_init__(self) -> None:
        run_id = str(self.run_id).strip()
        if not run_id:
            raise ValueError("run_id must not be empty.")
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(
            self,
            "status",
            coerce_enum(self.status, ApprovalRunStatus, "approval run status"),
        )
        if self.status is ApprovalRunStatus.AWAITING_APPROVAL:
            if self.approval_request is None or self.result is not None:
                raise ValueError("awaiting events require a request and no result.")
        elif self.approval_request is not None or self.result is None:
            raise ValueError("terminal events require a result and no request.")


class ExperimentTracker(Protocol):
    """Injectable terminal-only tracking boundary."""

    def track(self, summary: Mapping[str, Any]) -> TrackingAudit:
        """Track one authoritative terminal approval summary."""


def disabled_tracking_audit(run_id: str, experiment_name: str) -> TrackingAudit:
    """Build the deterministic no-MLflow outcome."""
    return TrackingAudit(
        run_id=run_id,
        status=TrackingStatus.DISABLED,
        enabled=False,
        tracking_uri=None,
        experiment_name=experiment_name,
    )
