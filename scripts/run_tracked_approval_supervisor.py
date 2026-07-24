"""Run Day 20A approval and optionally track its terminal evidence in MLflow."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_approval_supervisor import (
    ApprovalSupervisorSession,
    _prompt_for_decision,
    create_approval_supervisor_session,
)
from scripts.run_orchestration_graph import (
    DEFAULT_MINIMUM_IMPROVEMENT,
    DEFAULT_RETRY_BUDGET,
    DEFAULT_TIME_BUDGET_SECONDS,
    _validate_minimum_improvement,
    _validate_retry_budget,
    _validate_run_id,
    _validate_time_budget,
)
from src.agents.approvals import (
    ApprovalResponse,
    ApprovalRunEvent,
    ApprovalRunStatus,
)
from src.budget.contracts import BudgetPolicy
from src.tracking.contracts import (
    ExperimentTracker,
    TrackedApprovalResult,
    TrackedApprovalRunEvent,
    TrackingAudit,
    TrackingError,
    TrackingStatus,
    disabled_tracking_audit,
)
from src.tracking.mlflow_adapter import DEFAULT_EXPERIMENT_NAME, MlflowTracker

TRACKING_SUMMARY_FILENAME = "tracking_summary.json"


def _generate_run_id() -> str:
    return f"day20b-{uuid4().hex[:12]}"


def _tracking_directory(artifact_root: Path, run_id: str) -> Path:
    return artifact_root / "agentic_automl" / "tracking_runs" / run_id


class TrackedApprovalSupervisorSession:
    """Delegate approval execution and track only its persisted terminal result."""

    def __init__(
        self,
        *,
        artifact_root: Path,
        run_id: str,
        approval_session: ApprovalSupervisorSession,
        enable_mlflow: bool,
        tracker: ExperimentTracker | None,
    ) -> None:
        self.artifact_root = artifact_root
        self.run_id = run_id
        self.approval_session = approval_session
        self.enable_mlflow = bool(enable_mlflow)
        self._tracker = tracker
        self._terminal = False

    def start(self) -> TrackedApprovalRunEvent:
        """Start the delegated approval workflow."""
        return self._handle_event(self.approval_session.start())

    def resume(
        self, response: ApprovalResponse | Mapping[str, Any]
    ) -> TrackedApprovalRunEvent:
        """Resume one validated Day 20A approval interrupt."""
        if self._terminal:
            raise RuntimeError("tracked approval session has already terminated.")
        return self._handle_event(self.approval_session.resume(response))

    def _handle_event(self, event: ApprovalRunEvent) -> TrackedApprovalRunEvent:
        if event.status is ApprovalRunStatus.AWAITING_APPROVAL:
            return TrackedApprovalRunEvent(
                run_id=self.run_id,
                status=event.status,
                approval_request=event.approval_request,
            )
        if self._terminal:
            raise RuntimeError("tracked approval session attempted to finalize twice.")

        source_path = Path(event.summary["summary_artifact_path"])
        authoritative_summary = json.loads(source_path.read_text(encoding="utf-8"))
        if authoritative_summary.get("run_id") != self.run_id:
            raise ValueError("persisted approval summary run_id does not match the session.")

        if self.enable_mlflow:
            audit = self._track(authoritative_summary)
        else:
            audit = disabled_tracking_audit(self.run_id, DEFAULT_EXPERIMENT_NAME)

        tracking_dir = _tracking_directory(self.artifact_root, self.run_id)
        tracking_path = tracking_dir / TRACKING_SUMMARY_FILENAME
        result = TrackedApprovalResult(
            run_id=self.run_id,
            supervisor_status=authoritative_summary["supervisor_status"],
            approval_status=authoritative_summary["approval_status"],
            final_decision=authoritative_summary.get("final_decision"),
            approval_summary=authoritative_summary,
            tracking_status=audit.status,
            tracking_audit=audit,
            tracking_summary_path=str(tracking_path),
        )
        payload = result.to_dict()
        serialized = json.dumps(payload, indent=2)
        # The tracking summary is run-owned terminal audit evidence: reserve
        # its exact byte size on the shared ledger before persisting.
        ledger = getattr(self.approval_session, "artifact_ledger", None)
        reservation = (
            ledger.reserve(len(serialized.encode("utf-8")), terminal=True)
            if ledger is not None
            else None
        )
        tracking_dir.mkdir(parents=True, exist_ok=False)
        temporary_path = tracking_dir / f".{TRACKING_SUMMARY_FILENAME}.tmp"
        try:
            temporary_path.write_text(serialized, encoding="utf-8")
            temporary_path.replace(tracking_path)
        except Exception:
            if ledger is not None and reservation is not None:
                ledger.release(reservation)
            raise
        if ledger is not None and reservation is not None:
            ledger.commit(reservation)
        self._terminal = True
        return TrackedApprovalRunEvent(
            run_id=self.run_id,
            status=event.status,
            result=result,
        )

    def _track(self, summary: Mapping[str, Any]) -> TrackingAudit:
        tracker: ExperimentTracker | None = self._tracker
        try:
            if tracker is None:
                tracker = MlflowTracker(self.artifact_root)
            audit = tracker.track(summary)
            if not isinstance(audit, TrackingAudit):
                raise TypeError("tracker must return a TrackingAudit.")
            if audit.run_id != self.run_id:
                raise ValueError("tracking audit run_id does not match the session.")
            return audit
        except Exception as exc:  # noqa: BLE001 - preserve authoritative workflow
            return TrackingAudit(
                run_id=self.run_id,
                status=TrackingStatus.FAILED,
                enabled=True,
                tracking_uri=getattr(tracker, "tracking_uri", None),
                experiment_name=getattr(
                    tracker,
                    "experiment_name",
                    DEFAULT_EXPERIMENT_NAME,
                ),
                errors=[
                    TrackingError(
                        stage="tracking_boundary",
                        exception_type=type(exc).__name__,
                        message=str(exc) or type(exc).__name__,
                    )
                ],
            )


def create_tracked_approval_supervisor_session(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
    enable_mlflow: bool = False,
    tracker: ExperimentTracker | None = None,
    budget_policy: BudgetPolicy | None = None,
) -> TrackedApprovalSupervisorSession:
    """Validate and create one terminal-only tracked approval session."""
    candidate_run_id = _generate_run_id() if run_id is None else run_id
    resolved_run_id = _validate_run_id(candidate_run_id)
    budget = _validate_time_budget(time_budget_seconds)
    retries = _validate_retry_budget(retry_budget)
    improvement = _validate_minimum_improvement(minimum_improvement)
    artifact_root_path = Path(artifact_root)
    tracking_dir = _tracking_directory(artifact_root_path, resolved_run_id)
    if tracking_dir.exists():
        raise FileExistsError(
            f"Run {resolved_run_id!r} already has tracking evidence at {tracking_dir}."
        )

    approval_session = create_approval_supervisor_session(
        artifact_root=artifact_root_path,
        run_id=resolved_run_id,
        time_budget_seconds=budget,
        retry_budget=retries,
        minimum_improvement=improvement,
        budget_policy=budget_policy,
    )
    return TrackedApprovalSupervisorSession(
        artifact_root=artifact_root_path,
        run_id=resolved_run_id,
        approval_session=approval_session,
        enable_mlflow=enable_mlflow,
        tracker=tracker,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Day 20B approval with optional local MLflow tracking."
    )
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--time-budget-seconds", type=float, default=DEFAULT_TIME_BUDGET_SECONDS
    )
    parser.add_argument("--retry-budget", type=int, default=DEFAULT_RETRY_BUDGET)
    parser.add_argument(
        "--minimum-improvement", type=float, default=DEFAULT_MINIMUM_IMPROVEMENT
    )
    parser.add_argument("--enable-mlflow", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    session = create_tracked_approval_supervisor_session(
        artifact_root=args.artifact_root,
        run_id=args.run_id,
        time_budget_seconds=args.time_budget_seconds,
        retry_budget=args.retry_budget,
        minimum_improvement=args.minimum_improvement,
        enable_mlflow=args.enable_mlflow,
    )
    event = session.start()
    while event.status is ApprovalRunStatus.AWAITING_APPROVAL:
        request = event.approval_request
        print(json.dumps(request.to_dict(), indent=2))
        event = session.resume(
            ApprovalResponse(
                request_id=request.request_id,
                run_id=request.run_id,
                attempt=request.attempt,
                decision=_prompt_for_decision(),
            )
        )
    print(json.dumps(event.result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
