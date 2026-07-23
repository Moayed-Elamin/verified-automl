"""Runnable Day 20B session tests around authoritative Day 20A evidence."""

from __future__ import annotations

import argparse
import json
import re
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts.run_tracked_approval_supervisor import (
    TRACKING_SUMMARY_FILENAME,
    TrackedApprovalSupervisorSession,
    create_tracked_approval_supervisor_session,
    main,
)
from src.agents.approvals import (
    ApprovalDecision,
    ApprovalEvidence,
    ApprovalRequest,
    ApprovalResponse,
    ApprovalRunEvent,
    ApprovalRunStatus,
)
from src.orchestration.state import OrchestrationStage
from src.tracking.contracts import (
    TrackingAudit,
    TrackingRunReference,
    TrackingStatus,
)


def _summary(
    tmp_path: Path,
    run_id: str,
    *,
    supervisor_status: str = "completed",
    execution_outcome: str = "completed",
    approval_status: str = "approved",
    final_decision: str | None = "ACCEPT",
) -> dict[str, object]:
    path = (
        tmp_path
        / "agentic_automl"
        / "approval_runs"
        / run_id
        / "approval_summary.json"
    )
    summary = {
        "run_id": run_id,
        "supervisor_status": supervisor_status,
        "execution_outcome": execution_outcome,
        "approval_status": approval_status,
        "final_decision": final_decision,
        "attempt_records": [],
        "summary_artifact_path": str(path),
    }
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(summary), encoding="utf-8")
    return summary


def _request(run_id: str) -> ApprovalRequest:
    return ApprovalRequest(
        request_id=f"{run_id}:bounded_model_search:attempt_1",
        run_id=run_id,
        attempt=1,
        current_stage=OrchestrationStage.AWAITING_APPROVAL,
        requested_action="bounded_model_search",
        reason="Authorize bounded model search attempt 1.",
        evidence=ApprovalEvidence(
            search_configuration={"time_budget_seconds": 1.0},
            retries_used=0,
            retries_remaining=0,
        ),
    )


def _completed_audit(run_id: str) -> TrackingAudit:
    return TrackingAudit(
        run_id=run_id,
        status=TrackingStatus.COMPLETED,
        enabled=True,
        tracking_uri="sqlite:///fake.db",
        experiment_name="agentic-automl-approval",
        experiment_id="experiment-1",
        parent_run=TrackingRunReference(
            mlflow_run_id="mlflow-parent",
            experiment_id="experiment-1",
            artifact_uri="file:///fake/mlflow-parent",
            lifecycle_status="FINISHED",
        ),
    )


class CapturingTracker:
    experiment_name = "agentic-automl-approval"
    tracking_uri = "sqlite:///fake.db"

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.summaries: list[dict[str, object]] = []

    def track(self, summary):
        self.summaries.append(deepcopy(dict(summary)))
        if self.error is not None:
            raise self.error
        return _completed_audit(str(summary["run_id"]))


class FakeApprovalSession:
    def __init__(self, start_event, resume_event=None) -> None:
        self.start_event = start_event
        self.resume_event = resume_event
        self.start_calls = 0
        self.resume_calls = 0

    def start(self):
        self.start_calls += 1
        return self.start_event

    def resume(self, response):
        self.resume_calls += 1
        return self.resume_event


def _wrapper(tmp_path, run_id, approval_session, tracker=None, enabled=True):
    return TrackedApprovalSupervisorSession(
        artifact_root=tmp_path,
        run_id=run_id,
        approval_session=approval_session,
        enable_mlflow=enabled,
        tracker=tracker,
    )


def test_pending_approval_writes_and_tracks_nothing(tmp_path) -> None:
    run_id = "day20b-pending"
    tracker = CapturingTracker()
    session = FakeApprovalSession(
        ApprovalRunEvent(
            run_id=run_id,
            status=ApprovalRunStatus.AWAITING_APPROVAL,
            approval_request=_request(run_id),
        )
    )

    event = _wrapper(tmp_path, run_id, session, tracker).start()

    assert event.status is ApprovalRunStatus.AWAITING_APPROVAL
    assert tracker.summaries == []
    assert not (tmp_path / "agentic_automl" / "tracking_runs").exists()


def test_degraded_unknown_approval_summary_tracks_end_to_end(tmp_path) -> None:
    run_id = "day20b-degraded-day21b"
    summary = _summary(
        tmp_path,
        run_id,
        supervisor_status="failed",
        execution_outcome="summary_construction_failure",
        approval_status="unknown",
        final_decision=None,
    )
    summary.update(
        {
            "degraded_summary": True,
            "summary_construction_error": {
                "type": "RuntimeError",
                "message": "forced summary failure",
            },
            "reporting_encoding": {"non_finite_fields": []},
        }
    )
    Path(summary["summary_artifact_path"]).write_text(
        json.dumps(summary, allow_nan=False),
        encoding="utf-8",
    )
    tracker = CapturingTracker()
    approval_session = FakeApprovalSession(
        ApprovalRunEvent(
            run_id=run_id,
            status=ApprovalRunStatus.FAILED,
            summary=summary,
        )
    )

    event = _wrapper(
        tmp_path,
        run_id,
        approval_session,
        tracker=tracker,
        enabled=True,
    ).start()

    assert event.status is ApprovalRunStatus.FAILED
    assert event.result.approval_status == "unknown"
    assert event.result.approval_summary["degraded_summary"] is True
    assert tracker.summaries == [summary]
    assert event.result.tracking_status is TrackingStatus.COMPLETED
    assert Path(event.result.tracking_summary_path).is_file()


def test_terminal_event_reloads_disk_tracks_once_and_persists_equal_json(tmp_path) -> None:
    run_id = "day20b-terminal"
    authoritative = _summary(tmp_path, run_id)
    returned = deepcopy(authoritative)
    returned["final_decision"] = "STOP"
    tracker = CapturingTracker()
    session = FakeApprovalSession(
        ApprovalRunEvent(
            run_id=run_id,
            status=ApprovalRunStatus.COMPLETED,
            summary=returned,
        )
    )

    event = _wrapper(tmp_path, run_id, session, tracker).start()
    payload = event.result.to_dict()
    saved = json.loads(Path(payload["tracking_summary_path"]).read_text())

    assert session.start_calls == 1
    assert tracker.summaries == [authoritative]
    assert payload["approval_summary"] == authoritative
    assert payload["final_decision"] == "ACCEPT"
    assert saved == payload
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.parametrize(
    ("status", "supervisor", "outcome", "approval", "decision"),
    [
        (ApprovalRunStatus.REJECTED, "completed", "approval_rejected", "rejected", None),
        (ApprovalRunStatus.FAILED, "failed", "node_recorded_failure", "approved", None),
        (ApprovalRunStatus.FAILED, "failed", "uncaught_exception", "approved", None),
    ],
)
def test_terminal_outcomes_remain_authoritative_when_tracked(
    tmp_path, status, supervisor, outcome, approval, decision
) -> None:
    run_id = f"day20b-{outcome.replace('_', '-')}"
    summary = _summary(
        tmp_path,
        run_id,
        supervisor_status=supervisor,
        execution_outcome=outcome,
        approval_status=approval,
        final_decision=decision,
    )
    session = FakeApprovalSession(
        ApprovalRunEvent(run_id=run_id, status=status, summary=summary)
    )

    result = _wrapper(tmp_path, run_id, session, CapturingTracker()).start().result

    assert result.approval_summary == summary
    assert result.supervisor_status == supervisor
    assert result.approval_status == approval
    assert result.final_decision == decision
    assert result.tracking_status is TrackingStatus.COMPLETED


def test_tracking_failure_is_structured_without_changing_workflow(tmp_path) -> None:
    run_id = "day20b-tracker-failure"
    summary = _summary(tmp_path, run_id)
    session = FakeApprovalSession(
        ApprovalRunEvent(
            run_id=run_id,
            status=ApprovalRunStatus.COMPLETED,
            summary=summary,
        )
    )

    result = _wrapper(
        tmp_path,
        run_id,
        session,
        CapturingTracker(error=TimeoutError("tracking timed out")),
    ).start().result

    assert result.tracking_status is TrackingStatus.FAILED
    assert result.tracking_audit.errors[0].exception_type == "TimeoutError"
    assert result.supervisor_status == "completed"
    assert result.approval_status == "approved"
    assert result.final_decision == "ACCEPT"
    assert result.approval_summary == summary


def test_disabled_real_session_creates_no_mlflow_store(tmp_path) -> None:
    with patch(
        "scripts.run_tracked_approval_supervisor.MlflowTracker",
        side_effect=AssertionError("disabled mode must not initialize MLflow"),
    ):
        session = create_tracked_approval_supervisor_session(
            artifact_root=tmp_path,
            run_id="day20b-disabled-real",
            time_budget_seconds=1,
        )
        pending = session.start()
        request = pending.approval_request
        final = session.resume(
            ApprovalResponse(
                request_id=request.request_id,
                run_id=request.run_id,
                attempt=request.attempt,
                decision=ApprovalDecision.APPROVE,
            )
        )

    assert final.result.tracking_status is TrackingStatus.DISABLED
    assert final.result.approval_summary["attempt_records"][0]["attempt"] == 1
    assert not (tmp_path / "agentic_automl" / "mlflow").exists()


def test_preflight_and_validation_happen_before_day20a_session_creation(tmp_path) -> None:
    existing = tmp_path / "agentic_automl" / "tracking_runs" / "day20b-existing"
    existing.mkdir(parents=True)
    with patch(
        "scripts.run_tracked_approval_supervisor.create_approval_supervisor_session"
    ) as factory:
        with pytest.raises(FileExistsError):
            create_tracked_approval_supervisor_session(
                artifact_root=tmp_path,
                run_id="day20b-existing",
            )
        with pytest.raises(ValueError):
            create_tracked_approval_supervisor_session(
                artifact_root=tmp_path,
                run_id="../unsafe",
            )
        with pytest.raises(ValueError):
            create_tracked_approval_supervisor_session(
                artifact_root=tmp_path,
                run_id="day20b-invalid-budget",
                time_budget_seconds=0,
            )
    factory.assert_not_called()


def test_factory_generates_namespace_and_creates_exactly_one_day20a_session(
    tmp_path,
) -> None:
    approval_session = Mock()
    with patch(
        "scripts.run_tracked_approval_supervisor.create_approval_supervisor_session",
        return_value=approval_session,
    ) as factory:
        session = create_tracked_approval_supervisor_session(artifact_root=tmp_path)

    assert re.fullmatch(r"day20b-[0-9a-f]{12}", session.run_id)
    factory.assert_called_once()
    assert factory.call_args.kwargs["run_id"] == session.run_id


def test_cli_prints_the_identical_terminal_json(tmp_path, capsys) -> None:
    run_id = "day20b-cli"
    summary = _summary(tmp_path, run_id)
    fake = FakeApprovalSession(
        ApprovalRunEvent(
            run_id=run_id,
            status=ApprovalRunStatus.COMPLETED,
            summary=summary,
        )
    )
    wrapper = _wrapper(tmp_path, run_id, fake, enabled=False)
    expected = wrapper.start().result.to_dict()
    terminal_session = SimpleNamespace(
        start=lambda: SimpleNamespace(
            status=ApprovalRunStatus.COMPLETED,
            result=SimpleNamespace(to_dict=lambda: expected),
        )
    )
    args = argparse.Namespace(
        artifact_root=tmp_path,
        run_id=run_id,
        time_budget_seconds=1.0,
        retry_budget=0,
        minimum_improvement=0.0,
        enable_mlflow=False,
    )
    with patch("scripts.run_tracked_approval_supervisor._parse_args", return_value=args), patch(
        "scripts.run_tracked_approval_supervisor.create_tracked_approval_supervisor_session",
        return_value=terminal_session,
    ):
        main()

    assert json.loads(capsys.readouterr().out) == expected
    assert Path(expected["tracking_summary_path"]).name == TRACKING_SUMMARY_FILENAME


def test_enabled_tracking_tracks_once_through_resume(tmp_path) -> None:
    run_id = "day20b-resume-tracked"
    authoritative = _summary(tmp_path, run_id)
    tracker = CapturingTracker()
    session = FakeApprovalSession(
        start_event=ApprovalRunEvent(
            run_id=run_id,
            status=ApprovalRunStatus.AWAITING_APPROVAL,
            approval_request=_request(run_id),
        ),
        resume_event=ApprovalRunEvent(
            run_id=run_id,
            status=ApprovalRunStatus.COMPLETED,
            summary=authoritative,
        ),
    )
    wrapper = _wrapper(tmp_path, run_id, session, tracker)

    pending = wrapper.start()
    assert pending.status is ApprovalRunStatus.AWAITING_APPROVAL
    assert tracker.summaries == []

    request = pending.approval_request
    terminal = wrapper.resume(
        ApprovalResponse(
            request_id=request.request_id,
            run_id=request.run_id,
            attempt=request.attempt,
            decision=ApprovalDecision.APPROVE,
        )
    )

    assert session.resume_calls == 1
    assert tracker.summaries == [authoritative]
    assert terminal.result.tracking_status is TrackingStatus.COMPLETED
