"""Shared fakes and polling helpers for the Day 23 API tests.

The fakes stand in for a tracked approval session so route, registry, and
concurrency behavior can be exercised without running bounded model search.
Only ``test_api_end_to_end.py`` drives real sessions.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from src.agents.approvals import (
    ApprovalEvidence,
    ApprovalRequest,
    ApprovalRunStatus,
)
from src.orchestration.state import OrchestrationStage
from src.tracking.contracts import (
    TrackedApprovalResult,
    TrackedApprovalRunEvent,
    TrackingStatus,
    disabled_tracking_audit,
)

EXPERIMENT_NAME = "agentic-automl-approval"


def make_approval_request(run_id: str, attempt: int = 1) -> ApprovalRequest:
    """Build one pending request shaped exactly like the real gate emits."""
    return ApprovalRequest(
        request_id=f"{run_id}:bounded_model_search:attempt_{attempt}",
        run_id=run_id,
        attempt=attempt,
        current_stage=OrchestrationStage.AWAITING_APPROVAL,
        requested_action="bounded_model_search",
        reason=f"Authorize bounded model search attempt {attempt}.",
        evidence=ApprovalEvidence(
            search_configuration={"time_budget_seconds": 1.0},
            retries_used=0,
            retries_remaining=0,
        ),
    )


def write_summary(
    artifact_root: Path,
    run_id: str,
    *,
    supervisor_status: str = "completed",
    approval_status: str = "approved",
    final_decision: str | None = "ACCEPT",
) -> tuple[Path, dict[str, Any]]:
    """Persist a real approval summary the way the Day 20A session writes one."""
    path = (
        artifact_root
        / "agentic_automl"
        / "approval_runs"
        / run_id
        / "approval_summary.json"
    )
    summary: dict[str, Any] = {
        "run_id": run_id,
        "supervisor_status": supervisor_status,
        "execution_outcome": supervisor_status,
        "approval_status": approval_status,
        "final_decision": final_decision,
        "attempt_records": [],
        "summary_artifact_path": str(path),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path, summary


def make_result(
    artifact_root: Path,
    run_id: str,
    *,
    supervisor_status: str = "completed",
    approval_status: str = "approved",
    final_decision: str | None = "ACCEPT",
) -> TrackedApprovalResult:
    """Build a real tracked result over a real persisted summary."""
    _, summary = write_summary(
        artifact_root,
        run_id,
        supervisor_status=supervisor_status,
        approval_status=approval_status,
        final_decision=final_decision,
    )
    return TrackedApprovalResult(
        run_id=run_id,
        supervisor_status=summary["supervisor_status"],
        approval_status=summary["approval_status"],
        final_decision=summary["final_decision"],
        approval_summary=summary,
        tracking_status=TrackingStatus.DISABLED,
        tracking_audit=disabled_tracking_audit(run_id, EXPERIMENT_NAME),
        tracking_summary_path=str(
            artifact_root / "agentic_automl" / "tracking_runs" / run_id / "tracking_summary.json"
        ),
    )


def awaiting_event(run_id: str, attempt: int = 1) -> TrackedApprovalRunEvent:
    """One interrupt event carrying a pending request."""
    return TrackedApprovalRunEvent(
        run_id=run_id,
        status=ApprovalRunStatus.AWAITING_APPROVAL,
        approval_request=make_approval_request(run_id, attempt),
    )


def terminal_event(
    run_id: str,
    result: TrackedApprovalResult,
    status: ApprovalRunStatus = ApprovalRunStatus.COMPLETED,
) -> TrackedApprovalRunEvent:
    """One terminal event carrying a real tracked result."""
    return TrackedApprovalRunEvent(run_id=run_id, status=status, result=result)


class FakeTrackedSession:
    """Duck-typed stand-in for TrackedApprovalSupervisorSession.

    Events are replayed in order. Gates let a test hold a worker inside
    ``start`` or ``resume`` so a second request observes a known state with no
    race. The ``entered`` events fire *before* the gate blocks.
    """

    def __init__(
        self,
        run_id: str,
        events: list[TrackedApprovalRunEvent],
        *,
        start_gate: threading.Event | None = None,
        resume_gate: threading.Event | None = None,
        raise_on_start: Exception | None = None,
        raise_on_resume: Exception | None = None,
    ) -> None:
        self.run_id = run_id
        self.events = deque(events)
        self.start_gate = start_gate
        self.resume_gate = resume_gate
        self.raise_on_start = raise_on_start
        self.raise_on_resume = raise_on_resume
        self.start_entered = threading.Event()
        self.resume_entered = threading.Event()
        self.start_calls = 0
        self.resume_calls = 0
        self.responses: list[Any] = []

    def start(self) -> TrackedApprovalRunEvent:
        self.start_calls += 1
        self.start_entered.set()
        if self.start_gate is not None:
            assert self.start_gate.wait(timeout=30.0), "start gate was never released"
        if self.raise_on_start is not None:
            raise self.raise_on_start
        return self.events.popleft()

    def resume(self, response: Any) -> TrackedApprovalRunEvent:
        self.resume_calls += 1
        self.responses.append(response)
        self.resume_entered.set()
        if self.resume_gate is not None:
            assert self.resume_gate.wait(timeout=30.0), "resume gate was never released"
        if self.raise_on_resume is not None:
            raise self.raise_on_resume
        return self.events.popleft()


def approval_body(payload: dict[str, Any], decision: str = "approve") -> dict[str, Any]:
    """Echo a pending request's identity back as an approval body."""
    return {
        "request_id": payload["request_id"],
        "run_id": payload["run_id"],
        "attempt": payload["attempt"],
        "decision": decision,
    }


def _wait_for_status(
    client: Any,
    run_id: str,
    *expected: str,
    timeout: float = 10.0,
    interval: float = 0.01,
) -> dict[str, Any]:
    """Poll one run until it reaches an expected status, or fail with detail."""
    deadline = time.monotonic() + timeout
    payload: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        payload = client.get(f"/runs/{run_id}").json()
        if payload["status"] in expected:
            return payload
        time.sleep(interval)
    observed = payload["status"] if payload else "unknown"
    raise AssertionError(
        f"run {run_id!r} stayed {observed!r}; expected one of {list(expected)}"
    )


@pytest.fixture
def wait_for_status():
    """Expose the bounded poller so no test can hang waiting on a worker."""
    return _wait_for_status
