"""Cooperative run-deadline tests over the approval supervisor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_approval_supervisor import (
    SUMMARY_FILENAME,
    create_approval_supervisor_session,
)
from src.agents.approvals import ApprovalResponse, ApprovalRunStatus
from src.agents.supervisor import SUPERVISOR_NODE, _with_deadline_checks
from src.budget.contracts import BudgetPolicy, RunBudgetExceededError
from src.budget.deadline import RUN_BUDGET_ERROR_KEY, RunDeadline
from src.orchestration.graph_state import GraphState
from src.orchestration.state import OrchestrationStage, OrchestrationState


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _state() -> GraphState:
    return GraphState(
        control=OrchestrationState(
            run_id="deadline-unit", current_stage=OrchestrationStage.PROFILE
        )
    )


def _summary(artifact_root: Path, run_id: str) -> dict:
    path = (
        artifact_root / "agentic_automl" / "approval_runs" / run_id / SUMMARY_FILENAME
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _response(event, decision: str) -> ApprovalResponse:
    request = event.approval_request
    return ApprovalResponse(
        request_id=request.request_id,
        run_id=request.run_id,
        attempt=request.attempt,
        decision=decision,
    )


def test_pre_stage_expiry_refuses_the_stage_with_typed_evidence() -> None:
    clock = FakeClock()
    deadline = RunDeadline(1.0, clock=clock)
    deadline.start()
    clock.now = 5.0  # expired before the node runs

    calls: list[str] = []

    def stage(state: GraphState) -> dict:
        calls.append("ran")
        return {"control": state.control}

    bounded = _with_deadline_checks("profile", stage, deadline)
    state = _state()
    with pytest.raises(RunBudgetExceededError) as excinfo:
        bounded(state)
    assert calls == []  # the stage was skipped, not partially run
    assert "RUN_DEADLINE_EXCEEDED" in str(excinfo.value.violation.code)
    assert RUN_BUDGET_ERROR_KEY in state.control.error_state


def test_post_stage_expiry_preserves_stage_evidence() -> None:
    clock = FakeClock()
    deadline = RunDeadline(1.0, clock=clock)
    deadline.start()

    def slow_stage(state: GraphState) -> dict:
        clock.now = 5.0  # the stage itself overruns the deadline
        state.profile = {"produced": True}
        return {"control": state.control, "profile": state.profile}

    bounded = _with_deadline_checks("profile", slow_stage, deadline)
    state = _state()
    result = bounded(state)  # no raise: evidence is preserved
    assert result["profile"] == {"produced": True}
    assert RUN_BUDGET_ERROR_KEY in state.control.error_state
    message = state.control.error_state[RUN_BUDGET_ERROR_KEY][0]
    assert "after profile" in message


def test_supervisor_node_records_but_never_raises() -> None:
    clock = FakeClock()
    deadline = RunDeadline(1.0, clock=clock)
    deadline.start()
    clock.now = 5.0

    def supervisor(state: GraphState) -> dict:
        return {"control": state.control}

    bounded = _with_deadline_checks(SUPERVISOR_NODE, supervisor, deadline)
    state = _state()
    result = bounded(state)  # proceeds so error-state routing can end the run
    assert result == {"control": state.control}
    assert RUN_BUDGET_ERROR_KEY in state.control.error_state


def test_expired_run_terminates_with_run_budget_evidence(tmp_path) -> None:
    """An already-expired deadline ends the run before any stage executes."""
    clock = FakeClock()
    deadline = RunDeadline(0.5, clock=clock)
    deadline.start()  # anchor the clock, then jump it past the limit
    clock.now = 10.0
    session = create_approval_supervisor_session(
        artifact_root=tmp_path / "artifacts",
        run_id="day24-deadline-expired",
        time_budget_seconds=1,
        run_deadline=deadline,
    )
    event = session.start()

    assert event.status is ApprovalRunStatus.FAILED
    summary = event.summary
    assert summary["supervisor_status"] == "failed"
    assert RUN_BUDGET_ERROR_KEY in summary["error_state"]
    assert "RUN_DEADLINE_EXCEEDED" not in summary["error_state"][RUN_BUDGET_ERROR_KEY][0]
    assert "Run deadline" in summary["error_state"][RUN_BUDGET_ERROR_KEY][0]
    evidence = summary["budget_evidence"]
    assert evidence["deadline"]["expired"] is True
    assert evidence["deadline"]["limit_seconds"] == 0.5
    assert evidence["policy"]["run_deadline_seconds"] == 300.0
    # No training ran and no decision was manufactured.
    assert "search" not in summary["node_calls"]
    assert summary["final_decision"] is None
    assert _summary(tmp_path / "artifacts", "day24-deadline-expired") == summary


def test_approval_pause_excludes_waiting_time_from_the_clock(tmp_path) -> None:
    """Time parked at the human interrupt never consumes the deadline."""
    clock = FakeClock()

    def ticking_clock() -> float:
        # Each observation advances the clock a little, simulating real
        # active execution without wall-clock sleeps.
        clock.now += 0.001
        return clock.now

    deadline = RunDeadline(120.0, clock=ticking_clock)
    session = create_approval_supervisor_session(
        artifact_root=tmp_path / "artifacts",
        run_id="day24-deadline-paused",
        time_budget_seconds=1,
        run_deadline=deadline,
    )
    first = session.start()
    assert first.status is ApprovalRunStatus.AWAITING_APPROVAL

    # A very long human pause: jump the clock far past the limit while the
    # deadline is paused. Active time must not grow.
    parked = deadline.elapsed_active_seconds()
    clock.now += 10_000.0
    assert deadline.elapsed_active_seconds() == pytest.approx(parked, abs=0.1)

    final = session.resume(_response(first, "approve"))
    assert final.status is ApprovalRunStatus.COMPLETED
    summary = final.summary
    assert RUN_BUDGET_ERROR_KEY not in summary["error_state"]
    assert summary["budget_evidence"]["deadline"]["expired"] is False
    assert summary["final_decision"] is not None


def test_default_policy_wires_a_deadline_into_every_session(tmp_path) -> None:
    session = create_approval_supervisor_session(
        artifact_root=tmp_path / "artifacts",
        run_id="day24-deadline-default",
        time_budget_seconds=1,
    )
    assert session.run_deadline is not None
    assert session.run_deadline.limit_seconds == 300.0
    assert session.budget_policy is not None
    assert session.budget_policy == BudgetPolicy()
