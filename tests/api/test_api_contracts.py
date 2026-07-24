"""Boundary contracts for the Day 23 API: shape validation only, no policy."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from scripts.run_orchestration_graph import (
    DEFAULT_MINIMUM_IMPROVEMENT,
    DEFAULT_RETRY_BUDGET,
    DEFAULT_TIME_BUDGET_SECONDS,
)
from src.agents.approvals import ApprovalRunStatus
from src.api.contracts import (
    ApprovalRequestBody,
    RunRequest,
    RunStatus,
    RunStatusResponse,
)


def test_run_request_defaults_match_the_orchestration_defaults() -> None:
    request = RunRequest()
    assert request.run_id is None
    assert request.time_budget_seconds == DEFAULT_TIME_BUDGET_SECONDS
    assert request.retry_budget == DEFAULT_RETRY_BUDGET
    assert request.minimum_improvement == DEFAULT_MINIMUM_IMPROVEMENT
    assert request.enable_mlflow is False


def test_run_request_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        RunRequest(artifact_root="/somewhere/else")


@pytest.mark.parametrize(
    "value",
    [0, 0.5, -1.0],
)
def test_run_request_declares_no_value_policy(value: float) -> None:
    """Out-of-range budgets must reach the _validate_* authorities, not 422 here."""
    assert RunRequest(time_budget_seconds=value).time_budget_seconds == float(value)


@pytest.mark.parametrize(
    "payload",
    [
        {"run_id": "r", "attempt": 1, "decision": "approve"},
        {"request_id": "q", "attempt": 1, "decision": "approve"},
        {"request_id": "q", "run_id": "r", "decision": "approve"},
        {"request_id": "q", "run_id": "r", "attempt": 1},
        {
            "request_id": "q",
            "run_id": "r",
            "attempt": 1,
            "decision": "approve",
            "extra": True,
        },
        {"request_id": "q", "run_id": "r", "attempt": 1, "decision": "maybe"},
        {"request_id": "q", "run_id": "r", "attempt": 0, "decision": "approve"},
    ],
)
def test_approval_body_requires_exactly_the_four_response_fields(payload) -> None:
    with pytest.raises(ValidationError):
        ApprovalRequestBody(**payload)


def test_approval_body_accepts_a_well_formed_decision() -> None:
    body = ApprovalRequestBody(
        request_id="q", run_id="r", attempt=2, decision="reject"
    )
    assert body.model_dump(mode="json") == {
        "request_id": "q",
        "run_id": "r",
        "attempt": 2,
        "decision": "reject",
    }


def test_api_status_covers_every_approval_run_status() -> None:
    """Guards the RunStatus(event.status.value) cast in the registry."""
    approval_values = {status.value for status in ApprovalRunStatus}
    api_values = {status.value for status in RunStatus}
    assert approval_values < api_values
    assert api_values - approval_values == {"running"}


def test_run_status_response_allows_awaiting_and_terminal_shapes() -> None:
    awaiting = RunStatusResponse(
        run_id="r", status=RunStatus.AWAITING_APPROVAL, approval_request={"a": 1}
    )
    assert awaiting.result is None and awaiting.error is None

    terminal = RunStatusResponse(
        run_id="r", status=RunStatus.COMPLETED, result={"run_id": "r"}
    )
    assert terminal.approval_request is None and terminal.error is None

    failed = RunStatusResponse(
        run_id="r",
        status=RunStatus.FAILED,
        error={"type": "RuntimeError", "message": "boom"},
    )
    assert failed.error.type == "RuntimeError"
    assert failed.result is None
