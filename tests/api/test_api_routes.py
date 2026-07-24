"""HTTP surface of the Day 23 API, driven with fake sessions."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.agents.approvals import ApprovalRunStatus
from src.api.app import create_app
from tests.api.conftest import (
    FakeTrackedSession,
    approval_body,
    awaiting_event,
    make_result,
    terminal_event,
)

FACTORY = "src.api.registry.create_tracked_approval_supervisor_session"


def _start(client: TestClient, fake: FakeTrackedSession) -> dict:
    with patch(FACTORY, return_value=fake):
        response = client.post(
            "/runs", json={"run_id": fake.run_id, "time_budget_seconds": 1}
        )
    assert response.status_code == 202
    return response.json()


def test_health_reports_ok_and_the_run_count(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/health").json() == {"status": "ok", "run_count": 0}


def test_create_run_returns_a_running_snapshot(tmp_path: Path) -> None:
    gate = threading.Event()
    fake = FakeTrackedSession("api-running", [awaiting_event("api-running")], start_gate=gate)
    with TestClient(create_app(tmp_path)) as client:
        try:
            payload = _start(client, fake)
            assert payload["status"] == "running"
            assert payload["run_id"] == "api-running"
            assert payload["approval_request"] is None
            assert payload["result"] is None
            assert client.get("/health").json()["run_count"] == 1
        finally:
            gate.set()


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/runs/absent"),
        ("get", "/runs/absent/summary"),
        ("post", "/runs/absent/approval"),
    ],
)
def test_unknown_run_returns_404(tmp_path: Path, method: str, path: str) -> None:
    body = approval_body(
        {"request_id": "q", "run_id": "absent", "attempt": 1}
    )
    with TestClient(create_app(tmp_path)) as client:
        response = (
            client.get(path) if method == "get" else client.post(path, json=body)
        )
        assert response.status_code == 404
        assert "does not exist" in response.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"request_id": "q", "run_id": "r", "attempt": 1},
        {"request_id": "q", "run_id": "r", "attempt": 1, "decision": "maybe"},
        {"request_id": "q", "run_id": "r", "attempt": 0, "decision": "approve"},
        {
            "request_id": "q",
            "run_id": "r",
            "attempt": 1,
            "decision": "approve",
            "extra": 1,
        },
    ],
)
def test_malformed_approval_body_returns_422(tmp_path: Path, body: dict) -> None:
    with TestClient(create_app(tmp_path)) as client:
        assert client.post("/runs/anything/approval", json=body).status_code == 422


def test_invalid_value_is_400_while_invalid_type_is_422(tmp_path: Path) -> None:
    """The split is deliberate: values are policy, types are shape."""
    with TestClient(create_app(tmp_path)) as client:
        rejected = client.post("/runs", json={"time_budget_seconds": 0})
        assert rejected.status_code == 400
        assert "at least 1 second" in rejected.json()["detail"]

        assert client.post("/runs", json={"time_budget_seconds": "abc"}).status_code == 422
        assert client.post("/runs", json={"artifact_root": "/tmp"}).status_code == 422


def test_duplicate_run_id_returns_409(tmp_path: Path) -> None:
    gate = threading.Event()
    fake = FakeTrackedSession("api-dupe", [awaiting_event("api-dupe")], start_gate=gate)
    with TestClient(create_app(tmp_path)) as client:
        try:
            _start(client, fake)
            with patch(FACTORY, return_value=fake):
                repeated = client.post(
                    "/runs", json={"run_id": "api-dupe", "time_budget_seconds": 1}
                )
            assert repeated.status_code == 409
            assert "already registered" in repeated.json()["detail"]
        finally:
            gate.set()


def test_approval_before_the_gate_opens_returns_409(tmp_path: Path) -> None:
    gate = threading.Event()
    fake = FakeTrackedSession("api-early", [awaiting_event("api-early")], start_gate=gate)
    with TestClient(create_app(tmp_path)) as client:
        try:
            _start(client, fake)
            assert fake.start_entered.wait(timeout=5.0)
            body = approval_body(
                {
                    "request_id": "api-early:bounded_model_search:attempt_1",
                    "run_id": "api-early",
                    "attempt": 1,
                }
            )
            response = client.post("/runs/api-early/approval", json=body)
            assert response.status_code == 409
            assert "not awaiting approval" in response.json()["detail"]
            assert fake.resume_calls == 0
        finally:
            gate.set()


def test_stale_request_id_returns_409_and_leaves_the_run_awaiting(
    tmp_path: Path, wait_for_status
) -> None:
    """Validation must happen before dispatch, or this would fail the run."""
    run_id = "api-stale"
    fake = FakeTrackedSession(run_id, [awaiting_event(run_id)])
    with TestClient(create_app(tmp_path)) as client:
        _start(client, fake)
        payload = wait_for_status(client, run_id, "awaiting_approval")

        body = approval_body(payload["approval_request"])
        body["request_id"] = f"{run_id}:bounded_model_search:attempt_9"
        response = client.post(f"/runs/{run_id}/approval", json=body)

        assert response.status_code == 409
        assert "stale or mismatched" in response.json()["detail"]
        assert client.get(f"/runs/{run_id}").json()["status"] == "awaiting_approval"
        assert fake.resume_calls == 0


def test_body_run_id_mismatching_the_path_returns_409(
    tmp_path: Path, wait_for_status
) -> None:
    run_id = "api-mismatch"
    fake = FakeTrackedSession(run_id, [awaiting_event(run_id)])
    with TestClient(create_app(tmp_path)) as client:
        _start(client, fake)
        payload = wait_for_status(client, run_id, "awaiting_approval")

        body = approval_body(payload["approval_request"])
        body["run_id"] = "some-other-run"
        response = client.post(f"/runs/{run_id}/approval", json=body)

        assert response.status_code == 409
        assert fake.resume_calls == 0


def test_summary_before_terminal_returns_409(tmp_path: Path, wait_for_status) -> None:
    run_id = "api-nosummary"
    fake = FakeTrackedSession(run_id, [awaiting_event(run_id)])
    with TestClient(create_app(tmp_path)) as client:
        _start(client, fake)
        wait_for_status(client, run_id, "awaiting_approval")
        response = client.get(f"/runs/{run_id}/summary")
        assert response.status_code == 409
        assert "has not produced a summary yet" in response.json()["detail"]


def test_terminal_without_a_persisted_summary_returns_409(
    tmp_path: Path, wait_for_status
) -> None:
    run_id = "api-lostfile"
    fake = FakeTrackedSession(run_id, [], raise_on_start=RuntimeError("escaped"))
    with TestClient(create_app(tmp_path)) as client:
        _start(client, fake)
        payload = wait_for_status(client, run_id, "failed")
        assert payload["error"]["type"] == "RuntimeError"
        response = client.get(f"/runs/{run_id}/summary")
        assert response.status_code == 409
        assert "without a persisted summary" in response.json()["detail"]


def test_summary_is_byte_identical_to_the_persisted_artifact(
    tmp_path: Path, wait_for_status
) -> None:
    run_id = "api-bytes"
    result = make_result(tmp_path, run_id)
    fake = FakeTrackedSession(
        run_id, [terminal_event(run_id, result, ApprovalRunStatus.COMPLETED)]
    )
    with TestClient(create_app(tmp_path)) as client:
        _start(client, fake)
        wait_for_status(client, run_id, "completed")

        response = client.get(f"/runs/{run_id}/summary")
        path = (
            tmp_path
            / "agentic_automl"
            / "approval_runs"
            / run_id
            / "approval_summary.json"
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        assert response.content == path.read_bytes()


def test_terminal_status_response_carries_the_tracked_result(
    tmp_path: Path, wait_for_status
) -> None:
    run_id = "api-result"
    result = make_result(tmp_path, run_id)
    fake = FakeTrackedSession(
        run_id, [terminal_event(run_id, result, ApprovalRunStatus.COMPLETED)]
    )
    with TestClient(create_app(tmp_path)) as client:
        _start(client, fake)
        payload = wait_for_status(client, run_id, "completed")

        assert payload["error"] is None
        assert payload["approval_request"] is None
        assert payload["result"]["run_id"] == run_id
        assert payload["result"]["tracking_status"] == "disabled"
        assert payload["result"]["approval_summary"]["approval_status"] == "approved"
