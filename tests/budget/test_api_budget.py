"""Day 24 API tests: budget overrides, evidence, and bounded shutdown."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.contracts import RunRequest, RunStatus
from src.api.registry import RunRegistry, RunRequestError
from tests.api.conftest import (
    FakeTrackedSession,
    _wait_for_status as wait_for_status_helper,
    awaiting_event,
    make_result,
    terminal_event,
)

FACTORY = "src.api.registry.create_tracked_approval_supervisor_session"


def test_budget_override_reaches_the_session_factory(tmp_path: Path) -> None:
    fake = FakeTrackedSession("api-budget", [awaiting_event("api-budget")])
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with patch(FACTORY, return_value=fake) as factory:
            registry.create_run(
                RunRequest(
                    run_id="api-budget",
                    time_budget_seconds=1,
                    run_deadline_seconds=42.0,
                    max_artifact_bytes=123_456_789,
                )
            )
        policy = factory.call_args.kwargs["budget_policy"]
        assert policy.run_deadline_seconds == 42.0
        assert policy.max_artifact_bytes == 123_456_789
        # Unspecified ceilings keep validated defaults.
        assert policy.max_dataset_rows == 100_000
    finally:
        registry.shutdown(drain_seconds=1.0)


def test_invalid_budget_value_is_400_and_bad_type_is_422(tmp_path: Path) -> None:
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with pytest.raises(RunRequestError):
            registry.create_run(
                RunRequest(time_budget_seconds=1, run_deadline_seconds=-5.0)
            )
    finally:
        registry.shutdown(drain_seconds=1.0)

    with TestClient(create_app(tmp_path / "app")) as client:
        rejected = client.post(
            "/runs", json={"time_budget_seconds": 1, "run_deadline_seconds": -5}
        )
        assert rejected.status_code == 400
        assert "run_deadline_seconds" in rejected.json()["detail"]

        malformed = client.post(
            "/runs", json={"time_budget_seconds": 1, "max_dataset_rows": "many"}
        )
        assert malformed.status_code == 422


def test_running_snapshot_reports_policy_and_not_applicable_usage(
    tmp_path: Path,
) -> None:
    gate = threading.Event()
    fake = FakeTrackedSession(
        "api-evidence", [awaiting_event("api-evidence")], start_gate=gate
    )
    with TestClient(create_app(tmp_path)) as client:
        try:
            with patch(FACTORY, return_value=fake):
                started = client.post(
                    "/runs",
                    json={
                        "run_id": "api-evidence",
                        "time_budget_seconds": 1,
                        "run_deadline_seconds": 99.0,
                    },
                )
            payload = started.json()
            evidence = payload["budget_evidence"]
            assert evidence["claude_usage"] == "not_applicable"
            assert evidence["policy"]["run_deadline_seconds"] == 99.0
            assert evidence["terminal_evidence"] is None
        finally:
            gate.set()


def test_terminal_snapshot_carries_persisted_budget_evidence(tmp_path: Path) -> None:
    wait_for_status = wait_for_status_helper
    run_id = "api-evidence-terminal"
    result = make_result(tmp_path, run_id)
    # Embed budget evidence into the persisted-summary shape the runner writes.
    summary_with_budget = dict(result.approval_summary)
    fake_result = result.__class__(
        run_id=result.run_id,
        supervisor_status=result.supervisor_status,
        approval_status=result.approval_status,
        final_decision=result.final_decision,
        approval_summary={
            **summary_with_budget,
            "budget_evidence": {"deadline": {"expired": False}},
        },
        tracking_status=result.tracking_status,
        tracking_audit=result.tracking_audit,
        tracking_summary_path=result.tracking_summary_path,
    )
    fake = FakeTrackedSession(run_id, [terminal_event(run_id, fake_result)])
    with TestClient(create_app(tmp_path)) as client:
        with patch(FACTORY, return_value=fake):
            client.post("/runs", json={"run_id": run_id, "time_budget_seconds": 1})
        payload = wait_for_status(client, run_id, "completed")
        evidence = payload["budget_evidence"]
        assert evidence["claude_usage"] == "not_applicable"
        assert evidence["terminal_evidence"] == {"deadline": {"expired": False}}


def test_shutdown_drain_abandons_a_hung_worker_within_the_deadline(
    tmp_path: Path,
) -> None:
    gate = threading.Event()
    fake = FakeTrackedSession("api-hung", [awaiting_event("api-hung")], start_gate=gate)
    registry = RunRegistry(artifact_root=tmp_path, shutdown_drain_seconds=0.5)
    try:
        with patch(FACTORY, return_value=fake):
            registry.create_run(RunRequest(run_id="api-hung", time_budget_seconds=1))
        assert fake.start_entered.wait(timeout=5.0)

        started = time.monotonic()
        registry.shutdown()
        drained_in = time.monotonic() - started
        assert drained_in < 5.0  # bounded, not the old unbounded join

        snapshot = registry.get_run("api-hung")
        assert snapshot.status is RunStatus.FAILED
        assert snapshot.error.type == "WORKER_ABANDONED_AT_SHUTDOWN"
        assert "abandoned" in snapshot.error.message
    finally:
        gate.set()  # always release the blocked fake worker


def test_shutdown_drain_marks_cancelled_queued_work(tmp_path: Path) -> None:
    """With one pool slot, the second run's start is queued, then cancelled."""
    gate = threading.Event()
    first = FakeTrackedSession("api-q1", [awaiting_event("api-q1")], start_gate=gate)
    second = FakeTrackedSession("api-q2", [awaiting_event("api-q2")])
    registry = RunRegistry(
        artifact_root=tmp_path, max_workers=1, shutdown_drain_seconds=0.5
    )
    try:
        with patch(FACTORY, side_effect=[first, second]):
            registry.create_run(RunRequest(run_id="api-q1", time_budget_seconds=1))
            assert first.start_entered.wait(timeout=5.0)
            registry.create_run(RunRequest(run_id="api-q2", time_budget_seconds=1))

        registry.shutdown()
        queued = registry.get_run("api-q2")
        assert queued.status is RunStatus.FAILED
        assert queued.error.type == "WORKER_ABANDONED_AT_SHUTDOWN"
        assert "cancelled" in queued.error.message
        assert second.start_calls == 0
    finally:
        gate.set()


def test_completed_runs_survive_shutdown_untouched(tmp_path: Path) -> None:
    wait_for_status = wait_for_status_helper
    run_id = "api-done-before-shutdown"
    result = make_result(tmp_path, run_id)
    fake = FakeTrackedSession(run_id, [terminal_event(run_id, result)])
    app = create_app(tmp_path)
    with TestClient(app) as client:
        with patch(FACTORY, return_value=fake):
            client.post("/runs", json={"run_id": run_id, "time_budget_seconds": 1})
        wait_for_status(client, run_id, "completed")
    # Lifespan shutdown ran; the terminal record is not rewritten as failed.
    snapshot = app.state.registry.get_run(run_id)
    assert snapshot.status is RunStatus.COMPLETED
    assert snapshot.error is None
