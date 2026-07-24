"""Concurrency invariants around the approval gate.

Exactly one caller may ever consume a pending approval, and the guard must be
the awaiting-to-running transition rather than a one-shot flag, because a retry
legitimately reopens the gate for the next attempt.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.agents.approvals import ApprovalRunStatus
from src.api.app import create_app
from src.api.contracts import ApprovalRequestBody, RunRequest, RunStatus
from src.api.registry import RunConflictError, RunRegistry
from tests.api.conftest import (
    FakeTrackedSession,
    approval_body,
    awaiting_event,
    make_result,
    terminal_event,
)

FACTORY = "src.api.registry.create_tracked_approval_supervisor_session"


def _wait_for_registry_status(
    registry: RunRegistry, run_id: str, expected: RunStatus, timeout: float = 10.0
) -> None:
    """Poll the registry directly, for tests that bypass HTTP."""
    deadline = time.monotonic() + timeout
    while True:
        observed = registry.get_run(run_id).status
        if observed is expected:
            return
        assert time.monotonic() < deadline, (
            f"run {run_id!r} stayed {observed.value!r}; expected {expected.value!r}"
        )
        time.sleep(0.01)


def test_second_approval_while_resume_is_in_flight_returns_409(
    tmp_path: Path, wait_for_status
) -> None:
    """The commit happens before dispatch, so this needs no sleep to be stable.

    The registry commits the status change, then dispatches. A worker that has
    entered resume therefore proves the commit already happened, so the second
    request must observe running.
    """
    run_id = "api-inflight"
    gate = threading.Event()
    result = make_result(tmp_path, run_id)
    fake = FakeTrackedSession(
        run_id,
        [
            awaiting_event(run_id),
            terminal_event(run_id, result, ApprovalRunStatus.COMPLETED),
        ],
        resume_gate=gate,
    )
    with TestClient(create_app(tmp_path)) as client:
        try:
            with patch(FACTORY, return_value=fake):
                client.post("/runs", json={"run_id": run_id, "time_budget_seconds": 1})
            payload = wait_for_status(client, run_id, "awaiting_approval")
            body = approval_body(payload["approval_request"])

            first = client.post(f"/runs/{run_id}/approval", json=body)
            assert first.status_code == 202
            assert first.json()["status"] == "running"

            assert fake.resume_entered.wait(timeout=5.0)
            second = client.post(f"/runs/{run_id}/approval", json=body)
            assert second.status_code == 409
            assert "not awaiting approval" in second.json()["detail"]
        finally:
            gate.set()

        wait_for_status(client, run_id, "completed")
        assert fake.resume_calls == 1


def test_simultaneous_approvals_yield_exactly_one_acceptance(tmp_path: Path) -> None:
    """Two threads racing the same pending request; one wins, one conflicts."""
    run_id = "api-race"
    result = make_result(tmp_path, run_id)
    fake = FakeTrackedSession(
        run_id,
        [
            awaiting_event(run_id),
            terminal_event(run_id, result, ApprovalRunStatus.COMPLETED),
        ],
    )
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with patch(FACTORY, return_value=fake):
            registry.create_run(RunRequest(run_id=run_id, time_budget_seconds=1))

        _wait_for_registry_status(registry, run_id, RunStatus.AWAITING_APPROVAL)

        body = ApprovalRequestBody(
            request_id=f"{run_id}:bounded_model_search:attempt_1",
            run_id=run_id,
            attempt=1,
            decision="approve",
        )
        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        outcomes_lock = threading.Lock()

        def submit() -> None:
            barrier.wait(timeout=10.0)
            try:
                registry.submit_approval(run_id, body)
                outcome = "accepted"
            except RunConflictError:
                outcome = "conflict"
            with outcomes_lock:
                outcomes.append(outcome)

        threads = [threading.Thread(target=submit) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15.0)
            assert not thread.is_alive()

        assert sorted(outcomes) == ["accepted", "conflict"]
        # The winner returns once the step is dispatched, so wait for the
        # worker to finish before counting how many times it ran.
        _wait_for_registry_status(registry, run_id, RunStatus.COMPLETED)
        assert fake.resume_calls == 1
    finally:
        registry.shutdown()


def test_retry_reopens_the_gate_for_the_next_attempt(
    tmp_path: Path, wait_for_status
) -> None:
    """Proves the guard is a state transition, not a one-shot flag."""
    run_id = "api-retry"
    result = make_result(tmp_path, run_id)
    fake = FakeTrackedSession(
        run_id,
        [
            awaiting_event(run_id, attempt=1),
            awaiting_event(run_id, attempt=2),
            terminal_event(run_id, result, ApprovalRunStatus.COMPLETED),
        ],
    )
    with TestClient(create_app(tmp_path)) as client:
        with patch(FACTORY, return_value=fake):
            client.post("/runs", json={"run_id": run_id, "time_budget_seconds": 1})

        first = wait_for_status(client, run_id, "awaiting_approval")
        first_body = approval_body(first["approval_request"])
        assert first_body["attempt"] == 1
        assert client.post(f"/runs/{run_id}/approval", json=first_body).status_code == 202

        second = wait_for_status(client, run_id, "awaiting_approval")
        second_body = approval_body(second["approval_request"])
        assert second_body["attempt"] == 2

        # Replaying the answered attempt must be rejected as already handled.
        replay = client.post(f"/runs/{run_id}/approval", json=first_body)
        assert replay.status_code == 409
        assert "already answered" in replay.json()["detail"]

        assert client.post(f"/runs/{run_id}/approval", json=second_body).status_code == 202
        wait_for_status(client, run_id, "completed")
        assert fake.resume_calls == 2


def test_independent_runs_execute_concurrently(tmp_path: Path, wait_for_status) -> None:
    gate = threading.Event()
    fakes = {
        run_id: FakeTrackedSession(
            run_id, [awaiting_event(run_id)], start_gate=gate
        )
        for run_id in ("api-parallel-a", "api-parallel-b")
    }
    with TestClient(create_app(tmp_path, max_workers=2)) as client:
        try:
            for run_id, fake in fakes.items():
                with patch(FACTORY, return_value=fake):
                    response = client.post(
                        "/runs", json={"run_id": run_id, "time_budget_seconds": 1}
                    )
                assert response.status_code == 202

            # Both workers are inside start at the same time, so the pool is
            # not serializing distinct runs behind one another.
            for fake in fakes.values():
                assert fake.start_entered.wait(timeout=5.0)
        finally:
            gate.set()

        for run_id in fakes:
            wait_for_status(client, run_id, "awaiting_approval")
