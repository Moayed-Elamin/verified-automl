"""Registry behavior without HTTP: error translation and failure polarity."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agents.approvals import ApprovalRunStatus
from src.api.contracts import RunRequest, RunStatus
from src.api.registry import (
    RunConflictError,
    RunNotFoundError,
    RunRegistry,
    RunRequestError,
    SummaryNotReadyError,
)
from tests.api.conftest import (
    FakeTrackedSession,
    awaiting_event,
    make_result,
    terminal_event,
)

FACTORY = "src.api.registry.create_tracked_approval_supervisor_session"


def _wait_until(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not reached before the deadline")


def test_unknown_run_raises_not_found(tmp_path: Path) -> None:
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with pytest.raises(RunNotFoundError):
            registry.get_run("absent")
        with pytest.raises(RunNotFoundError):
            registry.read_summary_bytes("absent")
    finally:
        registry.shutdown()


def test_existing_artifacts_translate_to_a_conflict(tmp_path: Path) -> None:
    run_id = "api-existing"
    (tmp_path / "agentic_automl" / "tracking_runs" / run_id).mkdir(parents=True)
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with pytest.raises(RunConflictError):
            registry.create_run(RunRequest(run_id=run_id, time_budget_seconds=1))
    finally:
        registry.shutdown()


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_id": "../unsafe"},
        {"time_budget_seconds": 0},
        {"retry_budget": -1},
        {"minimum_improvement": -1.0},
    ],
)
def test_invalid_parameters_translate_to_a_request_error(
    tmp_path: Path, overrides: dict
) -> None:
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        request = RunRequest(**{"time_budget_seconds": 1, **overrides})
        with pytest.raises(RunRequestError):
            registry.create_run(request)
    finally:
        registry.shutdown()


def test_duplicate_run_id_conflicts_before_any_artifact_exists(tmp_path: Path) -> None:
    """The on-disk guards cannot see a run that has not reached terminal."""
    run_id = "api-duplicate"
    gate = threading.Event()
    fake = FakeTrackedSession(
        run_id, [awaiting_event(run_id)], start_gate=gate
    )
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with patch(FACTORY, return_value=fake):
            registry.create_run(RunRequest(run_id=run_id, time_budget_seconds=1))
            assert fake.start_entered.wait(timeout=5.0)
            assert not (tmp_path / "agentic_automl").exists()

            with pytest.raises(RunConflictError):
                registry.create_run(RunRequest(run_id=run_id, time_budget_seconds=1))
    finally:
        gate.set()
        registry.shutdown()


def test_escaped_exception_records_failed_with_error_and_no_result(
    tmp_path: Path,
) -> None:
    run_id = "api-escaped"
    fake = FakeTrackedSession(run_id, [], raise_on_start=RuntimeError("boom"))
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with patch(FACTORY, return_value=fake):
            registry.create_run(RunRequest(run_id=run_id, time_budget_seconds=1))
        _wait_until(lambda: registry.get_run(run_id).status is RunStatus.FAILED)

        snapshot = registry.get_run(run_id)
        assert snapshot.result is None
        assert snapshot.error is not None
        assert snapshot.error.type == "RuntimeError"
        assert snapshot.error.message == "boom"
        with pytest.raises(SummaryNotReadyError):
            registry.read_summary_bytes(run_id)
    finally:
        registry.shutdown()


def test_graph_recorded_failure_records_failed_with_result_and_no_error(
    tmp_path: Path,
) -> None:
    """A failure the session already caught arrives as an ordinary result."""
    run_id = "api-recorded"
    result = make_result(
        tmp_path, run_id, supervisor_status="failed", final_decision=None
    )
    fake = FakeTrackedSession(
        run_id,
        [terminal_event(run_id, result, ApprovalRunStatus.FAILED)],
    )
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with patch(FACTORY, return_value=fake):
            registry.create_run(RunRequest(run_id=run_id, time_budget_seconds=1))
        _wait_until(lambda: registry.get_run(run_id).status is RunStatus.FAILED)

        snapshot = registry.get_run(run_id)
        assert snapshot.error is None
        assert snapshot.result is not None
        assert snapshot.result["supervisor_status"] == "failed"
        assert registry.read_summary_bytes(run_id)
    finally:
        registry.shutdown()


def test_empty_exception_message_falls_back_to_the_type_name(tmp_path: Path) -> None:
    run_id = "api-silent"
    fake = FakeTrackedSession(run_id, [], raise_on_start=RuntimeError())
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with patch(FACTORY, return_value=fake):
            registry.create_run(RunRequest(run_id=run_id, time_budget_seconds=1))
        _wait_until(lambda: registry.get_run(run_id).status is RunStatus.FAILED)
        assert registry.get_run(run_id).error.message == "RuntimeError"
    finally:
        registry.shutdown()


def test_summary_before_terminal_is_not_ready(tmp_path: Path) -> None:
    run_id = "api-pending-summary"
    gate = threading.Event()
    fake = FakeTrackedSession(run_id, [awaiting_event(run_id)], start_gate=gate)
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        with patch(FACTORY, return_value=fake):
            registry.create_run(RunRequest(run_id=run_id, time_budget_seconds=1))
        with pytest.raises(SummaryNotReadyError):
            registry.read_summary_bytes(run_id)
    finally:
        gate.set()
        registry.shutdown()


def test_shutdown_is_idempotent_and_rejects_new_runs(tmp_path: Path) -> None:
    registry = RunRegistry(artifact_root=tmp_path)
    registry.shutdown()
    registry.shutdown()
    with pytest.raises(RunConflictError):
        registry.create_run(RunRequest(time_budget_seconds=1))


def test_run_count_reports_registered_runs(tmp_path: Path) -> None:
    run_id = "api-count"
    gate = threading.Event()
    fake = FakeTrackedSession(run_id, [awaiting_event(run_id)], start_gate=gate)
    registry = RunRegistry(artifact_root=tmp_path)
    try:
        assert registry.run_count() == 0
        with patch(FACTORY, return_value=fake):
            registry.create_run(RunRequest(run_id=run_id, time_budget_seconds=1))
        assert registry.run_count() == 1
    finally:
        gate.set()
        registry.shutdown()
