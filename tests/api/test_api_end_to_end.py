"""Real sessions driven entirely over HTTP.

These are the only API tests that run bounded model search. Each module-scoped
fixture performs one real run at a one-second search budget, and the assertions
below share it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts.run_approval_supervisor import SUMMARY_FILENAME
from scripts.run_tracked_approval_supervisor import TRACKING_SUMMARY_FILENAME
from src.api.app import create_app
from tests.api.conftest import _wait_for_status, approval_body

RUN_TIMEOUT_SECONDS = 180.0


def _drive(artifact_root: Path, run_id: str, decision: str):
    app = create_app(artifact_root)
    with TestClient(app) as client:
        started = client.post(
            "/runs", json={"run_id": run_id, "time_budget_seconds": 1}
        )
        assert started.status_code == 202, started.text
        assert started.json()["status"] == "running"

        pending = _wait_for_status(
            client, run_id, "awaiting_approval", timeout=RUN_TIMEOUT_SECONDS
        )
        answered = client.post(
            f"/runs/{run_id}/approval",
            json=approval_body(pending["approval_request"], decision),
        )
        assert answered.status_code == 202, answered.text

        final = _wait_for_status(
            client,
            run_id,
            "completed",
            "rejected",
            "failed",
            timeout=RUN_TIMEOUT_SECONDS,
        )
        yield client, final


@pytest.fixture(scope="module")
def approved_run(tmp_path_factory):
    artifact_root = tmp_path_factory.mktemp("day23-approved") / "artifacts"
    run_id = "day23-approved-run"
    for client, final in _drive(artifact_root, run_id, "approve"):
        yield client, run_id, artifact_root, final


@pytest.fixture(scope="module")
def rejected_run(tmp_path_factory):
    artifact_root = tmp_path_factory.mktemp("day23-rejected") / "artifacts"
    run_id = "day23-rejected-run"
    for client, final in _drive(artifact_root, run_id, "reject"):
        yield client, run_id, artifact_root, final


def test_approved_run_completes_with_tracked_evidence(approved_run) -> None:
    _, run_id, _, final = approved_run
    assert final["status"] == "completed"
    assert final["approval_request"] is None
    assert final["error"] is None
    assert final["result"]["run_id"] == run_id
    assert final["result"]["approval_status"] == "approved"
    assert final["result"]["tracking_status"] == "disabled"
    assert final["result"]["approval_summary"]["run_id"] == run_id


def test_approved_run_persists_both_artifacts(approved_run) -> None:
    _, run_id, artifact_root, final = approved_run
    summary_path = (
        artifact_root / "agentic_automl" / "approval_runs" / run_id / SUMMARY_FILENAME
    )
    tracking_path = (
        artifact_root
        / "agentic_automl"
        / "tracking_runs"
        / run_id
        / TRACKING_SUMMARY_FILENAME
    )
    assert summary_path.is_file()
    assert tracking_path.is_file()
    assert final["result"]["tracking_summary_path"] == str(tracking_path)


def test_summary_endpoint_is_byte_identical_to_the_artifact(approved_run) -> None:
    client, run_id, artifact_root, _ = approved_run
    path = (
        artifact_root / "agentic_automl" / "approval_runs" / run_id / SUMMARY_FILENAME
    )
    response = client.get(f"/runs/{run_id}/summary")
    assert response.status_code == 200
    assert response.content == path.read_bytes()
    assert response.json() == json.loads(path.read_text(encoding="utf-8"))


def test_second_approval_on_a_finished_run_conflicts(approved_run) -> None:
    client, run_id, _, _ = approved_run
    body = approval_body(
        {
            "request_id": f"{run_id}:bounded_model_search:attempt_1",
            "run_id": run_id,
            "attempt": 1,
        }
    )
    response = client.post(f"/runs/{run_id}/approval", json=body)
    assert response.status_code == 409
    assert "not awaiting approval" in response.json()["detail"]


def test_reusing_a_run_id_in_a_fresh_process_conflicts(approved_run) -> None:
    """A new registry has no memory of the run, so the on-disk guard fires."""
    _, run_id, artifact_root, _ = approved_run
    with TestClient(create_app(artifact_root)) as client:
        response = client.post(
            "/runs", json={"run_id": run_id, "time_budget_seconds": 1}
        )
    assert response.status_code == 409
    assert run_id in response.json()["detail"]


def test_rejected_run_terminates_without_a_decision(rejected_run) -> None:
    _, run_id, artifact_root, final = rejected_run
    assert final["status"] == "rejected"
    assert final["error"] is None
    assert final["result"]["approval_status"] == "rejected"
    assert final["result"]["final_decision"] is None

    summary_path = (
        artifact_root / "agentic_automl" / "approval_runs" / run_id / SUMMARY_FILENAME
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["execution_outcome"] == "approval_rejected"
