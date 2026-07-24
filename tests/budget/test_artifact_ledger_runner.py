"""Artifact-quota integration over the canonical approval runner."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_approval_supervisor import (
    SUMMARY_FILENAME,
    create_approval_supervisor_session,
)
from src.agents.approvals import ApprovalResponse, ApprovalRunStatus
from src.budget.deadline import RUN_BUDGET_ERROR_KEY
from src.budget.ledger import ArtifactLedger


def _response(event, decision: str) -> ApprovalResponse:
    request = event.approval_request
    return ApprovalResponse(
        request_id=request.request_id,
        run_id=request.run_id,
        attempt=request.attempt,
        decision=decision,
    )


def test_default_run_records_ledger_evidence_and_counts_summaries(tmp_path) -> None:
    artifact_root = tmp_path / "artifacts"
    session = create_approval_supervisor_session(
        artifact_root=artifact_root,
        run_id="day24-ledger-normal",
        time_budget_seconds=1,
    )
    first = session.start()
    final = session.resume(_response(first, "approve"))

    assert final.status is ApprovalRunStatus.COMPLETED
    ledger_evidence = final.summary["budget_evidence"]["artifact_ledger"]
    assert ledger_evidence["violated"] is False
    # Attempt artifacts were charged post-hoc and the summary itself was
    # reserved before writing, so committed bytes are non-zero. The summary
    # snapshot was taken before its own commit completed, so compare against
    # the live ledger.
    assert session.artifact_ledger.snapshot()["committed_bytes"] > 0

    summary_path = (
        artifact_root
        / "agentic_automl"
        / "approval_runs"
        / "day24-ledger-normal"
        / SUMMARY_FILENAME
    )
    persisted = json.loads(summary_path.read_text(encoding="utf-8"))
    assert persisted["budget_evidence"]["policy"]["max_artifact_bytes"] == 1024**3


def test_quota_violation_terminates_with_immutable_evidence(tmp_path) -> None:
    """Over-quota inner artifacts end the run; nothing is deleted to recover."""
    artifact_root = tmp_path / "artifacts"
    run_id = "day24-ledger-violated"
    session = create_approval_supervisor_session(
        artifact_root=artifact_root,
        run_id=run_id,
        time_budget_seconds=1,
    )
    # Replace the ledger with a tiny quota, then plant an inner-authority
    # artifact larger than the ordinary ceiling before the first step runs.
    session.artifact_ledger = ArtifactLedger(20_000, terminal_reserve_bytes=10_000)
    planted = (
        artifact_root / "attempt_1" / "agentic_automl" / "runs" / run_id / "filler.bin"
    )
    planted.parent.mkdir(parents=True)
    planted.write_bytes(b"x" * 50_000)

    event = session.start()

    assert event.status is ApprovalRunStatus.FAILED
    summary = event.summary
    assert summary["supervisor_status"] == "failed"
    messages = summary["error_state"][RUN_BUDGET_ERROR_KEY]
    assert any("Artifact quota" in message for message in messages)
    ledger_evidence = summary["budget_evidence"]["artifact_ledger"]
    assert ledger_evidence["violated"] is True
    assert ledger_evidence["quota_bytes"] == 20_000

    # Evidence is immutable: the planted file was never deleted, and the
    # terminal summary was still persisted through the terminal reserve.
    assert planted.stat().st_size == 50_000
    summary_path = (
        artifact_root / "agentic_automl" / "approval_runs" / run_id / SUMMARY_FILENAME
    )
    assert summary_path.is_file()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
