"""Same-process session and persistence tests for Day 20A."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.run_approval_supervisor import (
    SUMMARY_FILENAME,
    create_approval_supervisor_session,
    create_approval_supervisor_session_from_split,
)
from scripts.run_day13_integration import (
    TARGET_COLUMN,
    _create_synthetic_dataset,
    _is_target_feature_name,
    _split_synthetic_dataset,
)
from src.agents.approvals import (
    APPROVAL_GATE_NODE,
    APPROVAL_REQUEST_NODE,
    ApprovalResponse,
    ApprovalRunStatus,
)
from src.modeling.decision import decide_model_action as real_decide_model_action
from src.modeling.schemas import Decision, DecisionResult
from src.orchestration.nodes import RETRY_NODE
from src.orchestration.input_validation import (
    InputValidationCode,
    InputValidationError,
)


def _response(event, decision: str) -> ApprovalResponse:
    request = event.approval_request
    return ApprovalResponse(
        request_id=request.request_id,
        run_id=request.run_id,
        attempt=request.attempt,
        decision=decision,
    )


@pytest.fixture(scope="module")
def completed_approval_run(tmp_path_factory):
    artifact_root = tmp_path_factory.mktemp("day20a-completed") / "artifacts"
    session = create_approval_supervisor_session(
        artifact_root=artifact_root,
        run_id="day20a-completed-run",
        time_budget_seconds=1,
    )
    first = session.start()
    final = session.resume(_response(first, "approve"))
    return artifact_root, session, first, final


def test_approved_session_persists_json_safe_authoritative_summary(
    completed_approval_run,
) -> None:
    artifact_root, session, first, final = completed_approval_run
    summary = final.summary

    assert first.status is ApprovalRunStatus.AWAITING_APPROVAL
    assert final.status is ApprovalRunStatus.COMPLETED
    assert summary["run_id"] == session.run_id
    assert summary["supervisor_status"] == "completed"
    assert summary["execution_outcome"] == "completed"
    assert summary["approval_status"] == "approved"
    assert summary["final_decision"] == "ACCEPT"
    assert summary["approval_request_count"] == 1
    assert summary["approval_response_count"] == 1
    assert summary["dataset"]["source"] == "deterministic_synthetic"
    assert len(summary["attempt_records"]) == 1
    attempt = summary["attempt_records"][0]
    assert attempt["attempt"] == 1
    assert attempt["status"] == "completed"
    assert attempt["approval_status"] == "approved"
    assert attempt["search_configuration"]["run_id"] == session.run_id
    assert attempt["node_calls"] == [
        "search",
        "candidate_evaluation",
        "baseline_evaluation",
        "decision",
    ]
    assert attempt["candidate_evaluation"]["roc_auc"] == summary[
        "candidate_evaluation"
    ]["roc_auc"]
    assert attempt["baseline_result"]["verified_metrics"]["roc_auc"] == summary[
        "baseline_result"
    ]["verified_metrics"]["roc_auc"]
    assert attempt["decision_result"] == summary["decision_result"]
    assert summary["checkpoint"] == {
        "type": "InMemorySaver",
        "thread_id": session.run_id,
        "durable": False,
        "pending_state_persisted": False,
    }
    assert summary["node_calls"] == [
        "profile",
        "feature_engineering",
        "preprocess",
        APPROVAL_REQUEST_NODE,
        APPROVAL_GATE_NODE,
        "search",
        "candidate_evaluation",
        "baseline_evaluation",
        "decision",
    ]
    summary_path = (
        artifact_root
        / "agentic_automl"
        / "approval_runs"
        / session.run_id
        / SUMMARY_FILENAME
    )
    assert Path(summary["summary_artifact_path"]) == summary_path
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    assert json.loads(json.dumps(summary)) == summary
    for columns in (
        summary["dataset"]["train_feature_columns"],
        summary["dataset"]["validation_feature_columns"],
        summary["dataset"]["post_feature_engineering_columns"],
        summary["dataset"]["final_model_feature_columns"],
    ):
        assert not any(_is_target_feature_name(name) for name in columns)


def test_rejected_session_writes_once_without_training_or_decision(tmp_path) -> None:
    artifact_root = tmp_path / "artifacts"
    session = create_approval_supervisor_session(
        artifact_root=artifact_root,
        run_id="day20a-rejected-run",
        time_budget_seconds=1,
    )
    first = session.start()
    assert not _summary_path(artifact_root, session.run_id).exists()
    final = session.resume(_response(first, "reject"))

    assert final.status is ApprovalRunStatus.REJECTED
    assert final.summary["supervisor_status"] == "completed"
    assert final.summary["execution_outcome"] == "approval_rejected"
    assert final.summary["approval_status"] == "rejected"
    assert final.summary["final_decision"] is None
    assert "search" not in final.summary["node_calls"]
    assert final.summary["search_result"] is None
    assert final.summary["candidate_evaluation"] is None
    assert final.summary["baseline_result"] is None
    assert final.summary["decision_result"] is None
    assert final.summary["attempt_records"] == []
    assert _summary_path(artifact_root, session.run_id).exists()
    with pytest.raises(RuntimeError, match="terminated"):
        session.resume(_response(first, "reject"))


def _summary_path(artifact_root: Path, run_id: str) -> Path:
    return (
        artifact_root
        / "agentic_automl"
        / "approval_runs"
        / run_id
        / SUMMARY_FILENAME
    )


def test_invalid_responses_do_not_consume_the_pending_checkpoint(tmp_path) -> None:
    session = create_approval_supervisor_session(
        artifact_root=tmp_path / "artifacts",
        run_id="day20a-resumable-validation",
        time_budget_seconds=1,
    )
    first = session.start()
    request = first.approval_request
    original_next = session.graph.get_state(session.config).next

    invalid_values = [
        {"run_id": request.run_id},
        {
            **_response(first, "approve").to_dict(),
            "run_id": "wrong-run",
        },
        {
            **_response(first, "approve").to_dict(),
            "attempt": 99,
        },
        {
            **_response(first, "approve").to_dict(),
            "request_id": "stale-request",
        },
    ]
    for value in invalid_values:
        with pytest.raises((TypeError, ValueError)):
            session.resume(value)
        snapshot = session.graph.get_state(session.config)
        assert snapshot.next == original_next == (APPROVAL_GATE_NODE,)
        assert snapshot.values["pending_approval"] == request

    final = session.resume(_response(first, "reject"))
    assert final.status is ApprovalRunStatus.REJECTED


def test_retry_requires_a_second_approval_and_preserves_attempt_artifacts(
    tmp_path,
) -> None:
    call_count = 0

    def first_retry_then_real(
        candidate, baseline, primary_metric, minimum_improvement, retries_remaining
    ):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return DecisionResult(
                decision=Decision.RETRY,
                reason="forced RETRY for Day 20A approval routing",
                candidate_metric=None,
                baseline_metric=None,
                minimum_improvement=minimum_improvement,
                retries_remaining=retries_remaining,
            )
        return real_decide_model_action(
            candidate,
            baseline,
            primary_metric,
            minimum_improvement,
            retries_remaining,
        )

    with patch(
        "src.orchestration.nodes.decide_model_action",
        side_effect=first_retry_then_real,
    ):
        session = create_approval_supervisor_session(
            artifact_root=tmp_path / "artifacts",
            run_id="day20a-retry-run",
            time_budget_seconds=1,
            retry_budget=1,
        )
        first = session.start()
        second = session.resume(_response(first, "approve"))
        assert second.status is ApprovalRunStatus.AWAITING_APPROVAL
        assert second.approval_request.attempt == 2
        assert second.approval_request.evidence.artifact_paths["search"]["attempt_1"]
        assert session.graph.get_state(session.config).values[
            "control"
        ].final_decision is Decision.RETRY
        with pytest.raises(ValueError, match="already answered"):
            session.resume(_response(first, "approve"))
        final = session.resume(_response(second, "approve"))

    summary = final.summary
    assert final.status is ApprovalRunStatus.COMPLETED
    assert summary["attempt_count"] == 2
    assert summary["retries_used"] == 1
    assert summary["approval_request_count"] == 2
    assert [item["attempt"] for item in summary["attempt_records"]] == [1, 2]
    first_attempt, second_attempt = summary["attempt_records"]
    assert first_attempt["decision_result"]["decision"] == "RETRY"
    assert first_attempt["candidate_evaluation"]["roc_auc"] is not None
    assert first_attempt["baseline_result"]["verified_metrics"]["roc_auc"] is not None
    assert first_attempt["search_configuration"]["time_budget_seconds"] == 1.0
    assert second_attempt["search_configuration"]["time_budget_seconds"] == 2.0
    assert second_attempt["search_configuration"]["estimator_allowlist"] == [
        "lrl1",
        "rf",
    ]
    assert [
        item["request"]["attempt"] for item in summary["approval_audit"]["records"]
    ] == [1, 2]
    assert summary["node_calls"].count("profile") == 1
    assert summary["node_calls"].count("feature_engineering") == 1
    assert summary["node_calls"].count("search") == 2
    assert summary["node_calls"].count(APPROVAL_REQUEST_NODE) == 2
    assert summary["node_calls"].count(APPROVAL_GATE_NODE) == 2
    retry_index = summary["node_calls"].index(RETRY_NODE)
    assert summary["node_calls"][retry_index : retry_index + 4] == [
        RETRY_NODE,
        APPROVAL_REQUEST_NODE,
        APPROVAL_GATE_NODE,
        "search",
    ]
    assert set(summary["artifact_paths"]["search"]) == {"attempt_1", "attempt_2"}
    assert summary["supervisor_audit"]["handoffs"][3]["decision"] == "RETRY"
    assert summary["supervisor_audit"]["handoffs"][4]["attempt"] == 2


def test_builder_called_once_and_thread_id_matches_run_id(tmp_path) -> None:
    from scripts import run_approval_supervisor as runner

    real_builder = runner.build_approval_supervisor_graph
    with patch(
        "scripts.run_approval_supervisor.build_approval_supervisor_graph",
        wraps=real_builder,
    ) as builder:
        session = create_approval_supervisor_session(
            artifact_root=tmp_path / "artifacts",
            run_id="day20a-one-builder",
            time_budget_seconds=1,
        )
    builder.assert_called_once()
    assert session.config == {
        "configurable": {"thread_id": "day20a-one-builder"}
    }


def test_uncaught_graph_error_persists_failed_summary(tmp_path) -> None:
    artifact_root = tmp_path / "artifacts"
    session = create_approval_supervisor_session(
        artifact_root=artifact_root,
        run_id="day20a-uncaught",
        time_budget_seconds=1,
    )
    with patch.object(session.graph, "invoke", side_effect=RuntimeError("forced crash")):
        event = session.start()

    assert event.status is ApprovalRunStatus.FAILED
    assert event.summary["supervisor_status"] == "failed"
    assert event.summary["execution_outcome"] == "uncaught_exception"
    assert event.summary["uncaught_exception"] == {
        "type": "RuntimeError",
        "message": "forced crash",
    }
    assert event.summary["attempt_records"] == []
    assert json.loads(
        _summary_path(artifact_root, session.run_id).read_text(encoding="utf-8")
    ) == event.summary


def test_uncaught_error_after_training_preserves_reached_attempt_evidence(
    tmp_path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    session = create_approval_supervisor_session(
        artifact_root=artifact_root,
        run_id="day20a-post-training-crash",
        time_budget_seconds=1,
    )
    first = session.start()
    compiled_graph = session.graph

    class RaiseAfterCompletedInvoke:
        def get_state(self, config):
            return compiled_graph.get_state(config)

        def invoke(self, value, config):
            compiled_graph.invoke(value, config=config)
            raise RuntimeError("forced post-training crash")

    session.graph = RaiseAfterCompletedInvoke()
    final = session.resume(_response(first, "approve"))

    assert final.status is ApprovalRunStatus.FAILED
    assert final.summary["execution_outcome"] == "uncaught_exception"
    assert final.summary["final_decision"] is None
    assert len(final.summary["attempt_records"]) == 1
    attempt = final.summary["attempt_records"][0]
    assert attempt["status"] == "failed"
    assert attempt["node_calls"] == [
        "search",
        "candidate_evaluation",
        "baseline_evaluation",
        "decision",
    ]
    assert attempt["search_result"] is not None
    assert attempt["candidate_evaluation"] is not None
    assert attempt["baseline_result"] is not None
    assert attempt["decision_result"]["decision"] == "ACCEPT"
    assert attempt["errors"]["uncaught_exception"] == [
        "RuntimeError: forced post-training crash"
    ]


def test_node_failed_attempt_records_only_reached_evidence(tmp_path) -> None:
    artifact_root = tmp_path / "artifacts"
    session = create_approval_supervisor_session(
        artifact_root=artifact_root,
        run_id="day20a-attempt-failure",
        time_budget_seconds=1,
    )
    first = session.start()

    with patch(
        "src.orchestration.nodes.run_model_search",
        side_effect=RuntimeError("forced search failure"),
    ):
        final = session.resume(_response(first, "approve"))

    assert final.status is ApprovalRunStatus.FAILED
    assert len(final.summary["attempt_records"]) == 1
    attempt = final.summary["attempt_records"][0]
    assert attempt["status"] == "failed"
    assert attempt["node_calls"] == ["search"]
    assert attempt["search_result"] is None
    assert attempt["candidate_evaluation"] is None
    assert attempt["baseline_result"] is None
    assert attempt["decision_result"] is None
    assert attempt["artifact_paths"] == {}
    assert attempt["errors"]["search"] == [
        "search stage raised RuntimeError: forced search failure"
    ]


def test_existing_evidence_and_invalid_inputs_fail_before_graph_build(tmp_path) -> None:
    artifact_root = tmp_path / "artifacts"
    existing = artifact_root / "agentic_automl" / "approval_runs" / "day20a-existing"
    existing.mkdir(parents=True)

    with patch("scripts.run_approval_supervisor.build_approval_supervisor_graph") as builder:
        with pytest.raises(FileExistsError, match="already has artifacts"):
            create_approval_supervisor_session(
                artifact_root=artifact_root,
                run_id="day20a-existing",
                time_budget_seconds=1,
            )
        builder.assert_not_called()

    for kwargs in (
        {"run_id": ""},
        {"run_id": "../unsafe"},
        {"time_budget_seconds": 0},
        {"retry_budget": -1},
        {"minimum_improvement": -1},
    ):
        with pytest.raises(ValueError):
            create_approval_supervisor_session(
                artifact_root=tmp_path / "invalid-artifacts",
                **kwargs,
            )


def test_generated_run_id_uses_day20a_namespace(tmp_path) -> None:
    session = create_approval_supervisor_session(
        artifact_root=tmp_path / "artifacts",
        time_budget_seconds=1,
    )
    assert re.fullmatch(r"day20a-[0-9a-f]{12}", session.run_id)


def test_prepared_split_seam_reuses_day20a_graph_and_dataset_source(tmp_path) -> None:
    from scripts import run_approval_supervisor as runner

    split = _split_synthetic_dataset(_create_synthetic_dataset())
    real_builder = runner.build_approval_supervisor_graph
    with patch(
        "scripts.run_approval_supervisor.build_approval_supervisor_graph",
        wraps=real_builder,
    ) as builder:
        session = create_approval_supervisor_session_from_split(
            *split,
            artifact_root=tmp_path / "artifacts",
            run_id="day21a-prepared-split",
            time_budget_seconds=1,
            dataset_source="day21a:test_scenario",
        )
    first = session.start()
    final = session.resume(_response(first, "reject"))

    builder.assert_called_once()
    assert final.summary["dataset"]["source"] == "day21a:test_scenario"
    assert final.summary["dataset"]["train_feature_columns"] == list(
        split[0].columns
    )


def test_prepared_split_rejects_exact_target_before_graph_build(tmp_path) -> None:
    X_train, y_train, X_val, y_val = _split_synthetic_dataset(
        _create_synthetic_dataset()
    )
    X_train[TARGET_COLUMN] = y_train
    X_val[TARGET_COLUMN] = y_val

    with patch(
        "scripts.run_approval_supervisor.build_approval_supervisor_graph"
    ) as builder, pytest.raises(InputValidationError) as caught:
        create_approval_supervisor_session_from_split(
            X_train,
            y_train,
            X_val,
            y_val,
            artifact_root=tmp_path / "artifacts",
            run_id="day21a-exact-target",
            time_budget_seconds=1,
        )
    assert caught.value.issue.code is InputValidationCode.TARGET_LEAKAGE
    builder.assert_not_called()


def test_non_finite_metric_is_null_encoded_with_exact_reporting_marker(
    tmp_path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    session = create_approval_supervisor_session(
        artifact_root=artifact_root,
        run_id="day21b-non-finite-reporting",
        time_budget_seconds=1,
    )
    summary_path = _summary_path(artifact_root, session.run_id)
    raw_summary = {
        "run_id": session.run_id,
        "supervisor_status": "completed",
        "execution_outcome": "completed",
        "degraded_summary": False,
        "approval_status": "approved",
        "final_decision": "ACCEPT",
        "candidate_evaluation": {"roc_auc": float("nan")},
        "summary_construction_error": None,
        "summary_artifact_path": summary_path,
    }
    with patch.object(session, "_capture_attempt_records"), patch.object(
        session, "_build_summary", return_value=raw_summary
    ):
        event = session._terminal_event(session.initial_state)

    assert math.isnan(raw_summary["candidate_evaluation"]["roc_auc"])
    assert event.summary["candidate_evaluation"]["roc_auc"] is None
    assert event.summary["reporting_encoding"]["non_finite_fields"] == [
        {
            "path": "/candidate_evaluation/roc_auc",
            "reason": "non_finite_numeric",
            "source_value": "NaN",
        }
    ]
    persisted = json.loads(summary_path.read_text(encoding="utf-8"))
    assert persisted == event.summary
    json.dumps(persisted, allow_nan=False)
    assert not (summary_path.parent / f".{SUMMARY_FILENAME}.tmp").exists()


def test_summary_capture_failure_persists_fixed_schema_degraded_summary(
    tmp_path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    session = create_approval_supervisor_session(
        artifact_root=artifact_root,
        run_id="day21b-degraded-summary",
        time_budget_seconds=1,
    )
    with patch.object(
        session,
        "_capture_attempt_records",
        side_effect=RuntimeError("forced attempt capture failure"),
    ), patch(
        "scripts.run_approval_supervisor.build_approval_audit",
        side_effect=ValueError("forced approval projection failure"),
    ):
        event = session._terminal_event(session.initial_state)

    assert event.status is ApprovalRunStatus.FAILED
    summary = event.summary
    assert summary["degraded_summary"] is True
    assert summary["execution_outcome"] == "summary_construction_failure"
    assert summary["approval_status"] == "unknown"
    assert summary["final_decision"] is None
    assert summary["attempt_records"] == []
    assert summary["summary_construction_error"] == {
        "type": "RuntimeError",
        "message": "forced attempt capture failure",
    }
    assert summary["reporting_encoding"]["non_finite_fields"] == []
    assert "candidate_evaluation" not in summary
    assert "baseline_result" not in summary
    assert "decision_result" not in summary
    assert "search_result" not in summary
    summary_path = Path(summary["summary_artifact_path"])
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    json.dumps(summary, allow_nan=False)


def test_atomic_summary_persistence_failure_does_not_terminalize_session(
    tmp_path,
) -> None:
    session = create_approval_supervisor_session(
        artifact_root=tmp_path / "artifacts",
        run_id="day21b-persistence-failure",
        time_budget_seconds=1,
    )
    with patch.object(session, "_capture_attempt_records"), patch.object(
        session,
        "_build_summary",
        return_value={
            "run_id": session.run_id,
            "supervisor_status": "failed",
            "approval_status": "unknown",
            "final_decision": None,
        },
    ), patch(
        "scripts.run_approval_supervisor._write_json_atomically",
        side_effect=OSError("forced write failure"),
    ), pytest.raises(OSError, match="forced write failure"):
        session._terminal_event(session.initial_state)

    assert session._terminal is False
