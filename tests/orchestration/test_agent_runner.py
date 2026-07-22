"""Public-runner tests for the Day 18B multi-agent supervisor."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from langgraph.errors import GraphRecursionError

import scripts.run_agent_supervisor as runner_module
from scripts.run_agent_supervisor import (
    SUMMARY_FILENAME,
    _generate_run_id,
    main,
    run_agent_supervisor,
)
from scripts.run_day13_integration import TARGET_COLUMN, _is_target_feature_name
from scripts.run_orchestration_graph import run_orchestration_workflow
from src.agents.contracts import AgentRole
from src.agents.supervisor import build_supervisor_graph
from src.modeling.decision import decide_model_action as real_decide_model_action
from src.modeling.schemas import Decision, DecisionResult
from src.orchestration.nodes import RETRY_NODE, RETRY_PLACEHOLDER_KEY


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory):
    artifact_root = tmp_path_factory.mktemp("day18b-completed") / "artifacts"
    run_id = "day18b-completed-run"
    summary = run_agent_supervisor(
        artifact_root=artifact_root,
        run_id=run_id,
        time_budget_seconds=1,
    )
    return artifact_root, run_id, summary


def _all_registered_paths(summary: dict) -> list[Path]:
    paths: list[Path] = []
    for attempts in summary["artifact_paths"].values():
        for fields in attempts.values():
            paths.extend(Path(value) for value in fields.values())
    return paths


def test_runner_completes_roles_and_persists_equal_json(completed_run) -> None:
    artifact_root, run_id, summary = completed_run

    assert summary["run_id"] == run_id
    assert summary["current_stage"] == "finalized"
    assert summary["final_decision"] in {"ACCEPT", "STOP"}
    assert summary["supervisor_status"] == "completed"
    assert summary["agent_calls"] == [
        "data_agent",
        "feature_agent",
        "training_agent",
        "evaluation_agent",
    ]
    assert summary["supervisor_audit"]["agent_calls"] == summary["agent_calls"]
    assert [item["role"] for item in summary["supervisor_audit"]["handoffs"]] == (
        summary["agent_calls"]
    )
    assert summary["node_calls"] == [
        "profile",
        "feature_engineering",
        "preprocess",
        "search",
        "candidate_evaluation",
        "baseline_evaluation",
        "decision",
    ]

    summary_path = (
        artifact_root
        / "agentic_automl"
        / "supervisor_runs"
        / run_id
        / SUMMARY_FILENAME
    )
    assert summary_path.exists()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    assert json.loads(json.dumps(summary)) == summary


def test_runner_preserves_run_scope_artifacts_and_target_boundaries(
    completed_run,
) -> None:
    _artifact_root, run_id, summary = completed_run
    dataset = summary["dataset"]

    assert summary["search_configuration"]["run_id"] == run_id
    assert summary["search_result"]["run_id"] == run_id
    assert summary["supervisor_audit"]["run_id"] == run_id
    for handoff in summary["supervisor_audit"]["handoffs"]:
        assert handoff["run_id"] == run_id
    for boundary in (
        "train_feature_columns",
        "validation_feature_columns",
        "post_feature_engineering_columns",
        "post_feature_engineering_validation_columns",
        "final_model_feature_columns",
    ):
        assert dataset[boundary]
        assert not any(_is_target_feature_name(name) for name in dataset[boundary])
    assert TARGET_COLUMN == dataset["target_column"]

    paths = _all_registered_paths(summary)
    assert paths
    for artifact_path in paths:
        assert artifact_path.exists(), artifact_path
        assert run_id in artifact_path.parts


def test_runner_records_cross_role_retry_and_preserves_attempts(tmp_path) -> None:
    call_count = 0

    def first_retry_then_real(
        candidate, baseline, primary_metric, minimum_improvement, retries_remaining
    ):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return DecisionResult(
                decision=Decision.RETRY,
                reason="forced RETRY to verify the Day 18B runner",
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
        summary = run_agent_supervisor(
            artifact_root=tmp_path / "artifacts",
            run_id="day18b-retry-run",
            time_budget_seconds=1,
            retry_budget=1,
        )

    assert summary["attempt_count"] == 2
    assert summary["retries_used"] == 1
    assert summary["node_calls"].count(RETRY_NODE) == 1
    assert summary["node_calls"].count("search") == 2
    assert summary["agent_calls"] == [
        "data_agent",
        "feature_agent",
        "training_agent",
        "evaluation_agent",
        "training_agent",
        "evaluation_agent",
    ]
    assert summary["supervisor_audit"]["handoffs"][3]["decision"] == "RETRY"
    assert summary["supervisor_audit"]["handoffs"][4]["attempt"] == 2
    assert set(summary["artifact_paths"]["search"]) == {"attempt_1", "attempt_2"}
    assert set(summary["artifact_paths"]["baseline_evaluation"]) == {
        "attempt_1",
        "attempt_2",
    }
    assert RETRY_PLACEHOLDER_KEY in summary["warnings"]
    assert all(path.exists() for path in _all_registered_paths(summary))


def test_runner_persists_a_json_safe_failed_run(tmp_path) -> None:
    with patch(
        "src.orchestration.nodes.profile_dataframe",
        side_effect=RuntimeError("forced runner profile failure"),
    ):
        summary = run_agent_supervisor(
            artifact_root=tmp_path / "artifacts",
            run_id="day18b-failed-run",
            time_budget_seconds=1,
        )

    assert summary["supervisor_status"] == "failed"
    assert summary["current_stage"] == "profile"
    assert summary["final_decision"] is None
    assert summary["node_calls"] == ["profile"]
    assert summary["search_result"] is None
    assert summary["candidate_evaluation"] is None
    assert summary["baseline_result"] is None
    assert summary["decision_result"] is None
    assert summary["dataset"]["final_model_feature_columns"] == []
    assert "forced runner profile failure" in summary["error_state"]["profile"][0]
    assert json.loads(Path(summary["summary_artifact_path"]).read_text()) == summary


def test_runner_persists_uncaught_recursion_with_caller_owned_partial_state(
    tmp_path,
) -> None:
    with patch(
        "src.orchestration.nodes.profile_dataframe",
        side_effect=RuntimeError("forced runner profile failure"),
    ):
        node_failure = run_agent_supervisor(
            artifact_root=tmp_path / "node-failure-artifacts",
            run_id="day18b-node-failure-control",
            time_budget_seconds=1,
            retry_budget=100,
        )

    assert node_failure["execution_outcome"] == "node_recorded_failure"
    assert node_failure["uncaught_exception"] is None
    assert node_failure["partial_evidence"] is None

    captured: dict[str, object] = {}
    with patch(
        "src.agents.supervisor.route_from_supervisor",
        return_value=AgentRole.DATA.value,
    ), patch(
        "src.orchestration.nodes.profile_dataframe",
        side_effect=RuntimeError("forced recursive profiling failure"),
    ):
        compiled_supervisor = build_supervisor_graph()

        class CapturingSupervisor:
            def invoke(self, state):
                captured["invoke_state"] = state
                return compiled_supervisor.invoke(state)

        with patch(
            "scripts.run_agent_supervisor.build_supervisor_graph",
            return_value=CapturingSupervisor(),
        ), patch(
            "scripts.run_agent_supervisor._partial_result_from_state",
            wraps=runner_module._partial_result_from_state,
        ) as partial_builder:
            summary = run_agent_supervisor(
                artifact_root=tmp_path / "recursion-artifacts",
                run_id="day18b-recursion-crash",
                time_budget_seconds=1,
                retry_budget=100,
            )

    partial_builder.assert_called_once()
    assert partial_builder.call_args.args[0] is captured["invoke_state"]
    assert summary["supervisor_status"] == "failed"
    assert summary["execution_outcome"] == "uncaught_exception"
    assert summary["uncaught_exception"]["type"] == GraphRecursionError.__name__
    assert "Recursion limit of 30 reached" in summary["uncaught_exception"]["message"]
    assert summary["partial_evidence"] == {
        "available": True,
        "source": "caller_owned_graph_state",
        "langgraph_exception_state_available": False,
    }
    assert summary["current_stage"] == "profile"
    assert summary["final_decision"] is None
    assert summary["supervisor_audit"]["status"] == "failed"
    assert summary["supervisor_audit"]["final_decision"] is None
    assert summary["attempt_count"] == 1
    assert summary["retries_used"] == 0
    assert len(summary["node_calls"]) > 1
    assert set(summary["node_calls"]) == {"profile"}
    assert len(summary["error_state"]["profile"]) == len(summary["node_calls"])
    assert all(
        "forced recursive profiling failure" in message
        for message in summary["error_state"]["profile"]
    )
    summary_path = Path(summary["summary_artifact_path"])
    assert summary_path.exists()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    assert json.loads(json.dumps(summary)) == summary


@pytest.mark.parametrize(
    "kwargs,error_message",
    [
        ({"run_id": ""}, "run_id"),
        ({"run_id": "../unsafe"}, "run_id"),
        ({"time_budget_seconds": 0.5}, "at least 1 second"),
        ({"time_budget_seconds": float("inf")}, "at least 1 second"),
        ({"retry_budget": -1}, "retry_budget"),
        ({"retry_budget": True}, "retry_budget"),
        ({"minimum_improvement": -0.1}, "minimum_improvement"),
        ({"minimum_improvement": float("nan")}, "minimum_improvement"),
    ],
)
def test_invalid_inputs_fail_before_artifact_creation(
    tmp_path, kwargs, error_message
) -> None:
    artifact_root = tmp_path / "artifacts"
    with pytest.raises(ValueError, match=error_message):
        run_agent_supervisor(artifact_root=artifact_root, **kwargs)
    assert not artifact_root.exists()


def test_existing_summary_or_possible_attempt_is_not_overwritten(
    completed_run, tmp_path
) -> None:
    artifact_root, run_id, summary = completed_run
    summary_path = Path(summary["summary_artifact_path"])
    original = summary_path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError, match="already has artifacts"):
        run_agent_supervisor(
            artifact_root=artifact_root,
            run_id=run_id,
            time_budget_seconds=1,
        )
    assert summary_path.read_text(encoding="utf-8") == original

    attempt_root = tmp_path / "attempt-artifacts"
    existing_attempt = (
        attempt_root
        / "attempt_2"
        / "agentic_automl"
        / "runs"
        / "day18b-existing-attempt"
    )
    existing_attempt.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="already has artifacts"):
        run_agent_supervisor(
            artifact_root=attempt_root,
            run_id="day18b-existing-attempt",
            time_budget_seconds=1,
            retry_budget=1,
        )


def test_generated_run_ids_are_safe_and_unique() -> None:
    first = _generate_run_id()
    second = _generate_run_id()
    assert first != second
    assert re.fullmatch(r"day18b-[0-9a-f]{12}", first)
    assert re.fullmatch(r"day18b-[0-9a-f]{12}", second)


def test_runner_uses_the_day18b_generated_id_namespace(tmp_path) -> None:
    with patch(
        "src.orchestration.nodes.profile_dataframe",
        side_effect=RuntimeError("stop after generated ID is accepted"),
    ):
        summary = run_agent_supervisor(
            artifact_root=tmp_path / "artifacts",
            time_budget_seconds=1,
        )

    assert re.fullmatch(r"day18b-[0-9a-f]{12}", summary["run_id"])
    assert summary["run_id"] in Path(summary["summary_artifact_path"]).parts


def test_cli_prints_returned_summary_as_json(capsys, tmp_path) -> None:
    expected = {"run_id": "day18b-cli-test", "supervisor_status": "completed"}
    argv = [
        "run_agent_supervisor.py",
        "--artifact-root",
        str(tmp_path / "artifacts"),
        "--run-id",
        "day18b-cli-test",
        "--time-budget-seconds",
        "2",
        "--retry-budget",
        "1",
        "--minimum-improvement",
        "0.1",
    ]
    with patch.object(sys, "argv", argv), patch(
        "scripts.run_agent_supervisor.run_agent_supervisor", return_value=expected
    ) as workflow:
        main()

    assert json.loads(capsys.readouterr().out) == expected
    workflow.assert_called_once_with(
        artifact_root=tmp_path / "artifacts",
        run_id="day18b-cli-test",
        time_budget_seconds=2.0,
        retry_budget=1,
        minimum_improvement=0.1,
    )


def test_supervisor_builder_is_called_once_and_flat_graph_is_not_imported(
    tmp_path,
) -> None:
    with patch(
        "scripts.run_agent_supervisor.build_supervisor_graph",
        wraps=build_supervisor_graph,
    ) as builder, patch(
        "src.orchestration.nodes.profile_dataframe",
        side_effect=RuntimeError("stop after the first role"),
    ):
        run_agent_supervisor(
            artifact_root=tmp_path / "artifacts",
            run_id="day18b-single-build",
            time_budget_seconds=1,
        )

    builder.assert_called_once_with()
    assert not hasattr(runner_module, "build_graph")


def test_decision_and_primary_metric_match_day14e(completed_run, tmp_path) -> None:
    _artifact_root, _run_id, supervisor_summary = completed_run
    flat_summary = run_orchestration_workflow(
        artifact_root=tmp_path / "flat-artifacts",
        run_id="day14e-parity-run",
        time_budget_seconds=1,
    )

    assert supervisor_summary["final_decision"] == flat_summary["final_decision"]
    assert supervisor_summary["candidate_evaluation"]["roc_auc"] == (
        flat_summary["candidate_evaluation"]["roc_auc"]
    )
