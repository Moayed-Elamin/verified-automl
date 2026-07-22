"""Public-runner tests for the Day 14E orchestration workflow."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.run_day13_integration import TARGET_COLUMN, _is_target_feature_name
from scripts.run_orchestration_graph import (
    SUMMARY_FILENAME,
    _generate_run_id,
    main,
    run_orchestration_workflow,
)
from src.modeling.decision import decide_model_action as real_decide_model_action
from src.modeling.schemas import Decision, DecisionResult
from src.orchestration.nodes import RETRY_NODE, RETRY_PLACEHOLDER_KEY


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory):
    artifact_root = tmp_path_factory.mktemp("day14e-completed") / "artifacts"
    run_id = "day14e-completed-run"
    summary = run_orchestration_workflow(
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


def test_public_runner_finalizes_and_persists_equal_summary(completed_run) -> None:
    artifact_root, run_id, summary = completed_run

    assert summary["run_id"] == run_id
    assert summary["current_stage"] == "finalized"
    assert summary["final_decision"] in {"ACCEPT", "STOP"}
    assert summary["attempt_count"] == 1
    assert summary["retries_used"] == 0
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
        / "orchestration_runs"
        / run_id
        / SUMMARY_FILENAME
    )
    assert summary_path.exists()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    assert json.loads(json.dumps(summary)) == summary


def test_public_runner_preserves_target_free_boundaries(completed_run) -> None:
    _artifact_root, _run_id, summary = completed_run
    dataset = summary["dataset"]

    assert TARGET_COLUMN not in dataset["train_feature_columns"]
    assert TARGET_COLUMN not in dataset["validation_feature_columns"]
    assert TARGET_COLUMN not in dataset["post_feature_engineering_columns"]
    assert TARGET_COLUMN not in dataset["post_feature_engineering_validation_columns"]
    assert dataset["final_model_feature_columns"]
    assert not any(
        _is_target_feature_name(name) for name in dataset["final_model_feature_columns"]
    )


def test_public_runner_registers_real_run_scoped_artifacts(completed_run) -> None:
    _artifact_root, run_id, summary = completed_run

    assert summary["search_result"]["run_id"] == run_id
    assert summary["search_configuration"]["run_id"] == run_id
    artifact_paths = _all_registered_paths(summary)
    assert artifact_paths
    for artifact_path in artifact_paths:
        assert artifact_path.exists(), artifact_path
        assert run_id in artifact_path.parts


def test_public_runner_represents_a_complete_retry_cycle(tmp_path) -> None:
    call_count = 0

    def first_retry_then_real(
        candidate, baseline, primary_metric, minimum_improvement, retries_remaining
    ):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return DecisionResult(
                decision=Decision.RETRY,
                reason="forced RETRY to verify the public summary",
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
        summary = run_orchestration_workflow(
            artifact_root=tmp_path / "artifacts",
            run_id="day14e-retry-run",
            time_budget_seconds=1,
            retry_budget=1,
        )

    assert summary["attempt_count"] == 2
    assert summary["retries_used"] == 1
    assert summary["retries_remaining"] == 0
    assert summary["node_calls"].count(RETRY_NODE) == 1
    assert summary["node_calls"].count("search") == 2
    assert set(summary["artifact_paths"]["search"]) == {"attempt_1", "attempt_2"}
    assert set(summary["artifact_paths"]["baseline_evaluation"]) == {
        "attempt_1",
        "attempt_2",
    }
    assert RETRY_PLACEHOLDER_KEY in summary["warnings"]
    for artifact_path in _all_registered_paths(summary):
        assert artifact_path.exists(), artifact_path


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
        run_orchestration_workflow(artifact_root=artifact_root, **kwargs)
    assert not artifact_root.exists()


def test_existing_run_is_not_overwritten(completed_run) -> None:
    artifact_root, run_id, summary = completed_run
    summary_path = Path(summary["summary_artifact_path"])
    original = summary_path.read_text(encoding="utf-8")

    with pytest.raises(FileExistsError, match="already has artifacts"):
        run_orchestration_workflow(
            artifact_root=artifact_root,
            run_id=run_id,
            time_budget_seconds=1,
        )

    assert summary_path.read_text(encoding="utf-8") == original


def test_generated_run_ids_are_safe_and_unique() -> None:
    first = _generate_run_id()
    second = _generate_run_id()
    assert first != second
    assert re.fullmatch(r"day14e-[0-9a-f]{12}", first)
    assert re.fullmatch(r"day14e-[0-9a-f]{12}", second)


def test_cli_prints_the_returned_summary_as_json(capsys, tmp_path) -> None:
    expected = {"run_id": "day14e-cli-test", "final_decision": "ACCEPT"}
    argv = [
        "run_orchestration_graph.py",
        "--artifact-root",
        str(tmp_path / "artifacts"),
        "--run-id",
        "day14e-cli-test",
        "--time-budget-seconds",
        "2",
        "--retry-budget",
        "1",
        "--minimum-improvement",
        "0.1",
    ]

    with patch.object(sys, "argv", argv), patch(
        "scripts.run_orchestration_graph.run_orchestration_workflow",
        return_value=expected,
    ) as workflow:
        main()

    assert json.loads(capsys.readouterr().out) == expected
    workflow.assert_called_once_with(
        artifact_root=tmp_path / "artifacts",
        run_id="day14e-cli-test",
        time_budget_seconds=2.0,
        retry_budget=1,
        minimum_improvement=0.1,
    )
