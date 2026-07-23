"""End-to-end tests for the Day 21A robustness runner."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langgraph.errors import GraphRecursionError

from scripts.run_adversarial_evaluation import (
    REPORT_FILENAME,
    main,
    run_adversarial_evaluation,
)
from src.adversarial.contracts import (
    InvariantStatus,
    RobustnessStatus,
    ScenarioOutcome,
)
from src.adversarial.evaluation import execute_scenario
from src.adversarial.scenarios import scenario_catalog
from src.agents.approvals import ApprovalRunEvent, ApprovalRunStatus


@pytest.fixture(scope="module")
def real_matrix(tmp_path_factory):
    artifact_root = tmp_path_factory.mktemp("day21a-real-matrix") / "artifacts"
    report = run_adversarial_evaluation(
        artifact_root=artifact_root,
        evaluation_id="day21a-real-matrix",
        time_budget_seconds=1,
    )
    return artifact_root, report


def _by_scenario(report):
    return {
        item["scenario"]["scenario_id"]: item
        for item in report["scenario_results"]
    }


def test_real_matrix_matches_all_declared_outcomes(real_matrix) -> None:
    _artifact_root, report = real_matrix
    results = _by_scenario(report)

    assert report["status"] == RobustnessStatus.COMPLETED.value
    assert report["all_expectations_met"] is True
    assert len(results) == 11
    assert {
        name: item["observed_outcome"] for name, item in results.items()
    } == {
        item.scenario_id: item.expected_outcome.value for item in scenario_catalog()
    }
    assert all(item["outcome_matches"] for item in results.values())
    assert all(
        invariant["status"] != InvariantStatus.FAILED.value
        for item in results.values()
        for invariant in item["invariants"]
    )


def test_real_matrix_is_persisted_and_json_round_trips(real_matrix) -> None:
    artifact_root, report = real_matrix
    report_path = (
        artifact_root
        / "agentic_automl"
        / "adversarial_runs"
        / report["evaluation_id"]
        / REPORT_FILENAME
    )

    assert Path(report["report_path"]) == report_path
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_summaries_approvals_decisions_and_artifacts_remain_authoritative(
    real_matrix,
) -> None:
    _artifact_root, report = real_matrix
    for scenario_id, result in _by_scenario(report).items():
        summary = result["approval_summary"]
        if summary is None:
            continue
        assert summary["run_id"] == result["run_id"]
        assert summary["dataset"]["source"] == f"day21a:{scenario_id}"
        assert summary["attempt_count"] <= summary["retry_budget"] + 1
        assert summary["approval_request_count"] <= summary["retry_budget"] + 1
        assert all(
            record["response"]["decision"] == "approve"
            for record in summary["approval_audit"]["records"]
        )
        decision = summary["decision_result"]
        assert summary["final_decision"] == (
            decision["decision"] if decision is not None else None
        )
        scenario_root = (
            Path(report["report_path"]).parent / "scenarios" / scenario_id
        ).resolve()
        for path in _flatten_paths(summary["artifact_paths"]):
            artifact = Path(path)
            assert artifact.is_file()
            artifact.resolve().relative_to(scenario_root)


def _flatten_paths(value):
    if isinstance(value, dict):
        return [path for item in value.values() for path in _flatten_paths(item)]
    return [str(value)]


def test_hardened_rejections_preserve_structured_validation_evidence(
    real_matrix,
) -> None:
    _artifact_root, report = real_matrix
    results = _by_scenario(report)
    non_finite = results["non_finite_numeric_values"]
    missing = results["missing_target"]
    malformed = results["malformed_target"]
    leakage = results["target_proxy_leakage"]

    assert (
        non_finite["observed_errors"][0]["validation_issue"]["code"]
        == "NON_FINITE_FEATURE"
    )
    assert (
        non_finite["observed_errors"][0]["validation_issue"]["field"]
        == "X_train.numeric_1"
    )
    assert missing["observed_errors"][0]["validation_issue"]["code"] == "MISSING_TARGET"
    assert (
        missing["observed_errors"][0]["validation_issue"]["field"]
        == "dataset.target"
    )
    assert (
        malformed["observed_errors"][0]["validation_issue"]["code"]
        == "INVALID_TARGET_TYPE"
    )
    assert leakage["approval_summary"] is None
    assert leakage["approval_summary_path"] is None
    assert leakage["orphan_artifact_paths"] == []
    assert (
        leakage["observed_errors"][0]["validation_issue"]["code"]
        == "TARGET_LEAKAGE"
    )
    assert (
        leakage["observed_errors"][0]["validation_issue"]["field"]
        == "X_train.target_proxy"
    )
    leakage_invariants = {
        item["name"]: item for item in leakage["invariants"]
    }
    assert leakage_invariants["target_free_feature_boundaries"]["actual"] is False
    assert leakage_invariants["artifact_consistency"]["actual"] is None
    assert leakage_invariants["terminal_summary_persistence"]["actual"] is None
    assert not any(
        item["kind"] == "unstructured_pre_graph_rejection"
        for item in report["observed_weaknesses"]
    )


def test_bounded_termination_is_classified_without_a_summary(tmp_path) -> None:
    class RecursingSession:
        def start(self):
            raise GraphRecursionError("forced recursion limit")

    result = execute_scenario(
        scenario_catalog()[0],
        evaluation_id="day21a-bounded-test",
        artifact_root=tmp_path,
        time_budget_seconds=1,
        retry_budget=0,
        minimum_improvement=0.0,
        session_factory=lambda *args, **kwargs: RecursingSession(),
    )

    assert result.observed_outcome is ScenarioOutcome.BOUNDED_TERMINATION_FAILURE
    assert result.approval_summary is None
    assert result.observed_errors[0].exception_type == "GraphRecursionError"
    assert result.observed_errors[0].validation_issue is None


def test_pure_evaluator_calls_no_modeling_or_decision_authority(tmp_path) -> None:
    run_id = "day21a-pure--clean_control"
    scenario_root = tmp_path / "scenarios" / "clean_control"
    summary_path = (
        scenario_root
        / "agentic_automl"
        / "approval_runs"
        / run_id
        / "approval_summary.json"
    )
    summary = {
        "run_id": run_id,
        "execution_outcome": "completed",
        "approval_audit": {"run_id": run_id, "records": []},
        "supervisor_audit": {"run_id": run_id},
        "search_configuration": {"run_id": run_id},
        "search_result": {"run_id": run_id},
        "attempt_records": [],
        "dataset": {
            "train_feature_columns": ["numeric_0"],
            "validation_feature_columns": ["numeric_0"],
            "post_feature_engineering_columns": ["numeric_0"],
            "post_feature_engineering_validation_columns": ["numeric_0"],
            "final_model_feature_columns": ["numeric__numeric_0"],
        },
        "attempt_count": 1,
        "approval_request_count": 1,
        "retry_budget": 0,
        "final_decision": "ACCEPT",
        "decision_result": {"decision": "ACCEPT"},
        "warnings": {},
        "error_state": {},
        "artifact_paths": {},
        "summary_artifact_path": str(summary_path),
    }
    summary_path.parent.mkdir(parents=True)
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    class TerminalSession:
        def start(self):
            return ApprovalRunEvent(
                run_id=run_id,
                status=ApprovalRunStatus.COMPLETED,
                summary=summary,
            )

    blocked = [
        patch("src.modeling.search.run_model_search", side_effect=AssertionError),
        patch("src.modeling.evaluation.evaluate_predictions", side_effect=AssertionError),
        patch("src.modeling.decision.decide_model_action", side_effect=AssertionError),
        patch("src.agents.approvals.approval_gate_node", side_effect=AssertionError),
        patch("src.agents.supervisor.route_from_supervisor", side_effect=AssertionError),
    ]
    for context in blocked:
        context.start()
    try:
        result = execute_scenario(
            scenario_catalog()[0],
            evaluation_id="day21a-pure",
            artifact_root=tmp_path,
            time_budget_seconds=1,
            retry_budget=0,
            minimum_improvement=0.0,
            session_factory=lambda *args, **kwargs: TerminalSession(),
        )
    finally:
        for context in reversed(blocked):
            context.stop()

    assert result.observed_outcome is ScenarioOutcome.COMPLETED
    assert result.final_decision == "ACCEPT"


def test_overwrite_and_invalid_inputs_fail_before_scenario_execution(tmp_path) -> None:
    existing = (
        tmp_path / "agentic_automl" / "adversarial_runs" / "day21a-existing"
    )
    existing.mkdir(parents=True)

    with patch("scripts.run_adversarial_evaluation.execute_scenario") as execute:
        with pytest.raises(FileExistsError):
            run_adversarial_evaluation(
                artifact_root=tmp_path,
                evaluation_id="day21a-existing",
            )
        for kwargs in (
            {"evaluation_id": "../unsafe"},
            {"time_budget_seconds": 0},
            {"retry_budget": -1},
            {"minimum_improvement": -1},
        ):
            with pytest.raises(ValueError):
                run_adversarial_evaluation(artifact_root=tmp_path, **kwargs)
    execute.assert_not_called()


def test_generated_evaluation_id_uses_day21a_namespace(tmp_path) -> None:
    with patch("scripts.run_adversarial_evaluation.scenario_catalog", return_value=()):
        report = run_adversarial_evaluation(artifact_root=tmp_path)

    assert re.fullmatch(r"day21a-[0-9a-f]{12}", report["evaluation_id"])


def test_cli_prints_identical_json(tmp_path, capsys) -> None:
    expected = {
        "evaluation_id": "day21a-cli",
        "status": "completed",
        "all_expectations_met": True,
    }
    args = argparse.Namespace(
        artifact_root=tmp_path,
        evaluation_id="day21a-cli",
        time_budget_seconds=1.0,
        retry_budget=0,
        minimum_improvement=0.0,
    )
    with patch("scripts.run_adversarial_evaluation._parse_args", return_value=args), patch(
        "scripts.run_adversarial_evaluation.run_adversarial_evaluation",
        return_value=expected,
    ) as runner:
        main()

    runner.assert_called_once()
    assert json.loads(capsys.readouterr().out) == expected
