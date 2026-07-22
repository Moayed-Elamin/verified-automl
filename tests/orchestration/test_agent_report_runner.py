"""Public-runner tests for Day 19A evidence-grounded reports."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.run_agent_reports import REPORT_FILENAME, main, run_agent_reports
from scripts.run_day13_integration import _is_target_feature_name

from .test_agent_reports import _make_summary


@pytest.fixture(scope="module")
def completed_report(tmp_path_factory):
    artifact_root = tmp_path_factory.mktemp("day19a-completed") / "artifacts"
    run_id = "day19a-completed-run"
    report = run_agent_reports(
        artifact_root=artifact_root,
        run_id=run_id,
        time_budget_seconds=1,
    )
    return artifact_root, run_id, report


def _summary_for_call(tmp_path, kwargs, **options):
    return _make_summary(
        tmp_path,
        run_id=kwargs["run_id"],
        **options,
    )


def test_public_runner_persists_the_same_four_role_report(completed_report) -> None:
    artifact_root, run_id, report = completed_report

    assert report["run_id"] == run_id
    assert report["supervisor_status"] == "completed"
    assert [item["role"] for item in report["role_reports"]] == [
        "data_agent",
        "feature_agent",
        "training_agent",
        "evaluation_agent",
    ]
    report_path = (
        artifact_root
        / "agentic_automl"
        / "agent_reports"
        / run_id
        / REPORT_FILENAME
    )
    assert report_path.exists()
    assert Path(report["source_summary_path"]).exists()
    assert Path(report["report_artifact_path"]) == report_path
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert json.loads(json.dumps(report)) == report


def test_real_report_preserves_target_free_feature_evidence(completed_report) -> None:
    _artifact_root, _run_id, report = completed_report
    feature_report = report["role_reports"][1]
    feature_values = {
        evidence["path"]: evidence["value"]
        for statement in feature_report["statements"]
        for evidence in statement["evidence"]
    }
    for path in (
        "dataset.train_feature_columns",
        "dataset.validation_feature_columns",
        "dataset.post_feature_engineering_columns",
        "dataset.post_feature_engineering_validation_columns",
        "dataset.final_model_feature_columns",
    ):
        assert feature_values[path]
        assert not any(_is_target_feature_name(name) for name in feature_values[path])


def test_runner_invokes_day18b_once_and_groups_retry_handoffs(tmp_path) -> None:
    def fake_supervisor(**kwargs):
        return _summary_for_call(tmp_path, kwargs, retry=True)

    with patch(
        "scripts.run_agent_reports.run_agent_supervisor",
        side_effect=fake_supervisor,
    ) as supervisor:
        report = run_agent_reports(
            artifact_root=tmp_path / "artifacts",
            run_id="day19a-retry-report",
            time_budget_seconds=1,
            retry_budget=1,
        )

    supervisor.assert_called_once_with(
        artifact_root=tmp_path / "artifacts",
        run_id="day19a-retry-report",
        time_budget_seconds=1.0,
        retry_budget=1,
        minimum_improvement=0.0,
    )
    assert len(report["role_reports"]) == 4
    assert [item["attempt"] for item in report["role_reports"][2]["invocations"]] == [
        1,
        2,
    ]
    assert [item["attempt"] for item in report["role_reports"][3]["invocations"]] == [
        1,
        2,
    ]


def test_runner_persists_failed_and_partial_reports(tmp_path) -> None:
    def fake_supervisor(**kwargs):
        return _summary_for_call(tmp_path, kwargs, failed=True)

    with patch(
        "scripts.run_agent_reports.run_agent_supervisor",
        side_effect=fake_supervisor,
    ):
        report = run_agent_reports(
            artifact_root=tmp_path / "artifacts",
            run_id="day19a-failed-report",
            time_budget_seconds=1,
        )

    assert report["supervisor_status"] == "failed"
    assert report["role_reports"][0]["status"] == "failed"
    assert [item["status"] for item in report["role_reports"][1:]] == [
        "not_executed",
        "not_executed",
        "not_executed",
    ]
    assert json.loads(Path(report["report_artifact_path"]).read_text()) == report


@pytest.mark.parametrize(
    "kwargs,error_message",
    [
        ({"run_id": ""}, "run_id"),
        ({"run_id": "../unsafe"}, "run_id"),
        ({"time_budget_seconds": 0.5}, "at least 1 second"),
        ({"retry_budget": -1}, "retry_budget"),
        ({"retry_budget": True}, "retry_budget"),
        ({"minimum_improvement": -0.1}, "minimum_improvement"),
    ],
)
def test_invalid_arguments_fail_before_day18b_execution(
    tmp_path, kwargs, error_message
) -> None:
    artifact_root = tmp_path / "artifacts"
    with patch("scripts.run_agent_reports.run_agent_supervisor") as supervisor:
        with pytest.raises(ValueError, match=error_message):
            run_agent_reports(artifact_root=artifact_root, **kwargs)
    supervisor.assert_not_called()
    assert not artifact_root.exists()


def test_existing_report_is_rejected_before_day18b_execution(
    completed_report,
) -> None:
    artifact_root, run_id, report = completed_report
    original = Path(report["report_artifact_path"]).read_text(encoding="utf-8")

    with patch("scripts.run_agent_reports.run_agent_supervisor") as supervisor:
        with pytest.raises(FileExistsError, match="already has report evidence"):
            run_agent_reports(
                artifact_root=artifact_root,
                run_id=run_id,
                time_budget_seconds=1,
            )
    supervisor.assert_not_called()
    assert Path(report["report_artifact_path"]).read_text(encoding="utf-8") == original


def test_generated_run_id_uses_day19a_namespace(tmp_path) -> None:
    captured_run_ids: list[str] = []

    def fake_supervisor(**kwargs):
        captured_run_ids.append(kwargs["run_id"])
        return _summary_for_call(tmp_path, kwargs, failed=True)

    with patch(
        "scripts.run_agent_reports.run_agent_supervisor",
        side_effect=fake_supervisor,
    ):
        report = run_agent_reports(
            artifact_root=tmp_path / "artifacts",
            time_budget_seconds=1,
        )

    assert len(captured_run_ids) == 1
    assert re.fullmatch(r"day19a-[0-9a-f]{12}", captured_run_ids[0])
    assert report["run_id"] == captured_run_ids[0]


def test_cli_prints_the_returned_report_as_json(capsys, tmp_path) -> None:
    expected = {"run_id": "day19a-cli-test", "role_reports": []}
    argv = [
        "run_agent_reports.py",
        "--artifact-root",
        str(tmp_path / "artifacts"),
        "--run-id",
        "day19a-cli-test",
        "--time-budget-seconds",
        "2",
        "--retry-budget",
        "1",
        "--minimum-improvement",
        "0.1",
    ]
    with patch.object(sys, "argv", argv), patch(
        "scripts.run_agent_reports.run_agent_reports", return_value=expected
    ) as runner:
        main()

    assert json.loads(capsys.readouterr().out) == expected
    runner.assert_called_once_with(
        artifact_root=tmp_path / "artifacts",
        run_id="day19a-cli-test",
        time_budget_seconds=2.0,
        retry_budget=1,
        minimum_improvement=0.1,
    )
