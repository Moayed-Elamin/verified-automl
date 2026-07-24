import json

import numpy as np
import pytest

from src.modeling.evaluation import evaluate_predictions
from src.unseen_evaluation import runner
from src.unseen_evaluation.runner import EXPECTED_ROUTE, evaluate_terminal_summary


def test_terminal_summary_independently_verifies_metrics_and_decision(tmp_path):
    run_root = tmp_path / "repeat_1"
    run_root.mkdir()
    labels = run_root / "labels.npy"
    probabilities = run_root / "probabilities.npy"
    summary_path = run_root / "approval_summary.json"
    np.save(labels, np.array([0, 0, 1, 1]))
    np.save(probabilities, np.array([0.1, 0.2, 0.8, 0.9]))

    candidate = evaluate_predictions(labels, probabilities).to_dict()
    summary = {
        "final_decision": "ACCEPT",
        "node_calls": list(EXPECTED_ROUTE),
        "approval_request_count": 1,
        "approval_response_count": 1,
        "approval_status": "approved",
        "attempt_count": 1,
        "attempt_records": [{"decision": "ACCEPT"}],
        "search_result": {
            "label_artifact_path": str(labels),
            "prediction_artifact_path": str(probabilities),
        },
        "candidate_evaluation": candidate,
        "baseline_result": {"verified_metrics": {"roc_auc": 0.5}},
        "decision_result": {"decision": "ACCEPT"},
        "artifact_paths": {
            "search": {
                "label_artifact_path": str(labels),
                "prediction_artifact_path": str(probabilities),
            }
        },
        "summary_artifact_path": str(summary_path),
        "error_state": {},
        "budget_evidence": {
            "policy": {},
            "deadline": {},
            "artifact_ledger": {"violated": False},
        },
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    checks, independent, improvement, expected, paths = evaluate_terminal_summary(
        summary,
        returned_summary=summary,
        repetition_root=run_root,
        input_unchanged=True,
    )

    assert all(check.passed for check in checks)
    assert independent == candidate
    assert improvement == 0.5
    assert expected == "ACCEPT"
    assert str(labels) in paths


def test_fetch_failure_creates_no_evaluation_directory(tmp_path, monkeypatch):
    def fail_fetch():
        raise RuntimeError("OpenML unavailable")

    monkeypatch.setattr(runner, "fetch_adult_income", fail_fetch)

    with pytest.raises(RuntimeError, match="OpenML unavailable"):
        runner.run_day25_evaluation(
            artifact_root=tmp_path,
            evaluation_id="day25-fetch-failure",
        )

    assert not (
        tmp_path
        / "agentic_automl"
        / "unseen_runs"
        / "day25-fetch-failure"
    ).exists()


def test_existing_evaluation_directory_is_refused_before_fetch(tmp_path, monkeypatch):
    existing = (
        tmp_path / "agentic_automl" / "unseen_runs" / "day25-existing-evaluation"
    )
    existing.mkdir(parents=True)
    called = False

    def unexpected_fetch():
        nonlocal called
        called = True

    monkeypatch.setattr(runner, "fetch_adult_income", unexpected_fetch)

    with pytest.raises(FileExistsError):
        runner.run_day25_evaluation(
            artifact_root=tmp_path,
            evaluation_id="day25-existing-evaluation",
        )

    assert not called
