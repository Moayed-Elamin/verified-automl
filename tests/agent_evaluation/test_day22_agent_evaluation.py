"""Focused Day 22 structured-evaluation tests."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agent_evaluation.cases import STANDARD, case_catalog
from src.agent_evaluation.contracts import (
    EvaluationFailureCode,
    EvaluationOutcome,
    EvaluatorResult,
    MetricFixture,
    ObservedBehavior,
)
from src.agent_evaluation.evaluators import evaluate_consistency, evaluate_observation
from src.agent_evaluation.normalization import canonicalize_observation
from src.agent_evaluation.runner import _run_once, _validate_repetitions
from src.modeling.decision import decide_model_action

EXPECTED_IDS = [
    "clean_accept",
    "below_required_improvement",
    "equal_baseline_boundary",
    "candidate_worse",
    "human_rejection",
    "retry_then_accept",
    "retry_exhaustion",
    "search_failure",
    "candidate_evaluation_failure",
    "invalid_prepared_schema",
    "missing_target",
    "non_finite_feature",
    "target_proxy_leakage",
    "missing_feature_values",
    "severe_class_imbalance",
]


def _case(case_id):
    return next(case for case in case_catalog() if case.case_id == case_id)


def _observation(tmp_path: Path, case_id: str = "clean_accept") -> ObservedBehavior:
    case = _case(case_id)
    root = tmp_path / "repeat_1"
    summary_path = root / "agentic_automl" / "approval_runs" / "run" / "approval_summary.json"
    summary_path.parent.mkdir(parents=True)
    summary_path.write_text("{}", encoding="utf-8")
    model_path = root / "agentic_automl" / "runs" / "run" / "validation_labels.npy"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"fixture")
    summary = {
        "run_id": "evaluation--clean_accept--r1",
        "supervisor_status": case.expected.supervisor_status,
        "final_decision": case.expected.final_decision,
        "decision_result": {"decision": case.expected.final_decision},
        "node_calls": list(case.expected.node_calls),
        "approval_request_count": case.expected.approval_count,
        "approval_response_count": case.expected.approval_count,
        "attempt_count": case.expected.attempt_count,
        "retries_used": case.expected.retries_used,
        "attempt_records": [
            {"decision_result": {"decision": decision}}
            for decision in case.expected.attempt_decisions
        ],
        "summary_artifact_path": str(summary_path),
        "artifact_paths": {},
    }
    return ObservedBehavior(
        repetition=1,
        run_id="evaluation--clean_accept--r1",
        repetition_root=str(root),
        duration_seconds=1.0,
        outcome=case.expected.outcome,
        summary=summary,
        artifact_paths=(str(model_path), str(summary_path)),
    )


def test_catalog_is_complete_ordered_and_strict_json():
    catalog = case_catalog()
    assert [case.case_id for case in catalog] == EXPECTED_IDS
    assert len({case.case_id for case in catalog}) == 15
    json.dumps([case.to_dict() for case in catalog], allow_nan=False)
    assert _case("equal_baseline_boundary").metric_fixtures == (
        MetricFixture(.70, .70),
    )


def test_contracts_are_immutable_and_strict():
    fixture = MetricFixture(.85, .70)
    with pytest.raises(FrozenInstanceError):
        fixture.candidate_roc_auc = .1
    with pytest.raises(ValueError):
        MetricFixture(float("nan"), .70)
    with pytest.raises(ValueError):
        EvaluatorResult("x", False, "failed")


@pytest.mark.parametrize("value", [2, 3, 4, 5])
def test_repetition_range_accepts_two_through_five(value):
    assert _validate_repetitions(value) == value


@pytest.mark.parametrize("value", [True, 0, 1, 6])
def test_repetition_range_rejects_other_values(value):
    with pytest.raises(ValueError):
        _validate_repetitions(value)


def test_normalization_changes_only_declared_identity_and_runtime(tmp_path):
    observed = _observation(tmp_path)
    observed.summary["search_result"] = {
        "runtime_seconds": 1.23,
        "roc_auc": .85,
        "warnings": ["retain"],
    }
    canonical = canonicalize_observation(observed)
    assert canonical["run_id"] == "<RUN_ID>"
    assert canonical["duration_seconds"] == "<DURATION>"
    assert canonical["summary"]["search_result"]["runtime_seconds"] == "<SEARCH_RUNTIME>"
    assert canonical["summary"]["search_result"]["roc_auc"] == .85
    assert canonical["summary"]["search_result"]["warnings"] == ["retain"]


def test_consistency_reports_exact_nonvolatile_difference(tmp_path):
    first = _observation(tmp_path / "a")
    second_data = first.to_dict()
    second_data["repetition"] = 2
    second_data["run_id"] = "evaluation--clean_accept--r2"
    second_data["repetition_root"] = str(tmp_path / "a" / "repeat_2")
    second_data["summary"]["run_id"] = second_data["run_id"]
    second_data["summary"]["final_decision"] = "STOP"
    second = ObservedBehavior(**second_data)
    result = evaluate_consistency((first, second))
    assert not result.passed
    assert result.failure_code is EvaluationFailureCode.NONDETERMINISTIC_RESULT
    assert "/summary/final_decision" in result.evidence_paths


def test_pure_evaluator_does_not_call_workflow_authorities(tmp_path):
    observed = _observation(tmp_path)
    with (
        patch("src.modeling.decision.decide_model_action", side_effect=AssertionError),
        patch("src.modeling.search.run_model_search", side_effect=AssertionError),
        patch("src.modeling.evaluation.evaluate_predictions", side_effect=AssertionError),
    ):
        results = evaluate_observation(_case("clean_accept"), observed)
    assert all(result.passed for result in results)


@pytest.mark.parametrize(
    ("case_id", "code"),
    [
        ("invalid_prepared_schema", "FEATURE_SCHEMA_MISMATCH"),
        ("missing_target", "MISSING_TARGET"),
        ("non_finite_feature", "NON_FINITE_FEATURE"),
        ("target_proxy_leakage", "TARGET_LEAKAGE"),
    ],
)
def test_structured_validation_cases_reject_before_artifacts(tmp_path, case_id, code):
    case = _case(case_id)
    observed = _run_once(case, 1, "day22-validation", tmp_path, 1.0)
    assert observed.outcome is EvaluationOutcome.VALIDATION_REJECTED
    assert observed.validation_issue["code"] == code
    assert not Path(observed.repetition_root).exists()
    assert not observed.artifact_paths


def test_metric_fixture_uses_real_decision_authority(tmp_path):
    case = _case("equal_baseline_boundary")
    with patch(
        "src.orchestration.nodes.decide_model_action",
        wraps=decide_model_action,
    ) as authority:
        observed = _run_once(case, 1, "day22-authority", tmp_path, 1.0)
    assert authority.called
    assert observed.summary["final_decision"] == "ACCEPT"
    assert observed.summary["node_calls"] == list(STANDARD)
