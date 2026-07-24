import json

from src.unseen_evaluation.contracts import (
    CheckResult,
    Day25EvaluationReport,
    Day25Status,
    RunObservation,
)
from src.unseen_evaluation.normalization import compare_observations


def _observation(
    tmp_path,
    repetition,
    *,
    run_id,
    metric=0.8,
    runtime=1.0,
    duration=2.0,
):
    root = tmp_path / f"repeat_{repetition}"
    summary = {
        "run_id": run_id,
        "search_result": {
            "run_id": run_id,
            "runtime_seconds": runtime,
            "prediction_artifact_path": str(root / run_id / "predictions.npy"),
        },
        "candidate_evaluation": {"roc_auc": metric},
        "budget_evidence": {
            "deadline": {"elapsed_active_seconds": runtime}
        },
    }
    check = CheckResult("ok", True, "evidence is valid")
    return RunObservation(
        repetition=repetition,
        run_id=run_id,
        repetition_root=str(root),
        duration_seconds=duration,
        approval_request={"request_id": f"{run_id}--approval--1"},
        summary=summary,
        validation_issue=None,
        escaped_exception=None,
        artifact_paths=(str(root / run_id / "predictions.npy"),),
        independent_evaluation={"roc_auc": metric},
        computed_improvement=metric - 0.5,
        expected_decision="ACCEPT",
        checks=(check,),
        system_correctness=True,
    )


def test_normalization_removes_only_approved_volatile_fields(tmp_path):
    first = _observation(tmp_path, 1, run_id="evaluation--r1", runtime=1.0)
    second = _observation(tmp_path, 2, run_id="evaluation--r2", runtime=2.0)

    assert compare_observations(first, second) == ()

    changed = _observation(
        tmp_path, 2, run_id="evaluation--r2", runtime=2.0, metric=0.81
    )
    paths = {difference.path for difference in compare_observations(first, changed)}
    assert "/summary/candidate_evaluation/roc_auc" in paths
    assert "/independent_evaluation/roc_auc" in paths
    assert "/computed_improvement" in paths


def test_report_status_requires_both_verdicts(tmp_path):
    observations = (
        _observation(tmp_path, 1, run_id="evaluation--r1"),
        _observation(tmp_path, 2, run_id="evaluation--r2"),
    )
    report = Day25EvaluationReport(
        evaluation_id="evaluation",
        status=Day25Status.COMPLETED,
        system_correctness=True,
        reproducibility=True,
        dataset={"name": "adult"},
        target_mapping={"<=50K": 0, ">50K": 1},
        split={"fingerprint": "abc"},
        policy={"search_budget_seconds": 3},
        observations=observations,
        differences=(),
        report_path=str(tmp_path / "day25_evaluation.json"),
    )

    json.dumps(report.to_dict(), allow_nan=False)
    assert report.status is Day25Status.COMPLETED
