"""Focused tests for the passive Day 20B MLflow boundary."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.tracking.contracts import TrackingStatus
from src.tracking.mlflow_adapter import MlflowTracker


def _metrics(roc_auc: float) -> dict[str, object]:
    return {
        "sample_count": 40,
        "positive_class_rate": 0.5,
        "roc_auc": roc_auc,
        "pr_auc": roc_auc - 0.02,
        "log_loss": 0.4,
        "precision": 0.8,
        "recall": 0.75,
        "f1": 0.77,
        "threshold": 0.5,
        "valid": True,
    }


def approval_summary(
    run_id: str = "day20b-tracking-fixture",
    *,
    supervisor_status: str = "completed",
    execution_outcome: str = "completed",
    attempts: int = 2,
) -> dict[str, object]:
    records = []
    for attempt in range(1, attempts + 1):
        decision = "RETRY" if attempt < attempts else "ACCEPT"
        records.append(
            {
                "attempt": attempt,
                "status": "completed",
                "approval_status": "approved",
                "search_configuration": {
                    "task": "classification",
                    "primary_metric": "roc_auc",
                    "time_budget_seconds": float(attempt),
                    "estimator_allowlist": ["lrl1"] if attempt == 1 else ["rf"],
                    "random_seed": 42,
                    "run_id": run_id,
                },
                "node_calls": [
                    "search",
                    "candidate_evaluation",
                    "baseline_evaluation",
                    "decision",
                ],
                "search_result": {
                    "status": "completed",
                    "selected_estimator": "lrl1" if attempt == 1 else "rf",
                    "runtime_seconds": 0.25 * attempt,
                },
                "candidate_evaluation": _metrics(0.78 + attempt / 100),
                "baseline_result": {"verified_metrics": _metrics(0.75)},
                "decision_result": {
                    "decision": decision,
                    "candidate_metric": 0.78 + attempt / 100,
                    "baseline_metric": 0.75,
                    "minimum_improvement": 0.0,
                    "retries_remaining": attempts - attempt,
                },
                "warnings": {},
                "errors": {},
                "artifact_paths": {
                    "search": {
                        f"attempt_{attempt}": {
                            "validation_probabilities": f"C:/evidence/{attempt}.npy"
                        }
                    }
                },
            }
        )
    return {
        "run_id": run_id,
        "current_stage": "finalized",
        "final_decision": "ACCEPT" if supervisor_status == "completed" else None,
        "supervisor_status": supervisor_status,
        "execution_outcome": execution_outcome,
        "approval_status": "approved",
        "approval_request_count": attempts,
        "approval_response_count": attempts,
        "attempt_count": attempts,
        "retry_budget": max(0, attempts - 1),
        "retries_used": max(0, attempts - 1),
        "retries_remaining": 0,
        "policy": {
            "primary_metric": "roc_auc",
            "threshold": 0.5,
            "minimum_improvement": 0.0,
            "random_seed": 42,
        },
        "dataset": {
            "train_dimensions": [160, 10],
            "validation_dimensions": [40, 10],
            "train_feature_columns": ["feature_1", "feature_2"],
            "validation_feature_columns": ["feature_1", "feature_2"],
            "post_feature_engineering_columns": ["feature_1", "feature_2"],
            "post_feature_engineering_validation_columns": ["feature_1", "feature_2"],
            "final_model_feature_columns": ["feature_1", "feature_2"],
        },
        "warnings": {"search": ["bounded warning"]},
        "runtime_warnings": [],
        "error_state": {},
        "uncaught_exception": None,
        "artifact_paths": {
            "search": {
                f"attempt_{attempt}": {"metadata": f"C:/evidence/{attempt}.json"}
                for attempt in range(1, attempts + 1)
            }
        },
        "attempt_records": records,
        "summary_artifact_path": f"C:/evidence/{run_id}/approval_summary.json",
    }


class FakeMlflowClient:
    def __init__(self, *, duplicate: bool = False, fail_on: str | None = None) -> None:
        self.duplicate = duplicate
        self.fail_on = fail_on
        self.experiment = None
        self.runs: dict[str, dict[str, object]] = {}
        self.logged_dicts: list[tuple[str, str, dict[str, object]]] = []
        self._counter = 0

    def _fail(self, operation: str) -> None:
        if self.fail_on == operation:
            raise RuntimeError(f"forced {operation} failure")

    def get_experiment_by_name(self, name):
        self._fail("experiment")
        return self.experiment

    def create_experiment(self, name, artifact_location):
        self.experiment = SimpleNamespace(experiment_id="experiment-1")
        return self.experiment.experiment_id

    def search_runs(self, **kwargs):
        self._fail("duplicate_check")
        return [object()] if self.duplicate else []

    def create_run(self, experiment_id, tags, run_name):
        self._fail("create_run")
        self._counter += 1
        run_id = f"mlflow-{self._counter}"
        info = SimpleNamespace(
            run_id=run_id,
            experiment_id=str(experiment_id),
            artifact_uri=f"file:///fake/{run_id}",
        )
        self.runs[run_id] = {
            "tags": dict(tags),
            "name": run_name,
            "params": {},
            "metrics": {},
            "status": "RUNNING",
        }
        return SimpleNamespace(info=info)

    def log_param(self, run_id, key, value):
        self._fail("log_param")
        self.runs[run_id]["params"][key] = value

    def log_metric(self, run_id, key, value, synchronous=True):
        self._fail("log_metric")
        self.runs[run_id]["metrics"][key] = value

    def log_dict(self, run_id, dictionary, artifact_file):
        self._fail("log_dict")
        self.logged_dicts.append((run_id, artifact_file, deepcopy(dictionary)))

    def set_terminated(self, run_id, status):
        self._fail("termination")
        self.runs[run_id]["status"] = status


def test_fake_client_records_exact_parent_child_hierarchy_and_mapping(tmp_path) -> None:
    summary = approval_summary()
    client = FakeMlflowClient()
    audit = MlflowTracker(tmp_path, client=client).track(summary)

    assert audit.status is TrackingStatus.COMPLETED
    assert audit.parent_run.mlflow_run_id != summary["run_id"]
    assert [item.attempt for item in audit.attempt_runs] == [1, 2]
    assert all(
        item.parent_mlflow_run_id == audit.parent_run.mlflow_run_id
        for item in audit.attempt_runs
    )
    parent = client.runs[audit.parent_run.mlflow_run_id]
    assert parent["tags"]["agentic_automl.run_id"] == summary["run_id"]
    assert parent["params"] == {
        "primary_metric": "roc_auc",
        "threshold": 0.5,
        "minimum_improvement": 0.0,
        "random_seed": 42,
        "retry_budget": 1,
    }
    assert parent["metrics"]["approval_request_count"] == 2.0
    child = client.runs[audit.attempt_runs[0].run.mlflow_run_id]
    assert child["tags"]["mlflow.parentRunId"] == audit.parent_run.mlflow_run_id
    assert child["tags"]["agentic_automl.decision"] == "RETRY"
    assert child["params"]["estimator_allowlist"] == '["lrl1"]'
    assert child["metrics"]["candidate.roc_auc"] == pytest.approx(0.79)
    assert child["metrics"]["baseline.roc_auc"] == pytest.approx(0.75)
    assert {path for _, path, _ in client.logged_dicts} == {
        "evidence/approval_summary.json",
        "evidence/artifact_manifest.json",
        "evidence/feature_boundaries.json",
        "evidence/diagnostics.json",
        "evidence/attempt_record.json",
    }
    manifest = next(
        payload
        for _, path, payload in client.logged_dicts
        if path == "evidence/artifact_manifest.json"
    )
    assert manifest == {"artifact_paths": summary["artifact_paths"]}


def test_failed_attempt_and_supervisor_use_failed_lifecycle(tmp_path) -> None:
    summary = approval_summary(
        supervisor_status="failed",
        execution_outcome="node_recorded_failure",
        attempts=1,
    )
    summary["attempt_records"][0]["status"] = "failed"
    client = FakeMlflowClient()
    audit = MlflowTracker(tmp_path, client=client).track(summary)

    assert audit.status is TrackingStatus.COMPLETED
    assert audit.parent_run.lifecycle_status == "FAILED"
    assert audit.attempt_runs[0].run.lifecycle_status == "FAILED"
    assert client.runs[audit.parent_run.mlflow_run_id]["status"] == "FAILED"


def test_degraded_summary_without_attempt_evidence_tracks_as_failed_parent(
    tmp_path,
) -> None:
    summary = approval_summary(
        run_id="day20b-degraded-parent",
        supervisor_status="failed",
        execution_outcome="summary_construction_failure",
        attempts=0,
    )
    summary.update(
        {
            "approval_status": "unknown",
            "degraded_summary": True,
            "attempt_records": [],
            "summary_construction_error": {
                "type": "RuntimeError",
                "message": "forced summary failure",
            },
            "reporting_encoding": {"non_finite_fields": []},
        }
    )
    client = FakeMlflowClient()

    audit = MlflowTracker(tmp_path, client=client).track(summary)

    assert audit.status is TrackingStatus.COMPLETED
    assert audit.parent_run.lifecycle_status == "FAILED"
    assert audit.attempt_runs == []
    assert client.runs[audit.parent_run.mlflow_run_id]["status"] == "FAILED"
    assert (
        client.runs[audit.parent_run.mlflow_run_id]["tags"][
            "agentic_automl.approval_status"
        ]
        == "unknown"
    )


def test_rejected_run_has_finished_parent_and_no_child(tmp_path) -> None:
    summary = approval_summary(attempts=0)
    summary.update(
        approval_status="rejected",
        execution_outcome="approval_rejected",
        final_decision=None,
    )
    client = FakeMlflowClient()
    audit = MlflowTracker(tmp_path, client=client).track(summary)

    assert audit.parent_run.lifecycle_status == "FINISHED"
    assert audit.attempt_runs == []


@pytest.mark.parametrize(
    ("failure", "expected_stage"),
    [
        ("experiment", "experiment"),
        ("log_dict", "parent_logging"),
        ("termination", "attempt_termination"),
    ],
)
def test_adapter_failures_are_structured_and_best_effort_closed(
    tmp_path, failure, expected_stage
) -> None:
    audit = MlflowTracker(
        tmp_path, client=FakeMlflowClient(fail_on=failure)
    ).track(approval_summary(attempts=1))

    assert audit.status is TrackingStatus.FAILED
    assert audit.errors[0].stage == expected_stage
    assert audit.errors[0].exception_type == "RuntimeError"


def test_duplicate_project_parent_is_rejected(tmp_path) -> None:
    client = FakeMlflowClient(duplicate=True)
    audit = MlflowTracker(tmp_path, client=client).track(approval_summary())

    assert audit.status is TrackingStatus.FAILED
    assert audit.errors[0].stage == "duplicate_check"
    assert audit.errors[0].exception_type == "FileExistsError"
    assert client.runs == {}


def test_tracking_boundary_does_not_call_workflow_authorities(tmp_path) -> None:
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
        audit = MlflowTracker(tmp_path, client=FakeMlflowClient()).track(
            approval_summary()
        )
    finally:
        for context in reversed(blocked):
            context.stop()

    assert audit.status is TrackingStatus.COMPLETED


def test_real_sqlite_backend_persists_hierarchy_and_json_artifacts(tmp_path) -> None:
    mlflow = pytest.importorskip("mlflow")
    summary = approval_summary(run_id="day20b-real-sqlite", attempts=1)
    tracker = MlflowTracker(tmp_path)
    audit = tracker.track(summary)

    assert audit.status is TrackingStatus.COMPLETED
    assert tracker.database_path.exists()
    assert tracker.artifact_store.exists()
    assert __import__("os").environ["MLFLOW_DISABLE_TELEMETRY"] == "true"
    client = mlflow.MlflowClient(tracking_uri=tracker.tracking_uri)
    parent = client.get_run(audit.parent_run.mlflow_run_id)
    child = client.get_run(audit.attempt_runs[0].run.mlflow_run_id)
    assert parent.info.status == "FINISHED"
    assert child.data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert child.data.metrics["candidate.roc_auc"] == pytest.approx(0.79)
    assert sorted(item.path for item in client.list_artifacts(parent.info.run_id)) == [
        "evidence"
    ]
    assert json.loads(json.dumps(audit.to_dict())) == audit.to_dict()
