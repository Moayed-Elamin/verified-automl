"""Lazy, low-level MLflow adapter for passive Day 20B tracking."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

from src.tracking.contracts import (
    TrackingAttemptReference,
    TrackingAudit,
    TrackingError,
    TrackingRunReference,
    TrackingStatus,
)

DEFAULT_EXPERIMENT_NAME = "agentic-automl-approval"
_PROJECT_RUN_TAG = "agentic_automl.run_id"
_ROLE_TAG = "agentic_automl.role"
_PARENT_ROLE = "supervisor"
_METRIC_FIELDS = (
    "sample_count",
    "positive_class_rate",
    "roc_auc",
    "pr_auc",
    "log_loss",
    "precision",
    "recall",
    "f1",
    "threshold",
)


class MlflowTracker:
    """Track one terminal summary without calling workflow implementation code."""

    def __init__(
        self,
        artifact_root: str | Path,
        *,
        experiment_name: str = DEFAULT_EXPERIMENT_NAME,
        client: Any = None,
    ) -> None:
        self.artifact_root = Path(artifact_root)
        self.experiment_name = str(experiment_name).strip()
        if not self.experiment_name:
            raise ValueError("experiment_name must not be empty.")
        self.store_root = self.artifact_root / "agentic_automl" / "mlflow"
        self.database_path = self.store_root / "mlflow.db"
        self.artifact_store = self.store_root / "artifacts"
        self.tracking_uri = f"sqlite:///{self.database_path.resolve().as_posix()}"
        self.artifact_location = self.artifact_store.resolve().as_uri()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        self.store_root.mkdir(parents=True, exist_ok=True)
        self.artifact_store.mkdir(parents=True, exist_ok=True)
        os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
        from mlflow import MlflowClient

        self._client = MlflowClient(tracking_uri=self.tracking_uri)
        return self._client

    def track(self, summary: Mapping[str, Any]) -> TrackingAudit:
        """Create one parent and one child per authoritative attempt record."""
        run_id = _validate_summary(summary)
        errors: list[TrackingError] = []
        experiment_id: str | None = None
        parent_run: TrackingRunReference | None = None
        attempt_runs: list[TrackingAttemptReference] = []
        parent_id: str | None = None
        child_id: str | None = None
        current_attempt: int | None = None
        stage = "initialization"

        try:
            client = self._get_client()
            stage = "experiment"
            experiment = client.get_experiment_by_name(self.experiment_name)
            experiment_id = (
                str(experiment.experiment_id)
                if experiment is not None
                else str(
                    client.create_experiment(
                        self.experiment_name,
                        artifact_location=self.artifact_location,
                    )
                )
            )

            stage = "duplicate_check"
            duplicates = client.search_runs(
                experiment_ids=[experiment_id],
                filter_string=(
                    f"tags.`{_PROJECT_RUN_TAG}` = '{run_id}' and "
                    f"tags.`{_ROLE_TAG}` = '{_PARENT_ROLE}'"
                ),
                max_results=1,
            )
            if duplicates:
                raise FileExistsError(
                    f"MLflow already contains a parent run for project run {run_id!r}."
                )

            stage = "parent_create"
            parent_entity = client.create_run(
                experiment_id,
                tags=_parent_tags(summary),
                run_name=run_id,
            )
            parent_id = str(parent_entity.info.run_id)
            parent_run = _run_reference(parent_entity, "RUNNING")

            stage = "parent_logging"
            _log_mapping(client, parent_id, "param", _parent_params(summary))
            _log_mapping(client, parent_id, "metric", _parent_metrics(summary))
            client.log_dict(parent_id, dict(summary), "evidence/approval_summary.json")
            client.log_dict(
                parent_id,
                {"artifact_paths": summary.get("artifact_paths", {})},
                "evidence/artifact_manifest.json",
            )
            client.log_dict(
                parent_id,
                _feature_boundaries(summary),
                "evidence/feature_boundaries.json",
            )
            client.log_dict(
                parent_id,
                _diagnostics(summary),
                "evidence/diagnostics.json",
            )

            for attempt_record in summary.get("attempt_records", []):
                current_attempt = int(attempt_record["attempt"])
                stage = "attempt_create"
                child_entity = client.create_run(
                    experiment_id,
                    tags=_attempt_tags(run_id, parent_id, attempt_record),
                    run_name=f"{run_id}-attempt-{current_attempt}",
                )
                child_id = str(child_entity.info.run_id)
                child_reference = TrackingAttemptReference(
                    attempt=current_attempt,
                    run=_run_reference(child_entity, "RUNNING"),
                    parent_mlflow_run_id=parent_id,
                )
                attempt_runs.append(child_reference)

                stage = "attempt_logging"
                _log_mapping(
                    client,
                    child_id,
                    "param",
                    _attempt_params(attempt_record),
                )
                _log_mapping(
                    client,
                    child_id,
                    "metric",
                    _attempt_metrics(attempt_record),
                )
                client.log_dict(
                    child_id,
                    dict(attempt_record),
                    "evidence/attempt_record.json",
                )

                child_status = (
                    "FAILED" if attempt_record.get("status") == "failed" else "FINISHED"
                )
                stage = "attempt_termination"
                client.set_terminated(child_id, status=child_status)
                attempt_runs[-1] = TrackingAttemptReference(
                    attempt=current_attempt,
                    run=_run_reference(child_entity, child_status),
                    parent_mlflow_run_id=parent_id,
                )
                child_id = None
                current_attempt = None

            parent_status = (
                "FAILED" if summary.get("supervisor_status") == "failed" else "FINISHED"
            )
            stage = "parent_termination"
            client.set_terminated(parent_id, status=parent_status)
            parent_run = _run_reference(parent_entity, parent_status)
            return TrackingAudit(
                run_id=run_id,
                status=TrackingStatus.COMPLETED,
                enabled=True,
                tracking_uri=self.tracking_uri,
                experiment_name=self.experiment_name,
                experiment_id=experiment_id,
                parent_run=parent_run,
                attempt_runs=attempt_runs,
            )
        except Exception as exc:  # noqa: BLE001 - tracking must fail closed
            errors.append(
                TrackingError(
                    stage=stage,
                    exception_type=type(exc).__name__,
                    message=str(exc) or type(exc).__name__,
                    attempt=current_attempt,
                )
            )
            client = self._client
            if client is not None and child_id is not None:
                try:
                    client.set_terminated(child_id, status="FAILED")
                    if attempt_runs:
                        latest = attempt_runs[-1]
                        attempt_runs[-1] = TrackingAttemptReference(
                            attempt=latest.attempt,
                            run=TrackingRunReference(
                                mlflow_run_id=latest.run.mlflow_run_id,
                                experiment_id=latest.run.experiment_id,
                                artifact_uri=latest.run.artifact_uri,
                                lifecycle_status="FAILED",
                            ),
                            parent_mlflow_run_id=latest.parent_mlflow_run_id,
                        )
                except Exception as termination_exc:  # noqa: BLE001
                    errors.append(
                        TrackingError(
                            stage="attempt_failure_termination",
                            exception_type=type(termination_exc).__name__,
                            message=str(termination_exc) or type(termination_exc).__name__,
                            attempt=current_attempt,
                        )
                    )
            if client is not None and parent_id is not None:
                try:
                    client.set_terminated(parent_id, status="FAILED")
                    if parent_run is not None:
                        parent_run = TrackingRunReference(
                            mlflow_run_id=parent_run.mlflow_run_id,
                            experiment_id=parent_run.experiment_id,
                            artifact_uri=parent_run.artifact_uri,
                            lifecycle_status="FAILED",
                        )
                except Exception as termination_exc:  # noqa: BLE001
                    errors.append(
                        TrackingError(
                            stage="parent_failure_termination",
                            exception_type=type(termination_exc).__name__,
                            message=str(termination_exc) or type(termination_exc).__name__,
                        )
                    )
            return TrackingAudit(
                run_id=run_id,
                status=TrackingStatus.FAILED,
                enabled=True,
                tracking_uri=self.tracking_uri,
                experiment_name=self.experiment_name,
                experiment_id=experiment_id,
                parent_run=parent_run,
                attempt_runs=attempt_runs,
                errors=errors,
            )


def _validate_summary(summary: Mapping[str, Any]) -> str:
    if not isinstance(summary, Mapping):
        raise TypeError("approval summary must be a mapping.")
    try:
        json.dumps(summary)
    except (TypeError, ValueError) as exc:
        raise TypeError("approval summary must be JSON-serializable.") from exc
    run_id = str(summary.get("run_id", "")).strip()
    if not run_id:
        raise ValueError("approval summary run_id must not be empty.")
    records = summary.get("attempt_records", [])
    if not isinstance(records, list):
        raise TypeError("attempt_records must be a list.")
    attempts = [record.get("attempt") for record in records if isinstance(record, Mapping)]
    if len(attempts) != len(records) or attempts != sorted(set(attempts)):
        raise ValueError("attempt_records must be mappings ordered by unique attempt.")
    return run_id


def _run_reference(run: Any, lifecycle_status: str) -> TrackingRunReference:
    return TrackingRunReference(
        mlflow_run_id=str(run.info.run_id),
        experiment_id=str(run.info.experiment_id),
        artifact_uri=str(run.info.artifact_uri),
        lifecycle_status=lifecycle_status,
    )


def _parent_tags(summary: Mapping[str, Any]) -> dict[str, str]:
    return {
        _PROJECT_RUN_TAG: str(summary["run_id"]),
        _ROLE_TAG: _PARENT_ROLE,
        "agentic_automl.supervisor_status": str(summary.get("supervisor_status")),
        "agentic_automl.execution_outcome": str(summary.get("execution_outcome")),
        "agentic_automl.approval_status": str(summary.get("approval_status")),
        "agentic_automl.final_decision": str(summary.get("final_decision") or "NONE"),
    }


def _parent_params(summary: Mapping[str, Any]) -> dict[str, Any]:
    policy = summary.get("policy", {})
    return {
        "primary_metric": policy.get("primary_metric"),
        "threshold": policy.get("threshold"),
        "minimum_improvement": policy.get("minimum_improvement"),
        "random_seed": policy.get("random_seed"),
        "retry_budget": summary.get("retry_budget"),
    }


def _parent_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    return _finite_values(
        {
            "attempt_count": summary.get("attempt_count"),
            "retries_used": summary.get("retries_used"),
            "approval_request_count": summary.get("approval_request_count"),
            "approval_response_count": summary.get("approval_response_count"),
        }
    )


def _attempt_tags(
    run_id: str, parent_id: str, record: Mapping[str, Any]
) -> dict[str, str]:
    search_result = record.get("search_result") or {}
    candidate = record.get("candidate_evaluation") or {}
    baseline = record.get("baseline_result") or {}
    baseline_metrics = baseline.get("verified_metrics", {})
    decision = record.get("decision_result") or {}
    return {
        _PROJECT_RUN_TAG: run_id,
        _ROLE_TAG: "attempt",
        "mlflow.parentRunId": parent_id,
        "agentic_automl.attempt": str(record["attempt"]),
        "agentic_automl.attempt_status": str(record.get("status")),
        "agentic_automl.approval_status": str(record.get("approval_status")),
        "agentic_automl.search_status": str(search_result.get("status") or "NONE"),
        "agentic_automl.selected_estimator": str(
            search_result.get("selected_estimator") or "NONE"
        ),
        "agentic_automl.candidate_valid": str(candidate.get("valid", "NONE")),
        "agentic_automl.baseline_valid": str(
            baseline_metrics.get("valid", "NONE")
        ),
        "agentic_automl.decision": str(decision.get("decision") or "NONE"),
    }


def _attempt_params(record: Mapping[str, Any]) -> dict[str, Any]:
    config = record.get("search_configuration", {})
    return {
        "attempt": record.get("attempt"),
        "task": config.get("task"),
        "primary_metric": config.get("primary_metric"),
        "time_budget_seconds": config.get("time_budget_seconds"),
        "estimator_allowlist": json.dumps(config.get("estimator_allowlist", [])),
        "random_seed": config.get("random_seed"),
    }


def _attempt_metrics(record: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, Any] = {}
    search_result = record.get("search_result")
    if isinstance(search_result, Mapping):
        metrics["search.runtime_seconds"] = search_result.get("runtime_seconds")
    candidate = record.get("candidate_evaluation")
    if isinstance(candidate, Mapping):
        metrics.update(
            {f"candidate.{name}": candidate.get(name) for name in _METRIC_FIELDS}
        )
    baseline = record.get("baseline_result")
    if isinstance(baseline, Mapping) and isinstance(
        baseline.get("verified_metrics"), Mapping
    ):
        verified = baseline["verified_metrics"]
        metrics.update(
            {f"baseline.{name}": verified.get(name) for name in _METRIC_FIELDS}
        )
    decision = record.get("decision_result")
    if isinstance(decision, Mapping):
        for name in (
            "candidate_metric",
            "baseline_metric",
            "minimum_improvement",
            "retries_remaining",
        ):
            metrics[f"decision.{name}"] = decision.get(name)
    return _finite_values(metrics)


def _finite_values(values: Mapping[str, Any]) -> dict[str, float]:
    return {
        str(key): float(value)
        for key, value in values.items()
        if isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }


def _feature_boundaries(summary: Mapping[str, Any]) -> dict[str, Any]:
    dataset = summary.get("dataset", {})
    names = (
        "train_dimensions",
        "validation_dimensions",
        "train_feature_columns",
        "validation_feature_columns",
        "post_feature_engineering_columns",
        "post_feature_engineering_validation_columns",
        "final_model_feature_columns",
    )
    return {name: dataset.get(name) for name in names}


def _diagnostics(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "warnings": summary.get("warnings", {}),
        "runtime_warnings": summary.get("runtime_warnings", []),
        "errors": summary.get("error_state", {}),
        "uncaught_exception": summary.get("uncaught_exception"),
    }


def _log_mapping(client: Any, run_id: str, kind: str, values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        if value is None:
            continue
        if kind == "param":
            client.log_param(run_id, key, value)
        elif kind == "metric":
            client.log_metric(run_id, key, float(value), synchronous=True)
        else:
            raise ValueError(f"Unsupported log kind {kind!r}.")
