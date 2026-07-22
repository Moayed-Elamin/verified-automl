"""Run the Day 18A multi-agent supervisor on deterministic synthetic data."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_orchestration_graph import (
    DEFAULT_MINIMUM_IMPROVEMENT,
    DEFAULT_RETRY_BUDGET,
    DEFAULT_TIME_BUDGET_SECONDS,
    ESTIMATOR_ALLOWLIST,
    RANDOM_SEED,
    TARGET_COLUMN,
    THRESHOLD,
    _assert_raw_features_are_target_free,
    _create_synthetic_dataset,
    _final_feature_columns,
    _jsonable,
    _split_synthetic_dataset,
    _validate_minimum_improvement,
    _validate_retry_budget,
    _validate_run_id,
    _validate_time_budget,
)
from src.agents.supervisor import build_agent_handoff_audit, build_supervisor_graph
from src.modeling.schemas import MetricName, SearchConfig
from src.orchestration.graph_state import GraphState
from src.orchestration.state import OrchestrationStage, OrchestrationState

SUMMARY_FILENAME = "supervisor_summary.json"


def _generate_run_id() -> str:
    """Return a collision-resistant Day 18B run identifier."""
    return f"day18b-{uuid4().hex[:12]}"


def _run_directories(artifact_root: Path, run_id: str, retry_budget: int) -> list[Path]:
    """Return every directory this bounded supervisor run could write beneath."""
    summary_dir = artifact_root / "agentic_automl" / "supervisor_runs" / run_id
    attempt_dirs = [
        artifact_root
        / f"attempt_{attempt}"
        / "agentic_automl"
        / "runs"
        / run_id
        for attempt in range(1, retry_budget + 2)
    ]
    return [summary_dir, *attempt_dirs]


def _assert_run_is_new(artifact_root: Path, run_id: str, retry_budget: int) -> None:
    """Reject a run when any summary or possible attempt evidence exists."""
    existing = [
        path
        for path in _run_directories(artifact_root, run_id, retry_budget)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(f"Run {run_id!r} already has artifacts at {existing[0]}.")


def _columns(frame: Any) -> list[str]:
    """Return frame columns when a completed stage supplied a tabular value."""
    if frame is None or not hasattr(frame, "columns"):
        return []
    return [str(column) for column in frame.columns]


def _partial_result_from_state(state: GraphState) -> dict[str, Any]:
    """Snapshot best-effort evidence from the caller-owned state after a crash."""
    return {
        "control": state.control,
        "attempt": state.attempt,
        "node_calls": state.node_calls,
        "X_train": state.X_train,
        "X_val": state.X_val,
        "preprocessor": state.preprocessor,
        "search_config": state.search_config,
        "search_result": state.search_result,
        "candidate_evaluation": state.candidate_evaluation,
        "baseline_result": state.baseline_result,
        "decision_result": state.decision_result,
    }


def run_agent_supervisor(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
) -> dict[str, Any]:
    """Execute one compiled supervisor graph and persist its authoritative summary."""
    candidate_run_id = _generate_run_id() if run_id is None else run_id
    resolved_run_id = _validate_run_id(candidate_run_id)
    budget = _validate_time_budget(time_budget_seconds)
    retries = _validate_retry_budget(retry_budget)
    improvement = _validate_minimum_improvement(minimum_improvement)
    artifact_root_path = Path(artifact_root)
    _assert_run_is_new(artifact_root_path, resolved_run_id, retries)

    dataset = _create_synthetic_dataset()
    X_train, y_train, X_val, y_val = _split_synthetic_dataset(dataset)
    _assert_raw_features_are_target_free(X_train, X_val)
    profile_frame = X_train.copy()
    profile_frame[TARGET_COLUMN] = y_train

    search_config = SearchConfig(
        primary_metric=MetricName.ROC_AUC,
        time_budget_seconds=budget,
        estimator_allowlist=ESTIMATOR_ALLOWLIST,
        random_seed=RANDOM_SEED,
        run_id=resolved_run_id,
    )
    state = GraphState(
        control=OrchestrationState(
            run_id=resolved_run_id,
            current_stage=OrchestrationStage.PROFILE,
            retry_budget=retries,
        ),
        raw_df=profile_frame,
        target_col=TARGET_COLUMN,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        artifact_root=str(artifact_root_path),
        primary_metric=MetricName.ROC_AUC,
        minimum_improvement=improvement,
        threshold=THRESHOLD,
        random_seed=RANDOM_SEED,
        search_config=search_config,
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        try:
            result = build_supervisor_graph().invoke(state)
        except Exception as exc:  # noqa: BLE001 - persist uncaught graph failures
            uncaught_exception = exc
            evidence = _partial_result_from_state(state)
        else:
            uncaught_exception = None
            evidence = result

    control = evidence["control"]
    audit = build_agent_handoff_audit(evidence)
    audit_evidence: Any = audit
    if uncaught_exception is not None:
        audit_evidence = audit.to_dict()
        audit_evidence["status"] = "failed"
        audit_evidence["final_decision"] = None

    if uncaught_exception is not None:
        execution_outcome = "uncaught_exception"
    elif control.error_state:
        execution_outcome = "node_recorded_failure"
    else:
        execution_outcome = "completed"

    transformed_train = evidence.get("X_train")
    transformed_validation = evidence.get("X_val")
    preprocessor = evidence.get("preprocessor")
    final_feature_columns = (
        _final_feature_columns(preprocessor) if preprocessor is not None else []
    )
    summary_dir = (
        artifact_root_path / "agentic_automl" / "supervisor_runs" / resolved_run_id
    )
    summary_path = summary_dir / SUMMARY_FILENAME

    summary = _jsonable(
        {
            "run_id": resolved_run_id,
            "current_stage": control.current_stage,
            "final_decision": (
                None if uncaught_exception is not None else control.final_decision
            ),
            "supervisor_status": (
                "failed" if uncaught_exception is not None else audit.status
            ),
            "execution_outcome": execution_outcome,
            "uncaught_exception": (
                {
                    "type": type(uncaught_exception).__name__,
                    "message": str(uncaught_exception),
                }
                if uncaught_exception is not None
                else None
            ),
            "partial_evidence": (
                {
                    "available": True,
                    "source": "caller_owned_graph_state",
                    "langgraph_exception_state_available": False,
                }
                if uncaught_exception is not None
                else None
            ),
            "agent_calls": audit.agent_calls,
            "attempt_count": evidence.get("attempt", 1),
            "retry_budget": control.retry_budget,
            "retries_used": control.retries_used,
            "retries_remaining": control.retries_remaining,
            "node_calls": evidence.get("node_calls", []),
            "supervisor_audit": audit_evidence,
            "dataset": {
                "source": "deterministic_synthetic",
                "target_column": TARGET_COLUMN,
                "train_dimensions": [int(X_train.shape[0]), int(X_train.shape[1])],
                "validation_dimensions": [int(X_val.shape[0]), int(X_val.shape[1])],
                "train_feature_columns": [str(column) for column in X_train.columns],
                "validation_feature_columns": [
                    str(column) for column in X_val.columns
                ],
                "post_feature_engineering_columns": _columns(transformed_train),
                "post_feature_engineering_validation_columns": _columns(
                    transformed_validation
                ),
                "final_model_feature_columns": final_feature_columns,
            },
            "policy": {
                "primary_metric": MetricName.ROC_AUC,
                "threshold": THRESHOLD,
                "minimum_improvement": improvement,
                "random_seed": RANDOM_SEED,
            },
            "search_configuration": evidence.get("search_config"),
            "search_result": evidence.get("search_result"),
            "candidate_evaluation": evidence.get("candidate_evaluation"),
            "baseline_result": evidence.get("baseline_result"),
            "decision_result": evidence.get("decision_result"),
            "error_state": control.error_state,
            "warnings": control.warnings,
            "runtime_warnings": list(
                dict.fromkeys(str(item.message) for item in caught_warnings)
            ),
            "artifact_paths": control.artifact_paths,
            "summary_artifact_path": summary_path,
        }
    )

    summary_dir.mkdir(parents=True, exist_ok=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the deterministic Day 18B multi-agent supervisor."
    )
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--time-budget-seconds", type=float, default=DEFAULT_TIME_BUDGET_SECONDS
    )
    parser.add_argument("--retry-budget", type=int, default=DEFAULT_RETRY_BUDGET)
    parser.add_argument(
        "--minimum-improvement", type=float, default=DEFAULT_MINIMUM_IMPROVEMENT
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_agent_supervisor(
        artifact_root=args.artifact_root,
        run_id=args.run_id,
        time_budget_seconds=args.time_budget_seconds,
        retry_budget=args.retry_budget,
        minimum_improvement=args.minimum_improvement,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
