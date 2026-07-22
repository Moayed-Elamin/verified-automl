"""Run the Day 14E deterministic orchestration graph on synthetic data."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from dataclasses import fields, is_dataclass
from enum import Enum
from numbers import Integral
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts.run_day13_integration import (
    TARGET_COLUMN,
    _assert_raw_features_are_target_free,
    _create_synthetic_dataset,
    _final_feature_columns,
    _split_synthetic_dataset,
)
from src.modeling.schemas import MetricName, SearchConfig
from src.orchestration.graph import build_graph
from src.orchestration.graph_state import GraphState
from src.orchestration.state import OrchestrationStage, OrchestrationState

RANDOM_SEED = 42
DEFAULT_TIME_BUDGET_SECONDS = 3.0
DEFAULT_RETRY_BUDGET = 0
DEFAULT_MINIMUM_IMPROVEMENT = 0.0
ESTIMATOR_ALLOWLIST = ["lrl1"]
THRESHOLD = 0.5
SUMMARY_FILENAME = "orchestration_summary.json"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _generate_run_id() -> str:
    """Return a collision-resistant Day 14E run identifier."""
    return f"day14e-{uuid4().hex[:12]}"


def _validate_run_id(run_id: str | None) -> str:
    """Generate or validate a path-safe run identifier."""
    if run_id is None:
        return _generate_run_id()
    value = str(run_id)
    if not RUN_ID_PATTERN.fullmatch(value):
        raise ValueError(
            "run_id must be 1-128 characters, start with a letter or digit, and "
            "contain only letters, digits, dots, underscores, or hyphens."
        )
    return value


def _validate_time_budget(value: float) -> float:
    """Require a finite search budget of at least one second."""
    if isinstance(value, bool):
        raise ValueError("time_budget_seconds must be finite and at least 1 second.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "time_budget_seconds must be finite and at least 1 second."
        ) from exc
    if not math.isfinite(result) or result < 1.0:
        raise ValueError("time_budget_seconds must be finite and at least 1 second.")
    return result


def _validate_retry_budget(value: int) -> int:
    """Require a non-negative integer retry budget."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("retry_budget must be an integer greater than or equal to zero.")
    result = int(value)
    if result < 0:
        raise ValueError("retry_budget must be an integer greater than or equal to zero.")
    return result


def _validate_minimum_improvement(value: float) -> float:
    """Validate the decision gate's minimum-improvement policy before execution."""
    if isinstance(value, bool):
        raise ValueError(
            "minimum_improvement must be finite and greater than or equal to zero."
        )
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "minimum_improvement must be finite and greater than or equal to zero."
        ) from exc
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(
            "minimum_improvement must be finite and greater than or equal to zero."
        )
    return result


def _jsonable(value: Any) -> Any:
    """Recursively convert run evidence into standard JSON-compatible values."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value):
        return {item.name: _jsonable(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, set):
        return [_jsonable(item) for item in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _run_directories(artifact_root: Path, run_id: str, retry_budget: int) -> list[Path]:
    """Return every directory this bounded run could write beneath."""
    summary_dir = artifact_root / "agentic_automl" / "orchestration_runs" / run_id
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
    """Prevent a public run from overwriting any existing evidence."""
    existing = [
        path
        for path in _run_directories(artifact_root, run_id, retry_budget)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(f"Run {run_id!r} already has artifacts at {existing[0]}.")


def run_orchestration_workflow(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
) -> dict[str, Any]:
    """Execute the existing graph once and persist its authoritative summary."""
    resolved_run_id = _validate_run_id(run_id)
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
        result = build_graph().invoke(state)

    control = result["control"]
    transformed_train = result["X_train"]
    transformed_validation = result["X_val"]
    final_feature_columns = _final_feature_columns(result["preprocessor"])
    summary_dir = (
        artifact_root_path / "agentic_automl" / "orchestration_runs" / resolved_run_id
    )
    summary_path = summary_dir / SUMMARY_FILENAME

    summary = _jsonable(
        {
            "run_id": resolved_run_id,
            "current_stage": control.current_stage,
            "final_decision": control.final_decision,
            "attempt_count": result["attempt"],
            "retry_budget": control.retry_budget,
            "retries_used": control.retries_used,
            "retries_remaining": control.retries_remaining,
            "node_calls": result["node_calls"],
            "dataset": {
                "source": "deterministic_synthetic",
                "target_column": TARGET_COLUMN,
                "train_dimensions": [int(X_train.shape[0]), int(X_train.shape[1])],
                "validation_dimensions": [int(X_val.shape[0]), int(X_val.shape[1])],
                "train_feature_columns": [str(column) for column in X_train.columns],
                "validation_feature_columns": [str(column) for column in X_val.columns],
                "post_feature_engineering_columns": [
                    str(column) for column in transformed_train.columns
                ],
                "post_feature_engineering_validation_columns": [
                    str(column) for column in transformed_validation.columns
                ],
                "final_model_feature_columns": final_feature_columns,
            },
            "policy": {
                "primary_metric": MetricName.ROC_AUC,
                "threshold": THRESHOLD,
                "minimum_improvement": improvement,
                "random_seed": RANDOM_SEED,
            },
            "search_configuration": result["search_config"],
            "search_result": result["search_result"],
            "candidate_evaluation": result["candidate_evaluation"],
            "baseline_result": result["baseline_result"],
            "decision_result": result["decision_result"],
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
        description="Run the deterministic Day 14E orchestration workflow."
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
    summary = run_orchestration_workflow(
        artifact_root=args.artifact_root,
        run_id=args.run_id,
        time_budget_seconds=args.time_budget_seconds,
        retry_budget=args.retry_budget,
        minimum_improvement=args.minimum_improvement,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
