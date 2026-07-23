"""Run the deterministic Day 13E1 synthetic modeling integration."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import warnings
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from src.eda.profile import profile_dataframe
from src.modeling.baseline import evaluate_dummy_baseline
from src.modeling.decision import decide_model_action
from src.modeling.evaluation import evaluate_predictions
from src.modeling.schemas import MetricName, SearchConfig
from src.modeling.search import run_model_search
from src.orchestration.input_validation import (
    is_target_feature_name,
    validate_raw_dataset,
)
from src.preprocessing.pipeline import build_preprocessing_pipeline

TARGET_COLUMN = "target"
RANDOM_SEED = 42
DEFAULT_TIME_BUDGET_SECONDS = 3.0
ESTIMATOR_ALLOWLIST = ["lrl1"]
THRESHOLD = 0.5
MINIMUM_IMPROVEMENT = 0.0
RETRIES_REMAINING = 0
POLICY_SCOPE = "integration_validation_only"
SYNTHETIC_DATA_NOTES = [
    "Numeric features were rounded to one decimal to prevent near-unique "
    "synthetic columns from being classified as identifiers."
]


def _generate_run_id() -> str:
    """Return a collision-resistant Day 13E1 run identifier."""
    return f"day13e1-{uuid4().hex[:12]}"


def _validate_time_budget(time_budget_seconds: float) -> float:
    """Require a finite integration budget of at least one second."""
    if isinstance(time_budget_seconds, bool):
        raise ValueError("time_budget_seconds must be finite and at least 1 second.")
    try:
        value = float(time_budget_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "time_budget_seconds must be finite and at least 1 second."
        ) from exc
    if not math.isfinite(value) or value < 1.0:
        raise ValueError("time_budget_seconds must be finite and at least 1 second.")
    return value


def _create_synthetic_dataset() -> pd.DataFrame:
    """Create deterministic mixed-type binary-classification data."""
    features, target = make_classification(
        n_samples=160,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        n_repeated=0,
        n_classes=2,
        weights=[0.5, 0.5],
        flip_y=0.0,
        random_state=RANDOM_SEED,
    )
    feature_columns = [f"numeric_{index}" for index in range(features.shape[1])]
    frame = pd.DataFrame(features, columns=feature_columns).round(1)
    frame["risk_band"] = np.where(
        frame["numeric_0"] >= frame["numeric_0"].median(), "upper", "lower"
    )
    regions = np.asarray(["north", "south", "east", "west"], dtype=object)
    frame["region"] = regions[np.arange(len(frame)) % len(regions)]
    frame[TARGET_COLUMN] = target.astype(int)
    return frame


def _split_synthetic_dataset(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Create the explicit stratified train/validation boundary."""
    target = validate_raw_dataset(dataset, TARGET_COLUMN)
    train_frame, validation_frame = train_test_split(
        dataset,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=target,
    )
    train_frame = train_frame.reset_index(drop=True)
    validation_frame = validation_frame.reset_index(drop=True)

    X_train = train_frame.drop(columns=[TARGET_COLUMN])
    y_train = train_frame[TARGET_COLUMN].to_numpy(dtype=int)
    X_val = validation_frame.drop(columns=[TARGET_COLUMN])
    y_val = validation_frame[TARGET_COLUMN].to_numpy(dtype=int)
    _assert_raw_features_are_target_free(X_train, X_val)
    return X_train, y_train, X_val, y_val


def _assert_raw_features_are_target_free(
    X_train: pd.DataFrame, X_val: pd.DataFrame
) -> None:
    """Fail before preprocessing when target-derived names appear in features."""
    leaking = {
        name: [
            str(column)
            for column in frame.columns
            if _is_target_feature_name(column)
        ]
        for name, frame in (("X_train", X_train), ("X_val", X_val))
    }
    leaking = {name: columns for name, columns in leaking.items() if columns}
    if leaking:
        details = ", ".join(f"{name}={columns!r}" for name, columns in leaking.items())
        raise ValueError(f"Target leakage detected in raw features: {details}.")


def _is_target_feature_name(feature_name: str) -> bool:
    """Recognize exact or target-prefixed raw and transformed feature names."""
    return is_target_feature_name(feature_name, TARGET_COLUMN)


def _final_feature_columns(preprocessor: Any) -> list[str]:
    """Read fitted output names and verify the target was never selected."""
    selected_columns: list[str] = []
    for _name, _transformer, columns in getattr(preprocessor, "transformers_", []):
        if isinstance(columns, (list, tuple, np.ndarray, pd.Index)):
            selected_columns.extend(str(column) for column in columns)
    if TARGET_COLUMN in selected_columns:
        raise ValueError(
            f"Target leakage detected: {TARGET_COLUMN!r} was selected by the preprocessor."
        )

    try:
        feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception as exc:
        raise ValueError("Unable to determine the final model feature-column names.") from exc
    leaking_names = [name for name in feature_names if _is_target_feature_name(name)]
    if leaking_names:
        raise ValueError(
            "Target leakage detected in final model feature-column names: "
            f"{leaking_names!r}."
        )
    if not feature_names:
        raise ValueError("The final model feature-column list must not be empty.")
    return feature_names


def _target_balance(labels: np.ndarray) -> dict[str, Any]:
    """Return JSON-ready binary target counts and rate."""
    values, counts = np.unique(labels, return_counts=True)
    class_counts = {str(int(value)): int(count) for value, count in zip(values, counts)}
    return {
        "class_counts": class_counts,
        "positive_class_rate": float(np.asarray(labels, dtype=float).mean()),
    }


def _observed_improvement(decision: Any) -> float | None:
    """Project the verified decision metrics into the integration summary."""
    if decision.candidate_metric is None or decision.baseline_metric is None:
        return None
    return float(decision.candidate_metric - decision.baseline_metric)


def run_day13_integration(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
) -> dict[str, Any]:
    """Run and persist the Day 13E1 synthetic integration workflow."""
    budget = _validate_time_budget(time_budget_seconds)
    resolved_run_id = _generate_run_id() if run_id is None else str(run_id)
    if not resolved_run_id:
        raise ValueError("run_id must not be empty.")

    artifact_root_path = Path(artifact_root)
    run_dir = artifact_root_path / "agentic_automl" / "runs" / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        dataset = _create_synthetic_dataset()
        X_train, y_train, X_val, y_val = _split_synthetic_dataset(dataset)
        _assert_raw_features_are_target_free(X_train, X_val)

        profile_frame = X_train.copy()
        profile_frame[TARGET_COLUMN] = y_train
        train_profile = profile_dataframe(profile_frame, target_col=TARGET_COLUMN)
        preprocessor, preprocessing_decisions = build_preprocessing_pipeline(
            train_profile, TARGET_COLUMN
        )
        non_drop_columns = {
            column
            for treatment, columns in preprocessing_decisions["_summary"][
                "columns_by_treatment"
            ].items()
            if treatment != "drop"
            for column in columns
        }
        if TARGET_COLUMN in non_drop_columns:
            raise ValueError(
                f"Target leakage detected: {TARGET_COLUMN!r} has a model treatment."
            )

        config = SearchConfig(
            primary_metric=MetricName.ROC_AUC,
            time_budget_seconds=budget,
            estimator_allowlist=ESTIMATOR_ALLOWLIST,
            random_seed=RANDOM_SEED,
            run_id=resolved_run_id,
        )
        search_result = run_model_search(
            X_train,
            y_train,
            X_val,
            y_val,
            preprocessor,
            config,
            artifact_root_path,
        )
        final_feature_columns = _final_feature_columns(preprocessor)
        candidate = evaluate_predictions(
            search_result.label_artifact_path,
            search_result.prediction_artifact_path,
            threshold=THRESHOLD,
        )
        baseline = evaluate_dummy_baseline(
            y_train,
            y_val,
            artifact_root_path,
            resolved_run_id,
            threshold=THRESHOLD,
            random_seed=RANDOM_SEED,
        )
        decision = decide_model_action(
            candidate,
            baseline,
            MetricName.ROC_AUC,
            minimum_improvement=MINIMUM_IMPROVEMENT,
            retries_remaining=RETRIES_REMAINING,
        )

    if candidate.sample_count != baseline.verified_metrics.sample_count:
        raise ValueError("Candidate and baseline validation sample counts do not match.")
    if candidate.threshold != baseline.verified_metrics.threshold:
        raise ValueError("Candidate and baseline probability thresholds do not match.")

    search_metadata_path = run_dir / "search_metadata.json"
    baseline_dir = run_dir / "baseline"
    summary_path = run_dir / "day13_summary.json"
    warning_messages = list(
        dict.fromkeys(
            [*search_result.warnings, *(str(item.message) for item in caught_warnings)]
        )
    )

    summary = {
        "run_id": resolved_run_id,
        "policy_scope": POLICY_SCOPE,
        "synthetic_data_notes": SYNTHETIC_DATA_NOTES,
        "train_dimensions": {
            "rows": int(X_train.shape[0]),
            "columns": int(X_train.shape[1]),
        },
        "validation_dimensions": {
            "rows": int(X_val.shape[0]),
            "columns": int(X_val.shape[1]),
        },
        "target_balance": {
            "train": _target_balance(y_train),
            "validation": _target_balance(y_val),
        },
        "train_feature_columns": [str(column) for column in X_train.columns],
        "validation_feature_columns": [str(column) for column in X_val.columns],
        "final_feature_columns": final_feature_columns,
        "selected_estimator": search_result.selected_estimator,
        "search_runtime_seconds": search_result.runtime_seconds,
        "candidate_evaluation": candidate.to_dict(),
        "baseline": baseline.to_dict(),
        "decision": decision.to_dict(),
        "primary_metric": MetricName.ROC_AUC.value,
        "observed_improvement": _observed_improvement(decision),
        "search_configuration": config.to_dict(),
        "search_artifact_paths": {
            "labels": search_result.label_artifact_path,
            "probabilities": search_result.prediction_artifact_path,
            "metadata": str(search_metadata_path),
        },
        "baseline_artifact_paths": {
            "labels": str(baseline_dir / "baseline_validation_labels.npy"),
            "probabilities": str(
                baseline_dir / "baseline_validation_probabilities.npy"
            ),
        },
        "summary_artifact_path": str(summary_path),
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "flaml": version("flaml"),
        },
        "warnings": warning_messages,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the deterministic Day 13E1 synthetic integration."
    )
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--time-budget-seconds", type=float, default=DEFAULT_TIME_BUDGET_SECONDS
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_day13_integration(
        artifact_root=args.artifact_root,
        run_id=args.run_id,
        time_budget_seconds=args.time_budget_seconds,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
