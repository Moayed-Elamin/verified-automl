"""Verified dummy-baseline evaluation for saved validation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier

from src.modeling.evaluation import evaluate_predictions
from src.modeling.schemas import BaselineResult, BaselineType


def _validate_threshold(threshold: float) -> float:
    """Validate and normalize a probability threshold."""
    if isinstance(threshold, bool):
        raise ValueError("threshold must be between 0 and 1 inclusive.")
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be between 0 and 1 inclusive.") from exc
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be between 0 and 1 inclusive.")
    return value


def _validate_labels(name: str, labels: Any, *, require_both_classes: bool) -> np.ndarray:
    """Validate binary labels and return a one-dimensional integer array."""
    values = np.asarray(labels)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if values.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError(f"{name} must contain only binary classes 0 and 1.")

    labels_int = values.astype(int)
    if require_both_classes and set(np.unique(labels_int).tolist()) != {0, 1}:
        raise ValueError(f"{name} must contain both binary classes 0 and 1.")
    return labels_int


def evaluate_dummy_baseline(
    y_train: Any,
    y_val: Any,
    artifact_root: str | Path,
    run_id: str,
    threshold: float = 0.5,
    random_seed: int = 42,
) -> BaselineResult:
    """Fit a deterministic prior baseline and evaluate validation probabilities."""
    threshold_value = _validate_threshold(threshold)
    y_train_arr = _validate_labels("y_train", y_train, require_both_classes=True)
    y_val_arr = _validate_labels("y_val", y_val, require_both_classes=False)

    X_train = np.zeros((len(y_train_arr), 1), dtype=float)
    X_val = np.zeros((len(y_val_arr), 1), dtype=float)
    classifier = DummyClassifier(strategy="prior", random_state=int(random_seed))
    classifier.fit(X_train, y_train_arr)

    probabilities = np.asarray(classifier.predict_proba(X_val))
    positive_indices = np.where(np.asarray(classifier.classes_) == 1)[0]
    if positive_indices.size != 1:
        raise ValueError("dummy baseline did not produce a positive-class probability column.")
    positive_probabilities = probabilities[:, int(positive_indices[0])].astype(float)
    if len(positive_probabilities) != len(y_val_arr):
        raise ValueError(
            "baseline probability length must match validation label length; got "
            f"{len(positive_probabilities)} and {len(y_val_arr)}."
        )

    baseline_dir = Path(artifact_root) / "agentic_automl" / "runs" / str(run_id) / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    labels_path = baseline_dir / "baseline_validation_labels.npy"
    probabilities_path = baseline_dir / "baseline_validation_probabilities.npy"
    np.save(labels_path, y_val_arr)
    np.save(probabilities_path, positive_probabilities)

    verified_metrics = evaluate_predictions(
        labels_path,
        probabilities_path,
        threshold=threshold_value,
    )
    return BaselineResult(
        baseline_type=BaselineType.MAJORITY_CLASS,
        verified_metrics=verified_metrics,
    )
