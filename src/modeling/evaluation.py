"""Independent metric evaluation for saved validation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.modeling.schemas import EvaluationResult


def _validate_threshold(threshold: float) -> float:
    """Validate and normalize the probability threshold."""
    if isinstance(threshold, bool):
        raise ValueError("threshold must be between 0 and 1 inclusive.")
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be between 0 and 1 inclusive.") from exc
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be between 0 and 1 inclusive.")
    return value


def _load_vector(name: str, path: str | Path) -> np.ndarray:
    """Load a one-dimensional NumPy artifact."""
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise FileNotFoundError(f"{name} artifact not found: {artifact_path}")
    try:
        loaded = np.load(artifact_path, allow_pickle=False)
    except Exception as exc:
        raise ValueError(
            f"{name} artifact is unreadable or malformed: {artifact_path}"
        ) from exc
    if not isinstance(loaded, np.ndarray):
        raise ValueError(f"{name} artifact must be a NumPy array: {artifact_path}")
    if loaded.ndim != 1:
        raise ValueError(
            f"{name} artifact must be one-dimensional; got shape {loaded.shape}."
        )
    if loaded.size == 0:
        raise ValueError(f"{name} artifact must not be empty.")
    return loaded


def _validate_labels(labels: np.ndarray) -> np.ndarray:
    """Validate binary labels and return integer labels."""
    valid_mask = (labels == 0) | (labels == 1)
    if not np.all(valid_mask):
        raise ValueError("labels must contain only binary classes 0 and 1.")
    labels_int = labels.astype(int)
    if set(np.unique(labels_int).tolist()) != {0, 1}:
        raise ValueError("labels must contain both binary classes 0 and 1.")
    return labels_int


def _validate_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """Validate positive-class probabilities and return floats."""
    if not np.issubdtype(probabilities.dtype, np.number):
        raise ValueError("probabilities artifact must be numeric.")
    probabilities_float = probabilities.astype(float)
    if not np.isfinite(probabilities_float).all():
        raise ValueError("probabilities must not contain NaN or infinite values.")
    if ((probabilities_float < 0.0) | (probabilities_float > 1.0)).any():
        raise ValueError("probabilities must be between 0 and 1 inclusive.")
    return probabilities_float


def evaluate_predictions(
    labels_path: str | Path,
    probabilities_path: str | Path,
    threshold: float = 0.5,
) -> EvaluationResult:
    """Evaluate saved validation labels and positive-class probabilities."""
    threshold_value = _validate_threshold(threshold)
    labels = _load_vector("labels", labels_path)
    probabilities = _load_vector("probabilities", probabilities_path)

    if len(labels) != len(probabilities):
        raise ValueError(
            f"labels and probabilities must have the same length; got "
            f"{len(labels)} and {len(probabilities)}."
        )

    labels_int = _validate_labels(labels)
    probabilities_float = _validate_probabilities(probabilities)
    predictions = (probabilities_float >= threshold_value).astype(int)

    return EvaluationResult(
        sample_count=int(labels_int.size),
        positive_class_rate=float(labels_int.mean()),
        roc_auc=float(roc_auc_score(labels_int, probabilities_float)),
        pr_auc=float(average_precision_score(labels_int, probabilities_float)),
        log_loss=float(log_loss(labels_int, probabilities_float, labels=[0, 1])),
        precision=float(precision_score(labels_int, predictions, zero_division=0)),
        recall=float(recall_score(labels_int, predictions, zero_division=0)),
        f1=float(f1_score(labels_int, predictions, zero_division=0)),
        confusion_matrix=confusion_matrix(
            labels_int, predictions, labels=[0, 1]
        ).astype(int).tolist(),
        threshold=threshold_value,
        valid=True,
        errors=[],
    )
