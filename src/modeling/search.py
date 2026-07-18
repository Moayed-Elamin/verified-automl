"""Bounded FLAML model-search boundary.

This module owns only search orchestration and artifact persistence. Metric
verification, baseline comparison, and accept/retry/stop decisions belong to
later stages.
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from src.modeling.schemas import SearchConfig, SearchResult, SearchStatus, TaskType

FLAML_AUTOML_INSTALL_COMMAND = r'.venv\Scripts\python.exe -m pip install "flaml[automl]"'


def _load_flaml_automl() -> tuple[type[Any], str]:
    """Load FLAML AutoML lazily and explain missing optional dependencies."""
    try:
        import flaml
        from flaml import AutoML
    except ImportError as exc:
        raise ImportError(
            "FLAML AutoML is unavailable. Install the AutoML extra inside this "
            f"project venv with: {FLAML_AUTOML_INSTALL_COMMAND}"
        ) from exc
    return AutoML, str(getattr(flaml, "__version__", "unknown"))


def _validate_feature_frame(name: str, frame: Any) -> pd.DataFrame:
    """Validate and return a feature DataFrame."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError(f"{name} must not be empty.")
    if frame.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature column.")
    return frame


def _target_array(name: str, target: Any) -> np.ndarray:
    """Return a one-dimensional target array."""
    values = np.asarray(target)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if values.shape[0] == 0:
        raise ValueError(f"{name} must not be empty.")
    return values


def _validate_inputs(
    X_train: Any, y_train: Any, X_val: Any, y_val: Any, config: SearchConfig
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Validate train/validation inputs for binary classification search."""
    if config.task != TaskType.BINARY_CLASSIFICATION:
        raise ValueError("run_model_search supports binary_classification only.")

    X_train_df = _validate_feature_frame("X_train", X_train)
    X_val_df = _validate_feature_frame("X_val", X_val)
    y_train_arr = _target_array("y_train", y_train)
    y_val_arr = _target_array("y_val", y_val)

    if len(X_train_df) != len(y_train_arr):
        raise ValueError(
            f"Training row count mismatch: X_train has {len(X_train_df)} rows, "
            f"y_train has {len(y_train_arr)} rows."
        )
    if len(X_val_df) != len(y_val_arr):
        raise ValueError(
            f"Validation row count mismatch: X_val has {len(X_val_df)} rows, "
            f"y_val has {len(y_val_arr)} rows."
        )
    if list(X_train_df.columns) != list(X_val_df.columns):
        raise ValueError("Training and validation feature columns must match exactly.")

    for name, target in (("y_train", y_train_arr), ("y_val", y_val_arr)):
        observed = set(pd.Series(target).dropna().unique().tolist())
        if observed != {0, 1}:
            raise ValueError(
                f"{name} must contain exactly the binary classes 0 and 1; got {sorted(observed)!r}."
            )

    return X_train_df, y_train_arr, X_val_df, y_val_arr


def _fit_preprocessor(preprocessor: Any, X_train: pd.DataFrame, y_train: np.ndarray) -> Any:
    """Fit a sklearn-compatible preprocessor on training data only."""
    fit = getattr(preprocessor, "fit", None)
    if fit is None:
        raise TypeError("preprocessor must expose a fit method.")
    signature = inspect.signature(fit)
    parameters = list(signature.parameters.values())
    supports_y = any(p.kind == p.VAR_POSITIONAL for p in parameters) or any(
        p.name == "y" for p in parameters
    )
    if supports_y:
        fit(X_train, y_train)
    else:
        fit(X_train)
    return preprocessor


def _transform(preprocessor: Any, name: str, frame: pd.DataFrame) -> Any:
    """Transform a feature frame with a fitted preprocessor."""
    transform = getattr(preprocessor, "transform", None)
    if transform is None:
        raise TypeError("preprocessor must expose a transform method.")
    transformed = transform(frame)
    if not hasattr(transformed, "shape"):
        raise TypeError(f"{name} transformed output must expose a shape.")
    if transformed.shape[0] != len(frame):
        raise ValueError(
            f"{name} transformed row count mismatch: got {transformed.shape[0]}, "
            f"expected {len(frame)}."
        )
    _validate_finite_numeric(name, transformed)
    return transformed


def _validate_finite_numeric(name: str, matrix: Any) -> None:
    """Reject non-finite transformed numeric values where practical."""
    try:
        from scipy import sparse
    except ImportError:  # pragma: no cover - scipy is present in the project venv.
        sparse = None

    values = matrix.data if sparse is not None and sparse.issparse(matrix) else matrix
    if isinstance(values, (pd.DataFrame, pd.Series)):
        array = values.to_numpy()
    else:
        array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} transformed output must be numeric.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} transformed output contains NaN or infinite values.")


def _jsonable(value: Any) -> Any:
    """Convert common numpy values to JSON-compatible objects."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _best_config(automl: Any) -> dict[str, Any]:
    """Read the best config from current FLAML variants and test doubles."""
    for attr in ("best_config", "best_config_"):
        value = getattr(automl, attr, None)
        if value is not None:
            return _jsonable(value)
    return {}


def _selected_estimator(automl: Any) -> str | None:
    """Read the selected estimator from current FLAML variants and test doubles."""
    for attr in ("best_estimator", "best_estimator_"):
        value = getattr(automl, attr, None)
        if value is not None:
            return str(value)
    return None


def _validation_probabilities(automl: Any, X_val_transformed: Any) -> np.ndarray:
    """Return positive-class validation probabilities."""
    predict_proba = getattr(automl, "predict_proba", None)
    if predict_proba is None:
        raise TypeError("FLAML AutoML object must expose predict_proba.")
    probabilities = np.asarray(predict_proba(X_val_transformed))
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("predict_proba must return a 2D array with a positive-class column.")
    positive = probabilities[:, 1].astype(float)
    if not np.isfinite(positive).all():
        raise ValueError("Validation probabilities contain NaN or infinite values.")
    return positive


def run_model_search(
    X_train: pd.DataFrame,
    y_train: Any,
    X_val: pd.DataFrame,
    y_val: Any,
    preprocessor: Any,
    config: SearchConfig,
    artifact_root: str | Path,
) -> SearchResult:
    """Run bounded model search on train/validation data only.

    The supplied preprocessor is fitted on training data only, then reused to
    transform training and validation features. No test-set inputs are accepted.
    """
    X_train_df, y_train_arr, X_val_df, y_val_arr = _validate_inputs(
        X_train, y_train, X_val, y_val, config
    )
    AutoML, flaml_version = _load_flaml_automl()

    run_dir = Path(artifact_root) / "agentic_automl" / "runs" / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    label_path = run_dir / "validation_labels.npy"
    prediction_path = run_dir / "validation_probabilities.npy"
    metadata_path = run_dir / "search_metadata.json"

    _fit_preprocessor(preprocessor, X_train_df, y_train_arr)
    X_train_transformed = _transform(preprocessor, "X_train", X_train_df)
    X_val_transformed = _transform(preprocessor, "X_val", X_val_df)

    automl = AutoML()
    fit_kwargs = {
        "X_train": X_train_transformed,
        "y_train": y_train_arr,
        "X_val": X_val_transformed,
        "y_val": y_val_arr,
        "task": "classification",
        "metric": config.primary_metric.value,
        "time_budget": config.time_budget_seconds,
        "estimator_list": config.estimator_allowlist or None,
        "seed": config.random_seed,
        "verbose": 0,
        "log_file_name": "",
        "retrain_full": False,
    }

    start = time.perf_counter()
    automl.fit(**fit_kwargs)
    runtime_seconds = time.perf_counter() - start

    validation_probabilities = _validation_probabilities(automl, X_val_transformed)
    np.save(label_path, y_val_arr)
    np.save(prediction_path, validation_probabilities)

    selected_estimator = _selected_estimator(automl)
    best_config = _best_config(automl)
    metadata = {
        "run_id": config.run_id,
        "selected_estimator": selected_estimator,
        "best_config": best_config,
        "runtime_seconds": runtime_seconds,
        "search_config": config.to_dict(),
        "training_row_count": int(len(X_train_df)),
        "validation_row_count": int(len(X_val_df)),
        "transformed_train_shape": [int(v) for v in X_train_transformed.shape],
        "transformed_validation_shape": [int(v) for v in X_val_transformed.shape],
        "prediction_artifact_path": str(prediction_path),
        "label_artifact_path": str(label_path),
        "flaml_version": flaml_version,
        "sklearn_version": sklearn.__version__,
        "flaml_automl_install_command": FLAML_AUTOML_INSTALL_COMMAND,
    }
    metadata_path.write_text(json.dumps(_jsonable(metadata), indent=2), encoding="utf-8")

    return SearchResult(
        run_id=config.run_id,
        selected_estimator=selected_estimator,
        best_config=best_config,
        runtime_seconds=runtime_seconds,
        prediction_artifact_path=str(prediction_path),
        label_artifact_path=str(label_path),
        warnings=[],
        errors=[],
        status=SearchStatus.COMPLETED,
    )
