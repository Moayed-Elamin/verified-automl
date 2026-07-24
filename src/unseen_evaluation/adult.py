"""Narrow OpenML Adult adapter for the Day 25 final evaluation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from scripts.run_day13_integration import RANDOM_SEED, TARGET_COLUMN
from src.budget.contracts import BudgetPolicy
from src.orchestration.input_validation import validate_raw_dataset

ADULT_OPENML_DATA_ID = 1590
ADULT_DATASET_SOURCE = "openml:adult:data_id=1590"
ADULT_TARGET_MAPPING = {
    "<=50K": 0,
    "<=50K.": 0,
    ">50K": 1,
    ">50K.": 1,
}


def adapt_adult_target(target: Any) -> tuple[np.ndarray, dict[str, int]]:
    """Map only documented Adult income labels to canonical integer zero/one."""
    series = pd.Series(target, copy=True)
    if series.isna().any():
        raise ValueError("Adult target must not contain missing labels.")
    labels = sorted(str(value) for value in series.unique().tolist())
    unknown = sorted(set(labels) - set(ADULT_TARGET_MAPPING))
    if unknown:
        raise ValueError(f"Adult target contains unsupported labels: {unknown!r}.")
    observed_mapping = {label: ADULT_TARGET_MAPPING[label] for label in labels}
    mapped = series.astype(str).map(observed_mapping)
    if mapped.isna().any():
        raise ValueError("Adult target mapping produced missing labels.")
    return mapped.to_numpy(dtype=np.int64), observed_mapping


def fetch_adult_income() -> tuple[pd.DataFrame, np.ndarray, dict[str, Any], dict[str, int]]:
    """Fetch only OpenML Adult and return unmodified features plus adapted target."""
    bunch = fetch_openml(data_id=ADULT_OPENML_DATA_ID, as_frame=True, parser="auto")
    if not isinstance(bunch.data, pd.DataFrame):
        raise TypeError("OpenML Adult must return a pandas DataFrame.")
    features = bunch.data.copy(deep=True)
    target, mapping = adapt_adult_target(bunch.target)
    missing_count = int(features.isna().sum().sum())
    literal_question_count = int((features.astype(object) == "?").sum().sum())
    target_series = pd.Series(bunch.target)
    memory_bytes = int(
        features.memory_usage(index=True, deep=True).sum()
        + target_series.memory_usage(index=True, deep=True)
    )
    details = dict(getattr(bunch, "details", {}) or {})
    evidence = {
        "openml_data_id": ADULT_OPENML_DATA_ID,
        "name": str(details.get("name", "adult")),
        "version": (
            int(details["version"]) if details.get("version") is not None else None
        ),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_shape": [int(features.shape[0]), int(features.shape[1])],
        "target_name": str(getattr(bunch.target, "name", "class")),
        "original_target_values": sorted(
            str(value) for value in target_series.unique().tolist()
        ),
        "feature_columns": [str(column) for column in features.columns],
        "feature_dtypes": {
            str(column): str(dtype) for column, dtype in features.dtypes.items()
        },
        "feature_missing_count": missing_count,
        "literal_question_count": literal_question_count,
        "missing_representation": (
            "null_values" if missing_count and not literal_question_count
            else "literal_question_category" if literal_question_count
            else "none_observed"
        ),
        "target_missing_count": int(target_series.isna().sum()),
        "memory_bytes": memory_bytes,
    }
    return features, target, evidence, mapping


def prepare_adult_split(
    features: pd.DataFrame,
    target: np.ndarray,
    *,
    policy: BudgetPolicy,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Validate raw Adult data, then create one deterministic stratified split."""
    raw = features.copy(deep=True)
    raw[TARGET_COLUMN] = np.asarray(target).copy()
    validate_raw_dataset(raw, TARGET_COLUMN, limits=policy)
    X_train, X_val, y_train, y_val = train_test_split(
        features,
        np.asarray(target),
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=target,
    )
    return (
        X_train.reset_index(drop=True),
        np.asarray(y_train, dtype=np.int64).copy(),
        X_val.reset_index(drop=True),
        np.asarray(y_val, dtype=np.int64).copy(),
    )


def split_fingerprint(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> str:
    """Hash values, indexes, schema, dtypes, targets, and class counts."""
    digest = hashlib.sha256()
    for name, frame in (("X_train", X_train), ("X_val", X_val)):
        digest.update(name.encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
        digest.update(
            json.dumps(
                {
                    "columns": [str(column) for column in frame.columns],
                    "dtypes": [str(dtype) for dtype in frame.dtypes],
                    "shape": list(frame.shape),
                },
                sort_keys=True,
            ).encode()
        )
    for name, values in (("y_train", y_train), ("y_val", y_val)):
        array = np.asarray(values)
        unique, counts = np.unique(array, return_counts=True)
        digest.update(name.encode())
        digest.update(array.tobytes())
        digest.update(
            json.dumps(
                {
                    "dtype": str(array.dtype),
                    "shape": list(array.shape),
                    "class_counts": {
                        str(int(label)): int(count)
                        for label, count in zip(unique, counts, strict=True)
                    },
                },
                sort_keys=True,
            ).encode()
        )
    return digest.hexdigest()
