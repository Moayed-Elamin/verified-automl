"""Typed, deterministic validation for raw datasets and prepared splits."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from src.modeling.schemas import SerializableContract, coerce_enum

INPUT_VALIDATION_PHASE = "input_validation"


class InputValidationCode(str, Enum):
    INVALID_DATASET_SOURCE = "INVALID_DATASET_SOURCE"
    INVALID_FEATURE_FRAME = "INVALID_FEATURE_FRAME"
    EMPTY_FEATURE_FRAME = "EMPTY_FEATURE_FRAME"
    INVALID_FEATURE_COLUMN = "INVALID_FEATURE_COLUMN"
    DUPLICATE_FEATURE_COLUMNS = "DUPLICATE_FEATURE_COLUMNS"
    FEATURE_SCHEMA_MISMATCH = "FEATURE_SCHEMA_MISMATCH"
    INVALID_TARGET_SHAPE = "INVALID_TARGET_SHAPE"
    TARGET_LENGTH_MISMATCH = "TARGET_LENGTH_MISMATCH"
    INVALID_TARGET_TYPE = "INVALID_TARGET_TYPE"
    NON_FINITE_TARGET = "NON_FINITE_TARGET"
    NON_BINARY_TARGET = "NON_BINARY_TARGET"
    SINGLE_CLASS_TARGET = "SINGLE_CLASS_TARGET"
    NON_FINITE_FEATURE = "NON_FINITE_FEATURE"
    MISSING_TARGET = "MISSING_TARGET"
    TARGET_LEAKAGE = "TARGET_LEAKAGE"
    DATASET_ROW_LIMIT = "DATASET_ROW_LIMIT"
    DATASET_COLUMN_LIMIT = "DATASET_COLUMN_LIMIT"
    DATASET_MEMORY_LIMIT = "DATASET_MEMORY_LIMIT"


@dataclass(frozen=True)
class InputValidationIssue(SerializableContract):
    """One stable, strict-JSON-safe input validation issue."""

    code: InputValidationCode | str
    field: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    phase: str = INPUT_VALIDATION_PHASE

    def __post_init__(self) -> None:
        code = coerce_enum(self.code, InputValidationCode, "input validation code")
        field_name = str(self.field).strip()
        message = str(self.message).strip()
        if not field_name:
            raise ValueError("field must not be empty.")
        if not message:
            raise ValueError("message must not be empty.")
        if self.phase != INPUT_VALIDATION_PHASE:
            raise ValueError(f"phase must be {INPUT_VALIDATION_PHASE!r}.")
        details = copy.deepcopy(self.details)
        if not isinstance(details, dict):
            raise TypeError("details must be a mapping.")
        try:
            json.dumps(details, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise TypeError("details must be strict-JSON-serializable.") from exc
        object.__setattr__(self, "code", code)
        object.__setattr__(self, "field", field_name)
        object.__setattr__(self, "message", message)
        object.__setattr__(self, "details", details)


class InputValidationError(ValueError):
    """Public fail-fast exception for one structured input issue."""

    def __init__(self, issue: InputValidationIssue) -> None:
        if not isinstance(issue, InputValidationIssue):
            raise TypeError("issue must be an InputValidationIssue.")
        self.issue = issue
        super().__init__(issue.message)

    def to_dict(self) -> dict[str, Any]:
        return self.issue.to_dict()


def _raise(
    code: InputValidationCode,
    field_name: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
) -> None:
    raise InputValidationError(
        InputValidationIssue(
            code=code,
            field=field_name,
            message=message,
            details=details or {},
        )
    )


def _frame_memory_bytes(frame: pd.DataFrame) -> int:
    """Deep DataFrame memory, including object-dtype payloads."""
    return int(frame.memory_usage(deep=True).sum())


def _target_memory_bytes(labels: Any) -> int:
    array = np.asarray(labels)
    return int(array.nbytes)


def _enforce_dataset_limits(
    *,
    rows: int,
    columns: int,
    memory_bytes: int,
    limits: Any,
    field_name: str,
) -> None:
    """Apply Day 24 dataset ceilings in stable row, column, memory order.

    ``limits`` is any object exposing ``max_dataset_rows``,
    ``max_feature_columns``, and ``max_dataset_bytes`` — in canonical runs the
    validated ``BudgetPolicy``. ``None`` disables the ceilings so legacy
    callers keep their exact behavior.
    """
    if limits is None:
        return
    max_rows = int(limits.max_dataset_rows)
    max_columns = int(limits.max_feature_columns)
    max_bytes = int(limits.max_dataset_bytes)
    if rows > max_rows:
        _raise(
            InputValidationCode.DATASET_ROW_LIMIT,
            field_name,
            f"{field_name} exceeds the configured dataset row ceiling.",
            details={"observed_rows": int(rows), "max_dataset_rows": max_rows},
        )
    if columns > max_columns:
        _raise(
            InputValidationCode.DATASET_COLUMN_LIMIT,
            field_name,
            f"{field_name} exceeds the configured feature column ceiling.",
            details={
                "observed_columns": int(columns),
                "max_feature_columns": max_columns,
            },
        )
    if memory_bytes > max_bytes:
        _raise(
            InputValidationCode.DATASET_MEMORY_LIMIT,
            field_name,
            f"{field_name} exceeds the configured dataset memory ceiling.",
            details={
                "observed_bytes": int(memory_bytes),
                "max_dataset_bytes": max_bytes,
            },
        )


def is_target_feature_name(feature_name: str, target_column: str) -> bool:
    """Recognize exact and target-prefixed raw or transformed feature names."""
    unprefixed = str(feature_name).split("__", maxsplit=1)[-1]
    return unprefixed == target_column or unprefixed.startswith(f"{target_column}_")


def _validate_targets(
    targets: list[tuple[str, Any, int | None]],
) -> list[np.ndarray]:
    """Validate one or more targets stage-by-stage in deterministic order."""
    arrays = [
        (
            name,
            np.asarray(labels),
            expected,
            getattr(labels, "dtype", np.asarray(labels).dtype),
        )
        for name, labels, expected in targets
    ]
    for field_name, array, _expected_length, _dtype in arrays:
        if array.ndim != 1:
            _raise(
                InputValidationCode.INVALID_TARGET_SHAPE,
                field_name,
                f"{field_name} must be one-dimensional.",
                details={"observed_dimensions": int(array.ndim)},
            )
    for field_name, array, expected_length, _dtype in arrays:
        if expected_length is not None and len(array) != expected_length:
            _raise(
                InputValidationCode.TARGET_LENGTH_MISMATCH,
                field_name,
                f"{field_name} length must match its feature frame.",
                details={
                    "expected_length": int(expected_length),
                    "observed_length": int(len(array)),
                },
            )
    for field_name, array, _expected_length, dtype in arrays:
        if is_bool_dtype(dtype) or not is_numeric_dtype(dtype):
            _raise(
                InputValidationCode.INVALID_TARGET_TYPE,
                field_name,
                f"{field_name} must contain numeric, non-boolean binary labels.",
                details={"observed_dtype": str(dtype)},
            )
    for field_name, array, _expected_length, _dtype in arrays:
        if pd.isna(array).any():
            _raise(
                InputValidationCode.NON_FINITE_TARGET,
                field_name,
                f"{field_name} must contain only finite values.",
            )
    numeric_arrays = [
        (field_name, array.astype(float, copy=False))
        for field_name, array, _expected_length, _dtype in arrays
    ]
    for field_name, numeric in numeric_arrays:
        if not np.isfinite(numeric).all():
            _raise(
                InputValidationCode.NON_FINITE_TARGET,
                field_name,
                f"{field_name} must contain only finite values.",
            )
    classes_by_field = [
        (field_name, np.unique(numeric))
        for field_name, numeric in numeric_arrays
    ]
    for field_name, classes in classes_by_field:
        if not set(classes.tolist()).issubset({0.0, 1.0}):
            _raise(
                InputValidationCode.NON_BINARY_TARGET,
                field_name,
                f"{field_name} must contain only binary values 0 and 1.",
                details={"observed_values": [float(value) for value in classes]},
            )
    for field_name, classes in classes_by_field:
        if set(classes.tolist()) != {0.0, 1.0}:
            _raise(
                InputValidationCode.SINGLE_CLASS_TARGET,
                field_name,
                f"{field_name} must contain both binary classes 0 and 1.",
                details={"observed_values": [int(value) for value in classes]},
            )
    return [array for _name, array, _expected, _dtype in arrays]


def validate_raw_dataset(
    dataset: Any, target_column: str, *, limits: Any = None
) -> pd.Series:
    """Validate the raw target boundary before deterministic splitting."""
    if not isinstance(dataset, pd.DataFrame):
        _raise(
            InputValidationCode.INVALID_FEATURE_FRAME,
            "dataset",
            "dataset must be a pandas DataFrame.",
        )
    if target_column not in dataset.columns:
        _raise(
            InputValidationCode.MISSING_TARGET,
            f"dataset.{target_column}",
            f"dataset must contain target column {target_column!r}.",
        )
    _enforce_dataset_limits(
        rows=int(dataset.shape[0]),
        columns=int(dataset.shape[1]) - 1,
        memory_bytes=_frame_memory_bytes(dataset),
        limits=limits,
        field_name="dataset",
    )
    target = dataset[target_column]
    _validate_targets([(f"dataset.{target_column}", target, None)])
    return target


def validate_prepared_split(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    *,
    dataset_source: Any,
    target_column: str,
    limits: Any = None,
) -> str:
    """Validate a caller-owned split in deterministic fail-fast order."""
    if not isinstance(dataset_source, str) or not dataset_source.strip():
        _raise(
            InputValidationCode.INVALID_DATASET_SOURCE,
            "dataset_source",
            "dataset_source must be a nonempty string.",
        )
    source = dataset_source.strip()
    try:
        json.dumps(source, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(
            InputValidationIssue(
                code=InputValidationCode.INVALID_DATASET_SOURCE,
                field="dataset_source",
                message="dataset_source must be strict-JSON-serializable.",
            )
        ) from exc

    frames = (("X_train", X_train), ("X_val", X_val))
    for name, frame in frames:
        if not isinstance(frame, pd.DataFrame):
            _raise(
                InputValidationCode.INVALID_FEATURE_FRAME,
                name,
                f"{name} must be a pandas DataFrame.",
            )
    for name, frame in frames:
        if frame.shape[0] == 0 or frame.shape[1] == 0:
            _raise(
                InputValidationCode.EMPTY_FEATURE_FRAME,
                name,
                f"{name} must contain at least one row and one feature column.",
                details={
                    "rows": int(frame.shape[0]),
                    "columns": int(frame.shape[1]),
                },
            )
    _enforce_dataset_limits(
        rows=int(X_train.shape[0]) + int(X_val.shape[0]),
        columns=int(X_train.shape[1]),
        memory_bytes=(
            _frame_memory_bytes(X_train)
            + _frame_memory_bytes(X_val)
            + _target_memory_bytes(y_train)
            + _target_memory_bytes(y_val)
        ),
        limits=limits,
        field_name="dataset",
    )
    for name, frame in frames:
        for index, column in enumerate(frame.columns):
            if not isinstance(column, str) or not column.strip():
                _raise(
                    InputValidationCode.INVALID_FEATURE_COLUMN,
                    f"{name}.columns[{index}]",
                    f"{name} column names must be nonempty strings.",
                )
    for name, frame in frames:
        if not frame.columns.is_unique:
            duplicates = [
                str(column)
                for column in frame.columns[frame.columns.duplicated()].unique()
            ]
            _raise(
                InputValidationCode.DUPLICATE_FEATURE_COLUMNS,
                f"{name}.columns",
                f"{name} feature columns must be unique.",
                details={"duplicate_columns": duplicates},
            )
    train_columns = list(X_train.columns)
    validation_columns = list(X_val.columns)
    if train_columns != validation_columns:
        _raise(
            InputValidationCode.FEATURE_SCHEMA_MISMATCH,
            "X_val.columns",
            "X_train and X_val must have identical feature columns and order.",
            details={
                "train_columns": train_columns,
                "validation_columns": validation_columns,
            },
        )
    for name, frame in frames:
        leaking = [
            column
            for column in frame.columns
            if is_target_feature_name(column, target_column)
        ]
        if leaking:
            _raise(
                InputValidationCode.TARGET_LEAKAGE,
                f"{name}.{leaking[0]}",
                f"{name} contains a target-derived feature.",
                details={"columns": leaking},
            )

    _validate_targets(
        [
            ("y_train", y_train, len(X_train)),
            ("y_val", y_val, len(X_val)),
        ]
    )

    for name, frame in frames:
        for column in frame.select_dtypes(include=np.number).columns:
            values = frame[column].to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(values).any():
                _raise(
                    InputValidationCode.NON_FINITE_FEATURE,
                    f"{name}.{column}",
                    f"{name} numeric feature {column!r} contains infinity.",
                    details={
                        "positive_infinity_count": int(np.isposinf(values).sum()),
                        "negative_infinity_count": int(np.isneginf(values).sum()),
                    },
                )
    return source
