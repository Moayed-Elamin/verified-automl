"""Day 21B deterministic input-validation boundary tests."""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts.run_approval_supervisor import (
    create_approval_supervisor_session_from_split,
)
from scripts.run_day13_integration import (
    TARGET_COLUMN,
    _create_synthetic_dataset,
    _split_synthetic_dataset,
)
from src.orchestration.input_validation import (
    InputValidationCode,
    InputValidationError,
    InputValidationIssue,
    validate_prepared_split,
)


def _split():
    return _split_synthetic_dataset(_create_synthetic_dataset())


def _assert_issue(call, code, field):
    with pytest.raises(InputValidationError) as caught:
        call()
    assert caught.value.issue.code is code
    assert caught.value.issue.field == field
    assert caught.value.to_dict() == caught.value.issue.to_dict()
    json.dumps(caught.value.to_dict(), allow_nan=False)
    return caught.value.issue


def _validate(X_train, y_train, X_val, y_val, *, source="day21b:test"):
    return validate_prepared_split(
        X_train,
        y_train,
        X_val,
        y_val,
        dataset_source=source,
        target_column=TARGET_COLUMN,
    )


def test_issue_is_typed_immutable_and_strict_json_safe() -> None:
    issue = InputValidationIssue(
        code="NON_FINITE_FEATURE",
        field="X_train.numeric_1",
        message="unsafe numeric value",
        details={"count": 1},
    )
    assert issue.code is InputValidationCode.NON_FINITE_FEATURE
    assert issue.phase == "input_validation"
    assert json.loads(json.dumps(issue.to_dict(), allow_nan=False)) == issue.to_dict()
    with pytest.raises(TypeError, match="strict-JSON"):
        InputValidationIssue(
            code=InputValidationCode.NON_FINITE_FEATURE,
            field="X_train.numeric_1",
            message="unsafe",
            details={"value": np.inf},
        )


def test_raw_dataset_validation_order_and_structured_errors() -> None:
    _assert_issue(
        lambda: _split_synthetic_dataset([]),
        InputValidationCode.INVALID_FEATURE_FRAME,
        "dataset",
    )
    missing = _create_synthetic_dataset().drop(columns=[TARGET_COLUMN])
    _assert_issue(
        lambda: _split_synthetic_dataset(missing),
        InputValidationCode.MISSING_TARGET,
        "dataset.target",
    )
    malformed = _create_synthetic_dataset()
    malformed[TARGET_COLUMN] = malformed[TARGET_COLUMN].astype(object)
    malformed.loc[0, TARGET_COLUMN] = "unknown"
    _assert_issue(
        lambda: _split_synthetic_dataset(malformed),
        InputValidationCode.INVALID_TARGET_TYPE,
        "dataset.target",
    )
    boolean = _create_synthetic_dataset()
    boolean[TARGET_COLUMN] = boolean[TARGET_COLUMN].astype(bool)
    _assert_issue(
        lambda: _split_synthetic_dataset(boolean),
        InputValidationCode.INVALID_TARGET_TYPE,
        "dataset.target",
    )
    non_finite = _create_synthetic_dataset()
    non_finite[TARGET_COLUMN] = non_finite[TARGET_COLUMN].astype(float)
    non_finite.loc[0, TARGET_COLUMN] = np.nan
    _assert_issue(
        lambda: _split_synthetic_dataset(non_finite),
        InputValidationCode.NON_FINITE_TARGET,
        "dataset.target",
    )
    non_binary = _create_synthetic_dataset()
    non_binary.loc[0, TARGET_COLUMN] = 2
    _assert_issue(
        lambda: _split_synthetic_dataset(non_binary),
        InputValidationCode.NON_BINARY_TARGET,
        "dataset.target",
    )
    single = _create_synthetic_dataset()
    single[TARGET_COLUMN] = 0
    _assert_issue(
        lambda: _split_synthetic_dataset(single),
        InputValidationCode.SINGLE_CLASS_TARGET,
        "dataset.target",
    )


@pytest.mark.parametrize("source", [None, "", "   ", 42])
def test_dataset_source_is_a_nonempty_real_string(source) -> None:
    split = _split()
    _assert_issue(
        lambda: _validate(*split, source=source),
        InputValidationCode.INVALID_DATASET_SOURCE,
        "dataset_source",
    )


def test_feature_frame_validation_order() -> None:
    X_train, y_train, X_val, y_val = _split()
    _assert_issue(
        lambda: _validate([], y_train, X_val, y_val),
        InputValidationCode.INVALID_FEATURE_FRAME,
        "X_train",
    )
    _assert_issue(
        lambda: _validate(X_train.iloc[0:0], y_train[0:0], X_val, y_val),
        InputValidationCode.EMPTY_FEATURE_FRAME,
        "X_train",
    )
    invalid_name = X_train.copy()
    invalid_name.columns = [None, *list(invalid_name.columns[1:])]
    _assert_issue(
        lambda: _validate(invalid_name, y_train, X_val, y_val),
        InputValidationCode.INVALID_FEATURE_COLUMN,
        "X_train.columns[0]",
    )
    duplicates = X_train.copy()
    duplicate_names = list(duplicates.columns)
    duplicate_names[1] = duplicate_names[0]
    duplicates.columns = duplicate_names
    _assert_issue(
        lambda: _validate(duplicates, y_train, X_val, y_val),
        InputValidationCode.DUPLICATE_FEATURE_COLUMNS,
        "X_train.columns",
    )
    reordered = X_val[list(reversed(X_val.columns))]
    _assert_issue(
        lambda: _validate(X_train, y_train, reordered, y_val),
        InputValidationCode.FEATURE_SCHEMA_MISMATCH,
        "X_val.columns",
    )


@pytest.mark.parametrize(
    "column_name",
    ["target", "target_proxy", "target_encoded", "numeric__target_proxy"],
)
def test_target_derived_features_are_rejected(column_name) -> None:
    X_train, y_train, X_val, y_val = _split()
    X_train[column_name] = y_train
    X_val[column_name] = y_val
    _assert_issue(
        lambda: _validate(X_train, y_train, X_val, y_val),
        InputValidationCode.TARGET_LEAKAGE,
        f"X_train.{column_name}",
    )


def test_target_validation_is_stage_ordered_and_split_specific() -> None:
    X_train, y_train, X_val, y_val = _split()
    _assert_issue(
        lambda: _validate(X_train, y_train, X_val, y_val.reshape(-1, 1)),
        InputValidationCode.INVALID_TARGET_SHAPE,
        "y_val",
    )
    _assert_issue(
        lambda: _validate(X_train, y_train, X_val, y_val[:-1]),
        InputValidationCode.TARGET_LENGTH_MISMATCH,
        "y_val",
    )
    _assert_issue(
        lambda: _validate(X_train, y_train.astype(str), X_val, y_val),
        InputValidationCode.INVALID_TARGET_TYPE,
        "y_train",
    )
    _assert_issue(
        lambda: _validate(X_train, y_train, X_val, y_val.astype(bool)),
        InputValidationCode.INVALID_TARGET_TYPE,
        "y_val",
    )
    bad_train = y_train.astype(float)
    bad_train[0] = np.inf
    _assert_issue(
        lambda: _validate(X_train, bad_train, X_val, y_val),
        InputValidationCode.NON_FINITE_TARGET,
        "y_train",
    )
    bad_val = y_val.copy()
    bad_val[0] = 2
    _assert_issue(
        lambda: _validate(X_train, y_train, X_val, bad_val),
        InputValidationCode.NON_BINARY_TARGET,
        "y_val",
    )
    _assert_issue(
        lambda: _validate(X_train, np.zeros_like(y_train), X_val, y_val),
        InputValidationCode.SINGLE_CLASS_TARGET,
        "y_train",
    )
    _assert_issue(
        lambda: _validate(X_train, y_train, X_val, np.ones_like(y_val)),
        InputValidationCode.SINGLE_CLASS_TARGET,
        "y_val",
    )


@pytest.mark.parametrize(
    ("frame_name", "value"),
    [
        ("X_train", np.inf),
        ("X_train", -np.inf),
        ("X_val", np.inf),
        ("X_val", -np.inf),
    ],
)
def test_infinite_numeric_features_are_rejected(frame_name, value) -> None:
    X_train, y_train, X_val, y_val = _split()
    frame = X_train if frame_name == "X_train" else X_val
    frame.loc[frame.index[0], "numeric_1"] = value
    _assert_issue(
        lambda: _validate(X_train, y_train, X_val, y_val),
        InputValidationCode.NON_FINITE_FEATURE,
        f"{frame_name}.numeric_1",
    )


def test_nan_and_mixed_string_features_remain_supported_without_mutation() -> None:
    X_train, y_train, X_val, y_val = _split()
    X_train.loc[X_train.index[0], "numeric_1"] = np.nan
    X_train["numeric_2"] = X_train["numeric_2"].astype(object)
    X_train.loc[X_train.index[1], "numeric_2"] = "not-a-number"
    X_val["numeric_2"] = X_val["numeric_2"].astype(object)
    before = (
        X_train.copy(deep=True),
        y_train.copy(),
        X_val.copy(deep=True),
        y_val.copy(),
    )

    assert _validate(X_train, y_train, X_val, y_val) == "day21b:test"

    pd.testing.assert_frame_equal(X_train, before[0])
    np.testing.assert_array_equal(y_train, before[1])
    pd.testing.assert_frame_equal(X_val, before[2])
    np.testing.assert_array_equal(y_val, before[3])


def test_preflight_rejection_builds_no_graph_and_writes_no_artifacts(tmp_path) -> None:
    X_train, y_train, X_val, y_val = _split()
    X_train["target_proxy"] = y_train
    X_val["target_proxy"] = y_val
    artifact_root = tmp_path / "artifacts"
    with patch(
        "scripts.run_approval_supervisor.build_approval_supervisor_graph"
    ) as builder:
        _assert_issue(
            lambda: create_approval_supervisor_session_from_split(
                X_train,
                y_train,
                X_val,
                y_val,
                artifact_root=artifact_root,
                run_id="day21b-preflight",
                time_budget_seconds=1,
            ),
            InputValidationCode.TARGET_LEAKAGE,
            "X_train.target_proxy",
        )
    builder.assert_not_called()
    assert not artifact_root.exists()
