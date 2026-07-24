"""Dataset ceiling tests for the extended input-validation authority."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.budget.contracts import BudgetPolicy
from src.orchestration.input_validation import (
    InputValidationCode,
    InputValidationError,
    validate_prepared_split,
    validate_raw_dataset,
)


def _split(rows: int = 8, columns: int = 2):
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        rng.normal(size=(rows, columns)),
        columns=[f"f{i}" for i in range(columns)],
    )
    y = pd.Series(([0, 1] * ((rows // 2) + 1))[:rows], name="churned")
    half = rows // 2
    return X.iloc[:half], y.iloc[:half], X.iloc[half:], y.iloc[half:]


def _validate(limits, rows: int = 8, columns: int = 2) -> str:
    X_train, y_train, X_val, y_val = _split(rows, columns)
    return validate_prepared_split(
        X_train,
        y_train,
        X_val,
        y_val,
        dataset_source="test",
        target_column="churned",
        limits=limits,
    )


def test_no_limits_preserves_legacy_behavior() -> None:
    assert _validate(None) == "test"


def test_default_policy_accepts_a_small_split() -> None:
    assert _validate(BudgetPolicy()) == "test"


def test_row_ceiling_counts_train_plus_validation() -> None:
    policy = BudgetPolicy(max_dataset_rows=7)
    with pytest.raises(InputValidationError) as excinfo:
        _validate(policy, rows=8)
    issue = excinfo.value.issue
    assert issue.code is InputValidationCode.DATASET_ROW_LIMIT
    assert issue.details == {"observed_rows": 8, "max_dataset_rows": 7}


def test_column_ceiling_counts_feature_columns() -> None:
    policy = BudgetPolicy(max_feature_columns=2)
    with pytest.raises(InputValidationError) as excinfo:
        _validate(policy, columns=3)
    issue = excinfo.value.issue
    assert issue.code is InputValidationCode.DATASET_COLUMN_LIMIT
    assert issue.details == {"observed_columns": 3, "max_feature_columns": 2}


def test_memory_ceiling_uses_deep_bytes() -> None:
    policy = BudgetPolicy(max_dataset_bytes=1)
    with pytest.raises(InputValidationError) as excinfo:
        _validate(policy)
    issue = excinfo.value.issue
    assert issue.code is InputValidationCode.DATASET_MEMORY_LIMIT
    assert issue.details["max_dataset_bytes"] == 1
    assert issue.details["observed_bytes"] > 1


def test_precedence_is_rows_then_columns_then_memory() -> None:
    policy = BudgetPolicy(max_dataset_rows=1, max_feature_columns=1, max_dataset_bytes=1)
    with pytest.raises(InputValidationError) as excinfo:
        _validate(policy, rows=8, columns=3)
    assert excinfo.value.issue.code is InputValidationCode.DATASET_ROW_LIMIT


def test_caller_frames_are_not_mutated() -> None:
    X_train, y_train, X_val, y_val = _split()
    before = X_train.copy(deep=True)
    validate_prepared_split(
        X_train,
        y_train,
        X_val,
        y_val,
        dataset_source="test",
        target_column="churned",
        limits=BudgetPolicy(),
    )
    pd.testing.assert_frame_equal(X_train, before)


def test_raw_dataset_ceilings_exclude_the_target_column() -> None:
    frame = pd.DataFrame(
        {
            "f0": np.arange(6, dtype=float),
            "f1": np.arange(6, dtype=float),
            "churned": [0, 1, 0, 1, 0, 1],
        }
    )
    # Two feature columns exactly at the ceiling passes.
    validate_raw_dataset(frame, "churned", limits=BudgetPolicy(max_feature_columns=2))
    with pytest.raises(InputValidationError) as excinfo:
        validate_raw_dataset(
            frame, "churned", limits=BudgetPolicy(max_feature_columns=1)
        )
    assert excinfo.value.issue.code is InputValidationCode.DATASET_COLUMN_LIMIT


def test_raw_dataset_row_and_memory_ceilings() -> None:
    frame = pd.DataFrame(
        {"f0": np.arange(6, dtype=float), "churned": [0, 1, 0, 1, 0, 1]}
    )
    with pytest.raises(InputValidationError) as rows_exc:
        validate_raw_dataset(frame, "churned", limits=BudgetPolicy(max_dataset_rows=5))
    assert rows_exc.value.issue.code is InputValidationCode.DATASET_ROW_LIMIT

    with pytest.raises(InputValidationError) as memory_exc:
        validate_raw_dataset(frame, "churned", limits=BudgetPolicy(max_dataset_bytes=1))
    assert memory_exc.value.issue.code is InputValidationCode.DATASET_MEMORY_LIMIT
