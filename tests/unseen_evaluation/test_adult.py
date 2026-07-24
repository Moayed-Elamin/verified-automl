from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.budget.contracts import BudgetPolicy
from src.unseen_evaluation import adult


def test_adapt_adult_target_accepts_exact_and_dotted_labels():
    values, mapping = adult.adapt_adult_target(
        pd.Series(["<=50K", ">50K", "<=50K.", ">50K."])
    )

    assert values.dtype == np.int64
    assert values.tolist() == [0, 1, 0, 1]
    assert mapping == {"<=50K": 0, "<=50K.": 0, ">50K": 1, ">50K.": 1}


@pytest.mark.parametrize(
    "target, message",
    [
        (pd.Series(["<=50K", "unknown"]), "unsupported"),
        (pd.Series(["<=50K", None]), "missing"),
    ],
)
def test_adapt_adult_target_rejects_unknown_and_null(target, message):
    with pytest.raises(ValueError, match=message):
        adult.adapt_adult_target(target)


def test_fetch_preserves_feature_nulls_and_literal_question_values(monkeypatch):
    frame = pd.DataFrame(
        {"numeric": [1, 2, 3, 4], "category": ["?", None, "x", "y"]}
    )
    target = pd.Series(["<=50K", ">50K", "<=50K", ">50K"], name="class")
    bunch = SimpleNamespace(
        data=frame,
        target=target,
        details={"name": "adult", "version": "2"},
    )
    monkeypatch.setattr(adult, "fetch_openml", lambda **kwargs: bunch)

    features, mapped, evidence, mapping = adult.fetch_adult_income()

    pd.testing.assert_frame_equal(features, frame)
    assert mapped.tolist() == [0, 1, 0, 1]
    assert evidence["feature_missing_count"] == 1
    assert evidence["literal_question_count"] == 1
    assert evidence["missing_representation"] == "literal_question_category"
    assert evidence["feature_shape"] == [4, 2]
    assert mapping == {"<=50K": 0, ">50K": 1}


def test_split_and_fingerprint_are_deterministic_and_preserve_inputs():
    features = pd.DataFrame(
        {
            "numeric": np.arange(40),
            "category": pd.Series(["a", "b"] * 20, dtype="category"),
        }
    )
    target = np.array([0, 1] * 20, dtype=np.int64)
    before = features.copy(deep=True)

    first = adult.prepare_adult_split(features, target, policy=BudgetPolicy())
    second = adult.prepare_adult_split(features, target, policy=BudgetPolicy())

    assert adult.split_fingerprint(*first) == adult.split_fingerprint(*second)
    assert first[0].shape == (30, 2)
    assert first[2].shape == (10, 2)
    assert np.bincount(first[1]).tolist() == [15, 15]
    assert np.bincount(first[3]).tolist() == [5, 5]
    pd.testing.assert_frame_equal(features, before)
