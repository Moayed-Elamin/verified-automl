"""Profile-driven preprocessing pipeline.

Builds a fixed sklearn preprocessing pipeline whose column-routing decisions are
derived from the deterministic EDA profile (``src.eda.profile.profile_dataframe``)
rather than hardcoded column names. Every learned statistic (imputation medians,
scaler means/stds, one-hot categories, category frequencies) is fitted inside the
returned estimator, so it can only ever see training data.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

RANDOM_STATE = 42

# A column with at most this many distinct values is treated as categorical,
# even when it is stored as a numeric dtype (e.g. city/registered_via as float64).
MAX_ONEHOT_CARDINALITY = 25

# Right-skew heuristic: a non-negative column whose max exceeds this multiple of
# its mean is log1p-compressed before scaling.
SKEW_MAX_OVER_MEAN_RATIO = 100.0

STRING_DTYPES = ("str", "object", "string")

CATEGORICAL_FILL_VALUE = "Unknown"
NUMERIC_CATEGORY_FILL_VALUE = -1


def _to_dataframe(X: Any) -> pd.DataFrame:
    """Return ``X`` as a DataFrame without copying when it already is one.

    Transformers nested inside a ColumnTransformer may receive either a DataFrame
    or a bare ndarray depending on the upstream step, so column handling is done
    positionally against this normalized view.
    """
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(np.asarray(X))


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode each category as its relative frequency in the training fold.

    Frequencies are learned in :meth:`fit` only. Categories unseen during fit are
    encoded as 0.0, which is the correct extrapolation of "never observed in
    training". Columns are keyed positionally so the encoder behaves identically
    whether it receives a DataFrame or an ndarray from an upstream pipeline step.
    """

    def fit(self, X: Any, y: Any = None) -> "FrequencyEncoder":
        """Learn the per-column category -> training-frequency maps."""
        X_df = _to_dataframe(X)
        self.n_features_in_ = X_df.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.frequency_maps_: list[dict[str, float]] = [
            X_df.iloc[:, pos].astype(str).value_counts(normalize=True).to_dict()
            for pos in range(self.n_features_in_)
        ]
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Map each category to its training frequency (unseen -> 0.0)."""
        check_is_fitted(self, "frequency_maps_")
        X_df = _to_dataframe(X)
        if X_df.shape[1] != self.n_features_in_:
            raise ValueError(
                f"FrequencyEncoder was fitted on {self.n_features_in_} columns, "
                f"got {X_df.shape[1]}."
            )
        out = np.zeros((X_df.shape[0], self.n_features_in_), dtype=np.float64)
        for pos in range(self.n_features_in_):
            mapped = X_df.iloc[:, pos].astype(str).map(self.frequency_maps_[pos])
            out[:, pos] = mapped.fillna(0.0).to_numpy(dtype=np.float64)
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return one output name per input column, suffixed with ``_freq``."""
        check_is_fitted(self, "frequency_maps_")
        if input_features is not None:
            names = np.asarray(input_features, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            names = self.feature_names_in_
        else:
            names = np.asarray(
                [f"x{i}" for i in range(self.n_features_in_)], dtype=object
            )
        return np.asarray([f"{name}_freq" for name in names], dtype=object)


def _is_string_dtype(dtype: str) -> bool:
    """Return True when the profile dtype string denotes a text column."""
    return dtype in STRING_DTYPES


def _is_right_skewed(stats: dict[str, Any] | None) -> bool:
    """Return True when profile stats show a non-negative, heavily right-skewed column.

    Requires a non-negative minimum (so ``log1p`` is defined across the range) and
    a mean strictly above zero (so the max/mean ratio is meaningful).
    """
    if not stats:
        return False
    col_min, col_max, col_mean = stats.get("min"), stats.get("max"), stats.get("mean")
    if col_min is None or col_max is None or col_mean is None:
        return False
    if col_min < 0 or col_mean <= 0:
        return False
    return col_max > SKEW_MAX_OVER_MEAN_RATIO * col_mean


def _classify_columns(
    profile: dict[str, Any], target_col: str
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Assign every profiled column a treatment, recording the facts behind it.

    Precedence is drop -> categorical -> high-cardinality categorical -> numeric.
    """
    id_columns = set(profile.get("likely_id_columns", []))
    datetime_columns = set(profile.get("temporal_facts", {}).get("datetime_columns", {}))
    numeric_stats = profile.get("numeric_stats", {})

    decisions: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[str]] = {
        "drop": [],
        "categorical": [],
        "high_cardinality_categorical": [],
        "numeric": [],
        "numeric_log1p": [],
    }

    for col, facts in profile["columns"].items():
        dtype = facts["dtype"]
        n_unique = facts["n_unique"]
        is_string = _is_string_dtype(dtype)
        base_facts = {
            "dtype": dtype,
            "n_unique": n_unique,
            "missing_pct": facts["missing_pct"],
        }

        if col == target_col:
            decisions[col] = {
                "treatment": "drop",
                "reason": "target column",
                "profile_facts": base_facts,
            }
            groups["drop"].append(col)
        elif col in id_columns:
            decisions[col] = {
                "treatment": "drop",
                "reason": "listed in profile['likely_id_columns']",
                "profile_facts": {**base_facts, "likely_id_column": True},
            }
            groups["drop"].append(col)
        elif col in datetime_columns:
            decisions[col] = {
                "treatment": "drop",
                "reason": (
                    "datetime column; temporal handling belongs to the train/test "
                    "split, never to features"
                ),
                "profile_facts": {
                    **base_facts,
                    "temporal_facts": profile["temporal_facts"]["datetime_columns"][col],
                },
            }
            groups["drop"].append(col)
        elif n_unique <= MAX_ONEHOT_CARDINALITY:
            decisions[col] = {
                "treatment": "categorical",
                "reason": (
                    f"n_unique ({n_unique}) <= {MAX_ONEHOT_CARDINALITY}; "
                    f"{'string dtype' if is_string else 'low-cardinality numeric dtype'}"
                ),
                "profile_facts": {**base_facts, "stored_as_numeric": not is_string},
                "impute_value": (
                    CATEGORICAL_FILL_VALUE if is_string else NUMERIC_CATEGORY_FILL_VALUE
                ),
            }
            groups["categorical"].append(col)
        elif is_string:
            decisions[col] = {
                "treatment": "high_cardinality_categorical",
                "reason": (
                    f"string dtype with n_unique ({n_unique}) > "
                    f"{MAX_ONEHOT_CARDINALITY}"
                ),
                "profile_facts": base_facts,
                "impute_value": CATEGORICAL_FILL_VALUE,
            }
            groups["high_cardinality_categorical"].append(col)
        else:
            stats = numeric_stats.get(col)
            skewed = _is_right_skewed(stats)
            decisions[col] = {
                "treatment": "numeric_log1p" if skewed else "numeric",
                "reason": (
                    f"numeric dtype with n_unique ({n_unique}) > "
                    f"{MAX_ONEHOT_CARDINALITY}"
                    + (
                        f"; non-negative min and max > "
                        f"{SKEW_MAX_OVER_MEAN_RATIO:g} * mean -> log1p before scaling"
                        if skewed
                        else ""
                    )
                ),
                "profile_facts": {**base_facts, "numeric_stats": stats},
            }
            groups["numeric_log1p" if skewed else "numeric"].append(col)

    return decisions, groups


def _split_categorical_by_dtype(
    columns: list[str], decisions: dict[str, dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """Partition categorical columns into string-filled and sentinel-filled groups."""
    string_cols = [
        c for c in columns if decisions[c]["impute_value"] == CATEGORICAL_FILL_VALUE
    ]
    numeric_cols = [
        c for c in columns if decisions[c]["impute_value"] == NUMERIC_CATEGORY_FILL_VALUE
    ]
    return string_cols, numeric_cols


def build_preprocessing_pipeline(
    profile: dict[str, Any], target_col: str
) -> tuple[ColumnTransformer, dict[str, Any]]:
    """Build a preprocessing ColumnTransformer driven by an EDA profile.

    Column routing is decided from profile facts (dtype, cardinality, ID/datetime
    flags, numeric min/max/mean); all fitted statistics live inside the returned
    estimator so they are learned from training data only.

    Args:
        profile: Output of ``src.eda.profile.profile_dataframe``.
        target_col: Name of the target column, which is always dropped from features.

    Returns:
        A ``(transformer, decisions)`` tuple. ``decisions`` maps every profiled
        column to its assigned treatment, the reason, and the profile facts that
        drove it, plus a ``_summary`` entry with per-treatment column counts.
    """
    decisions, groups = _classify_columns(profile, target_col)

    string_cat_cols, numeric_cat_cols = _split_categorical_by_dtype(
        groups["categorical"], decisions
    )

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    # Low-cardinality text -> "Unknown" sentinel, then one-hot.
    if string_cat_cols:
        transformers.append(
            (
                "categorical_string",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant",
                                fill_value=CATEGORICAL_FILL_VALUE,
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                string_cat_cols,
            )
        )

    # Low-cardinality numerics (categoricals stored as float/int) -> -1 sentinel
    # category, then one-hot. The sentinel keeps "missing" as its own level.
    if numeric_cat_cols:
        transformers.append(
            (
                "categorical_numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant",
                                fill_value=NUMERIC_CATEGORY_FILL_VALUE,
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                numeric_cat_cols,
            )
        )

    # High-cardinality text -> "Unknown" sentinel, then train-fold frequency encoding.
    if groups["high_cardinality_categorical"]:
        transformers.append(
            (
                "high_cardinality_categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant",
                                fill_value=CATEGORICAL_FILL_VALUE,
                            ),
                        ),
                        ("frequency", FrequencyEncoder()),
                    ]
                ),
                groups["high_cardinality_categorical"],
            )
        )

    # Numeric -> median impute (+ missingness indicator), then standardize.
    if groups["numeric"]:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="median", add_indicator=True),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                groups["numeric"],
            )
        )

    # Right-skewed numeric -> log1p first, so the median/scale statistics are
    # learned on the compressed scale. log1p propagates NaN, so imputation still
    # sees (and flags) the original missing values.
    if groups["numeric_log1p"]:
        transformers.append(
            (
                "numeric_log1p",
                Pipeline(
                    [
                        (
                            "log1p",
                            FunctionTransformer(
                                np.log1p, feature_names_out="one-to-one"
                            ),
                        ),
                        (
                            "impute",
                            SimpleImputer(strategy="median", add_indicator=True),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                groups["numeric_log1p"],
            )
        )

    transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )

    decisions["_summary"] = {
        "target_col": target_col,
        "n_columns_profiled": len(profile["columns"]),
        "treatment_counts": {name: len(cols) for name, cols in groups.items()},
        "columns_by_treatment": groups,
        "random_state": RANDOM_STATE,
    }

    return transformer, decisions


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]

    df = pd.read_parquet(
        r"D:\SAIT\ML projects\Enterprise Customer Churn Prediction (KKBox)"
        r"\data\processed\processed_data_hist_v1.parquet"
    )

    with open(project_root / "profile_churn_sample.json") as f:
        profile = json.load(f)

    target_col = "is_churn"
    transformer, decisions = build_preprocessing_pipeline(profile, target_col)

    summary = decisions["_summary"]
    print("=== preprocessing decisions summary ===")
    print(f"target_col          : {summary['target_col']}")
    print(f"n_columns_profiled  : {summary['n_columns_profiled']}")
    print()
    for treatment, count in summary["treatment_counts"].items():
        print(f"  {treatment:<30} {count:>3} columns")
    print()
    for treatment, cols in summary["columns_by_treatment"].items():
        if cols:
            print(f"  {treatment}: {cols}")
    print()

    # Temporal split: oldest 80% train, newest 20% test. Rows with a missing
    # split_time sort last (pandas na_position='last') and so land in test.
    df_sorted = df.sort_values("split_time", kind="mergesort")
    split_idx = int(len(df_sorted) * 0.8)
    train_df = df_sorted.iloc[:split_idx]
    test_df = df_sorted.iloc[split_idx:]

    y_train = train_df[target_col]
    y_test = test_df[target_col]

    print("=== temporal split ===")
    print(f"train rows: {len(train_df):,}  split_time <= {train_df['split_time'].max()}")
    print(f"test  rows: {len(test_df):,}  split_time >= {test_df['split_time'].min()}")
    print()

    # Fit on train only; the ColumnTransformer selects its own columns and drops
    # the rest (remainder='drop'), including the target and datetime columns.
    transformer.fit(train_df, y_train)
    X_train = transformer.transform(train_df)
    X_test = transformer.transform(test_df)

    print("=== transformed shapes ===")
    print(f"X_train: {X_train.shape}")
    print(f"X_test : {X_test.shape}")
    print(f"y_train: {y_train.shape}  (positive rate {y_train.mean():.4f})")
    print(f"y_test : {y_test.shape}  (positive rate {y_test.mean():.4f})")
