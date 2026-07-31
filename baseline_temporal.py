"""Pre-agent FLAML baseline on a temporal split.

Same baseline as ``baseline.py`` but split oldest-first on a time column
instead of randomly, so the reported ROC AUC is not inflated by future
leakage. The dataset path is supplied by the caller so this script carries
no machine-specific assumptions.
"""

import argparse
import time

import pandas as pd
from flaml import AutoML
from sklearn.metrics import roc_auc_score

DEFAULT_TARGET = "is_churn"
DEFAULT_TIME_COLUMN = "split_time"
DEFAULT_DROP_COLUMNS = ["msno"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to the input parquet file.")
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--time-column", default=DEFAULT_TIME_COLUMN)
    parser.add_argument("--drop", nargs="*", default=DEFAULT_DROP_COLUMNS)
    parser.add_argument("--time-budget", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    df = pd.read_parquet(args.data)
    df = df.sort_values(args.time_column, ascending=True).reset_index(drop=True)

    split_idx = int(len(df) * 0.8)
    df_train = df.iloc[:split_idx]
    df_test = df.iloc[split_idx:]

    feature_drop = [*args.drop, args.target, args.time_column]

    y_train = df_train[args.target]
    X_train = df_train.drop(columns=feature_drop)

    y_test = df_test[args.target]
    X_test = df_test.drop(columns=feature_drop)

    for col in X_train.select_dtypes(include=["object", "string"]).columns:
        X_train[col] = X_train[col].astype("category")
        X_test[col] = X_test[col].astype("category")

    automl = AutoML()

    start = time.time()
    automl.fit(
        X_train=X_train,
        y_train=y_train,
        task="classification",
        metric="roc_auc",
        time_budget=args.time_budget,
    )
    elapsed = time.time() - start

    test_pred_proba = automl.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_pred_proba)

    print(f"Best model type: {automl.best_estimator}")
    print(f"Temporal test set ROC AUC: {test_auc:.4f}")
    print(f"Total wall-clock time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
