"""Pre-agent FLAML baseline on a random stratified split.

Establishes the reference number the agentic pipeline is measured against.
The dataset path is supplied by the caller so this script carries no
machine-specific assumptions.
"""

import argparse
import time

import pandas as pd
from flaml import AutoML
from sklearn.model_selection import train_test_split

DEFAULT_TARGET = "is_churn"
DEFAULT_DROP_COLUMNS = ["msno", "split_time"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to the input parquet file.")
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--drop", nargs="*", default=DEFAULT_DROP_COLUMNS)
    parser.add_argument("--time-budget", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    df = pd.read_parquet(args.data)

    y = df[args.target]
    X = df.drop(columns=[*args.drop, args.target])

    for col in X.select_dtypes(include=["object", "string"]).columns:
        X[col] = X[col].astype("category")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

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

    print(f"Best model type: {automl.best_estimator}")
    print(f"Validation ROC AUC: {1 - automl.best_loss:.4f}")
    print(f"Total wall-clock time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
