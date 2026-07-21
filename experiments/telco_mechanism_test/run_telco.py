"""Mechanism test: run the orchestration graph on raw Telco churn data.

This is an observation harness, not part of the system under test. It runs the
existing compiled graph end-to-end on the real IBM Telco Customer Churn dataset
and prints exactly what happened at every stage, so we can read how
``profile_dataframe`` and ``build_preprocessing_pipeline`` cope with the file's
known warts (the 100%-cardinality ``customerID`` and the text-typed
``TotalCharges`` with blank strings) with no help.

Only the target is touched: ``Churn`` is encoded Yes -> 1 / No -> 0, because the
Day 13 core requires labels to be exactly {0, 1}. Every feature column, including
``customerID`` and ``TotalCharges``, is passed completely raw.
"""

from __future__ import annotations

import os

# Set before any sklearn/FLAML import so it is inherited by joblib worker
# processes, whose warnings the main-thread warnings.catch_warnings() below
# cannot reach. This complements, not replaces, that context manager.
os.environ["PYTHONWARNINGS"] = "ignore"

import json
import sys
import traceback
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Ensure the repo root is importable when run from anywhere.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modeling.schemas import MetricName, SearchConfig  # noqa: E402
from src.orchestration.graph import build_graph  # noqa: E402
from src.orchestration.graph_state import GraphState  # noqa: E402
from src.orchestration.state import OrchestrationStage, OrchestrationState  # noqa: E402

RUN_ID = "telco-mechanism-test-01"
TARGET_COL = "Churn"
CSV_PATH = SCRIPT_DIR / "telco_churn.csv"
ARTIFACT_ROOT = SCRIPT_DIR / "artifacts"


def _print_header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _print_mapping(name: str, mapping: dict) -> None:
    """Print every key of a per-stage dict, not just the last."""
    print(f"\n{name}:")
    if not mapping:
        print("  (empty)")
        return
    for key, value in mapping.items():
        print(f"  [{key}]")
        if isinstance(value, dict):
            for inner_key, inner_value in value.items():
                print(f"    {inner_key}: {inner_value}")
        elif isinstance(value, list):
            for item in value:
                print(f"    - {item}")
        else:
            print(f"    {value}")


def main() -> None:
    _print_header("TELCO MECHANISM TEST — SETUP")

    # 1. Load the CSV completely unmodified (customerID / TotalCharges untouched).
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {CSV_PATH.name}: {df.shape[0]} rows x {df.shape[1]} columns")

    # 2. Encode the target only; features stay raw.
    y = (df[TARGET_COL] == "Yes").astype(int).to_numpy()
    X = df.drop(columns=[TARGET_COL])
    print(f"Target '{TARGET_COL}' encoded Yes->1/No->0; positive rate: {y.mean():.4f}")
    print(f"Feature columns kept raw ({X.shape[1]}): {list(X.columns)}")

    # 3. Stratified 80/20 split.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train = X_train.reset_index(drop=True)
    X_val = X_val.reset_index(drop=True)
    print(
        f"Split: train={X_train.shape[0]} rows (rate {y_train.mean():.4f}), "
        f"val={X_val.shape[0]} rows (rate {y_val.mean():.4f})"
    )

    # 4. Train-only profiling frame (leakage-safe, per run_day13_integration.py).
    raw_df = X_train.copy()
    raw_df[TARGET_COL] = y_train

    control = OrchestrationState(
        run_id=RUN_ID,
        current_stage=OrchestrationStage.PROFILE,
        retry_budget=1,
    )
    state = GraphState(
        control=control,
        raw_df=raw_df,
        target_col=TARGET_COL,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        artifact_root=str(ARTIFACT_ROOT),
        primary_metric=MetricName.ROC_AUC,
        minimum_improvement=0.0,
        search_config=SearchConfig(
            primary_metric=MetricName.ROC_AUC,
            time_budget_seconds=45,
            estimator_allowlist=["lrl1", "rf"],
            random_seed=42,
            run_id=RUN_ID,
        ),
    )
    print(
        f"State assembled: run_id={RUN_ID}, retry_budget={control.retry_budget}, "
        "search=45s over ['lrl1','rf']"
    )

    # 5. Build and run the real graph.
    _print_header("RUNNING GRAPH (real 45s search — this takes a moment)")
    graph = build_graph()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = graph.invoke(state)
    print("Graph run complete.")

    # 6. Full summary from the returned control record.
    final_control = result["control"]
    decision_result = result.get("decision_result")

    _print_header("OUTCOME")
    print(f"final_decision: {final_control.final_decision}")
    print(f"current_stage:  {final_control.current_stage}")
    print(f"retries_used:   {final_control.retries_used} / {final_control.retry_budget}")
    print(f"node_calls:     {result.get('node_calls')}")
    if decision_result is not None:
        print(f"decision.reason: {decision_result.reason}")

    _print_header("PER-STAGE ERROR_STATE (all stages)")
    _print_mapping("error_state", final_control.error_state)

    _print_header("PER-STAGE WARNINGS (all stages)")
    _print_mapping("warnings", final_control.warnings)

    _print_header("ARTIFACT_PATHS (stage -> attempt -> field -> path)")
    _print_mapping("artifact_paths", final_control.artifact_paths)

    _print_header("PREPROCESSING DECISIONS (treatment -> columns)")
    _print_mapping(
        "columns_by_treatment",
        result["preprocessing_decisions"]["_summary"]["columns_by_treatment"],
    )

    _print_header("FULL CONTROL STATE (serialized)")
    print(json.dumps(final_control.to_dict(), indent=2, default=str))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        _print_header("RUN FAILED — TRACEBACK")
        print(traceback.format_exc())
    sys.exit(0)
