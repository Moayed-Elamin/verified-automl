"""Shared synthetic fixtures for orchestration tests.

Data is small and deterministic, and any real FLAML search is bounded to a
1-second budget with a single cheap estimator, mirroring the fast smoke-test
pattern in tests/modeling/test_search.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modeling.schemas import MetricName, SearchConfig
from src.orchestration.graph_state import GraphState
from src.orchestration.state import OrchestrationStage, OrchestrationState

TARGET_COL = "churned"
# Matches tests/modeling/test_search.py's tiny real-FLAML smoke test.
FAST_TIME_BUDGET_SECONDS = 1
FAST_ESTIMATORS = ["lrl1"]


def _frame(n_rows: int, *, separable: bool, seed: int) -> pd.DataFrame:
    """Build a small mixed numeric/categorical frame with a binary target.

    When ``separable`` is True the numeric features carry the label, so a real
    search can beat a prior baseline. When False the features are pure noise, so
    no model can meaningfully beat the baseline.
    """
    rng = np.random.default_rng(seed)
    labels = np.tile([0, 1], n_rows // 2)

    if separable:
        signal = labels.astype(float) + rng.normal(0.0, 0.05, size=n_rows)
        secondary = labels.astype(float) * 2.0 + rng.normal(0.0, 0.05, size=n_rows)
        plan = np.where(labels == 1, "premium", "basic")
        # A tiled region aligns with the alternating labels, which is fine here:
        # this frame is meant to be predictable.
        region = np.tile(["north", "south", "east", "west"], n_rows // 4)
    else:
        signal = rng.normal(0.0, 1.0, size=n_rows)
        secondary = rng.normal(0.0, 1.0, size=n_rows)
        plan = rng.choice(["premium", "basic"], size=n_rows)
        # Must be drawn randomly: a tiled region would align with the
        # alternating labels and leak the target into a "noise" frame.
        region = rng.choice(["north", "south", "east", "west"], size=n_rows)

    return pd.DataFrame(
        {
            "tenure_months": signal,
            "monthly_spend": secondary,
            "plan_tier": plan,
            "region": region,
            TARGET_COL: labels,
        }
    )


@pytest.fixture
def separable_frame() -> pd.DataFrame:
    """Training frame whose features clearly predict the target."""
    return _frame(80, separable=True, seed=7)


@pytest.fixture
def noise_frame() -> pd.DataFrame:
    """Training frame whose features carry no signal about the target."""
    return _frame(80, separable=False, seed=11)


def split_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Split into train/val deterministically, keeping both classes in each.

    Labels alternate 0,1,0,1..., so the validation mask takes index pairs
    (0,1), (8,9), ... Any even-stride mask would select a single class.
    """
    features = df.drop(columns=[TARGET_COL])
    labels = df[TARGET_COL].to_numpy()
    val_mask = (np.arange(len(df)) % 8) < 2
    train_mask = ~val_mask
    return (
        features[train_mask].reset_index(drop=True),
        labels[train_mask],
        features[val_mask].reset_index(drop=True),
        labels[val_mask],
    )


def make_control(run_id: str, **overrides) -> OrchestrationState:
    """Build an OrchestrationState positioned at the first stage."""
    params = {
        "run_id": run_id,
        "current_stage": OrchestrationStage.PROFILE,
    }
    params.update(overrides)
    return OrchestrationState(**params)


def make_graph_state(
    df: pd.DataFrame,
    artifact_root: str,
    run_id: str,
    *,
    minimum_improvement: float = 0.0,
    retry_budget: int = 0,
    retries_used: int = 0,
) -> GraphState:
    """Assemble a ready-to-run GraphState over the given frame."""
    X_train, y_train, X_val, y_val = split_frame(df)
    return GraphState(
        control=make_control(run_id, retry_budget=retry_budget, retries_used=retries_used),
        raw_df=df,
        target_col=TARGET_COL,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        artifact_root=artifact_root,
        primary_metric=MetricName.ROC_AUC,
        minimum_improvement=minimum_improvement,
        search_config=SearchConfig(
            primary_metric=MetricName.ROC_AUC,
            time_budget_seconds=FAST_TIME_BUDGET_SECONDS,
            estimator_allowlist=FAST_ESTIMATORS,
            random_seed=42,
            run_id=run_id,
        ),
    )


@pytest.fixture
def graph_state_factory():
    """Expose make_graph_state as a fixture for convenience."""
    return make_graph_state
