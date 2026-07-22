"""Per-node tests against synthetic fixtures."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.modeling.schemas import Decision, MetricName
from src.orchestration.nodes import (
    RETRY_PLACEHOLDER_KEY,
    baseline_evaluation_node,
    candidate_evaluation_node,
    decision_node,
    feature_node,
    preprocess_node,
    profile_node,
    retry_node,
    search_node,
)
from src.orchestration.graph_state import GraphState
from src.orchestration.state import OrchestrationStage

from .conftest import TARGET_COL, make_control, make_graph_state


@pytest.fixture
def artifact_root():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


def _run_through_search(state):
    """Drive profile -> feature engineering -> preprocess -> search."""
    profile_node(state)
    feature_node(state)
    preprocess_node(state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search_node(state)
    return state


# --- profile ---------------------------------------------------------------


def test_profile_node_advances_and_stores_profile(separable_frame, artifact_root) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-profile")

    result = profile_node(state)

    assert state.control.current_stage is OrchestrationStage.FEATURE_ENGINEERING
    assert isinstance(result["profile"], dict)
    assert state.control.error_state == {}


def test_profile_node_records_one_error_and_does_not_raise() -> None:
    # raw_df is None, so profile_dataframe will raise inside the node.
    broken = GraphState(control=make_control("node-profile-fail"), target_col=TARGET_COL)

    profile_node(broken)

    assert broken.control.error_state["profile"] != []
    assert len(broken.control.error_state["profile"]) == 1
    assert broken.control.current_stage is OrchestrationStage.PROFILE
    assert broken.control.can_advance_from(OrchestrationStage.PROFILE) is False


# --- feature engineering --------------------------------------------------


def _make_feature_state(
    raw_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    *,
    reference_date=None,
    run_id: str = "node-feature",
) -> GraphState:
    return GraphState(
        control=make_control(run_id),
        raw_df=raw_df,
        target_col=TARGET_COL,
        reference_date=reference_date,
        X_train=X_train,
        X_val=X_val,
    )


def test_feature_node_prunes_column_with_more_missing_values() -> None:
    beta = np.arange(12, dtype=float)
    alpha = beta.copy()
    alpha[[1, 7]] = np.nan
    raw_df = pd.DataFrame(
        {
            "alpha": alpha,
            "beta": beta,
            "unflagged": [4, 1, 8, 0, 6, 3, 10, 2, 11, 5, 9, 7],
            TARGET_COL: np.tile([0, 1], 6),
        }
    )
    features = raw_df.drop(columns=[TARGET_COL])
    state = _make_feature_state(raw_df, features.iloc[:8], features.iloc[8:])
    profile_node(state)

    feature_node(state)

    assert "alpha" not in state.X_train
    assert "alpha" not in state.X_val
    assert "beta" in state.X_train
    assert "unflagged" in state.X_train
    assert state.control.current_stage is OrchestrationStage.PREPROCESS
    assert "alpha" not in state.profile["columns"]


def test_feature_node_uses_alphabetical_tiebreaker() -> None:
    raw_df = pd.DataFrame(
        {
            "alpha": np.arange(10, dtype=float),
            "beta": np.arange(10, dtype=float),
            TARGET_COL: np.tile([0, 1], 5),
        }
    )
    features = raw_df.drop(columns=[TARGET_COL])
    state = _make_feature_state(raw_df, features.iloc[:6], features.iloc[6:])
    profile_node(state)

    feature_node(state)

    assert "alpha" not in state.X_train
    assert "beta" in state.X_train
    assert state.control.error_state == {}


def test_feature_node_derives_recency_and_drops_original_datetime() -> None:
    raw_df = pd.DataFrame(
        {
            "last_login_date": pd.to_datetime(
                ["2024-01-10", "2024-01-08", None, "2024-01-11"]
            ),
            "amount": [10.0, 20.0, 30.0, 40.0],
            TARGET_COL: [0, 1, 0, 1],
        }
    )
    features = raw_df.drop(columns=[TARGET_COL])
    state = _make_feature_state(
        raw_df,
        features.iloc[:3],
        features.iloc[3:],
        reference_date="2024-01-12",
    )
    profile_node(state)

    feature_node(state)

    assert "last_login_date" not in state.X_train
    assert "last_login_date" not in state.X_val
    assert state.X_train["days_since_last_login_date"].iloc[:2].tolist() == [2.0, 4.0]
    assert pd.isna(state.X_train["days_since_last_login_date"].iloc[2])
    assert state.X_val["days_since_last_login_date"].tolist() == [1]
    assert "days_since_last_login_date" in state.profile["columns"]
    assert state.control.current_stage is OrchestrationStage.PREPROCESS

    preprocess_node(state)

    assert "days_since_last_login_date" in state.preprocessing_decisions
    assert "last_login_date" not in state.preprocessing_decisions
    assert state.control.current_stage is OrchestrationStage.SEARCH


def test_feature_node_requires_reference_date_without_advancing() -> None:
    raw_df = pd.DataFrame(
        {
            "last_login_date": pd.to_datetime(["2024-01-10", "2024-01-11"]),
            TARGET_COL: [0, 1],
        }
    )
    features = raw_df.drop(columns=[TARGET_COL])
    state = _make_feature_state(raw_df, features.iloc[:1], features.iloc[1:])
    original_train = state.X_train.copy()
    original_val = state.X_val.copy()
    profile_node(state)

    feature_node(state)

    assert state.control.current_stage is OrchestrationStage.FEATURE_ENGINEERING
    assert set(state.control.error_state) == {"feature_engineering"}
    assert len(state.control.error_state["feature_engineering"]) == 1
    assert "reference_date is required" in state.control.error_state["feature_engineering"][0]
    pd.testing.assert_frame_equal(state.X_train, original_train)
    pd.testing.assert_frame_equal(state.X_val, original_val)


def test_feature_node_rejects_overlapping_pair_drop_conflict_atomically() -> None:
    features = pd.DataFrame(
        {
            "alpha": [1.0, 2.0, 3.0],
            "beta": [1.0, 2.0, 3.0],
            "gamma": [1.0, 2.0, 3.0],
        }
    )
    raw_df = features.assign(**{TARGET_COL: [0, 1, 0]})
    state = _make_feature_state(raw_df, features.copy(), features.copy())
    profile_node(state)
    state.profile["high_correlation_pairs"] = [
        {"column_a": "alpha", "column_b": "beta", "spearman_corr": 1.0},
        {"column_a": "beta", "column_b": "gamma", "spearman_corr": 1.0},
    ]
    original_train = state.X_train.copy()

    feature_node(state)

    assert state.control.current_stage is OrchestrationStage.FEATURE_ENGINEERING
    assert len(state.control.error_state["feature_engineering"]) == 1
    assert "drop both columns" in state.control.error_state["feature_engineering"][0]
    pd.testing.assert_frame_equal(state.X_train, original_train)


# --- preprocess ------------------------------------------------------------


def test_preprocess_node_advances_and_stores_decisions(separable_frame, artifact_root) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-preprocess")
    profile_node(state)
    feature_node(state)

    result = preprocess_node(state)

    assert state.control.current_stage is OrchestrationStage.SEARCH
    assert result["preprocessor"] is not None
    assert isinstance(result["preprocessing_decisions"], dict)
    assert state.control.error_state == {}


def test_preprocess_node_records_one_error_on_failure(separable_frame, artifact_root) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-preprocess-fail")
    state.profile = {"not": "a real profile"}
    state.control.current_stage = OrchestrationStage.PREPROCESS

    preprocess_node(state)

    assert len(state.control.error_state["preprocess"]) == 1
    assert state.control.current_stage is OrchestrationStage.PREPROCESS


# --- search ----------------------------------------------------------------


def test_search_node_registers_exact_artifact_keys(separable_frame, artifact_root) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-search")
    _run_through_search(state)

    search_paths = state.control.artifact_paths["search"]["attempt_1"]
    assert set(search_paths) == {"prediction_artifact_path", "label_artifact_path"}
    assert Path(search_paths["label_artifact_path"]).exists()
    assert Path(search_paths["prediction_artifact_path"]).exists()
    # Artifacts land beneath the per-attempt subdirectory.
    assert "attempt_1" in search_paths["label_artifact_path"]
    assert state.control.current_stage is OrchestrationStage.CANDIDATE_EVALUATION
    assert state.search_result is not None
    # The boundary object stays transient, never flattened into control.
    assert not hasattr(state.control, "selected_estimator")


def test_search_node_records_one_error_on_failure(separable_frame, artifact_root) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-search-fail")
    profile_node(state)
    feature_node(state)
    preprocess_node(state)
    state.X_train = None  # forces run_model_search to raise

    search_node(state)

    assert len(state.control.error_state["search"]) == 1
    assert state.control.current_stage is OrchestrationStage.SEARCH
    assert "search" not in state.control.artifact_paths


# --- candidate evaluation --------------------------------------------------


def test_candidate_evaluation_node_advances(separable_frame, artifact_root) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-candidate")
    _run_through_search(state)

    candidate_evaluation_node(state)

    assert state.candidate_evaluation is not None
    assert state.candidate_evaluation.valid is True
    assert state.control.current_stage is OrchestrationStage.BASELINE_EVALUATION
    assert "candidate_evaluation" not in state.control.error_state


def test_candidate_evaluation_node_records_one_error_on_failure(
    separable_frame, artifact_root
) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-candidate-fail")
    _run_through_search(state)
    state.search_result.label_artifact_path = str(Path(artifact_root) / "missing.npy")

    candidate_evaluation_node(state)

    assert len(state.control.error_state["candidate_evaluation"]) == 1
    assert state.control.current_stage is OrchestrationStage.CANDIDATE_EVALUATION


# --- baseline evaluation ---------------------------------------------------


def test_baseline_evaluation_node_registers_exact_artifact_keys(
    separable_frame, artifact_root
) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-baseline")
    _run_through_search(state)
    candidate_evaluation_node(state)

    baseline_evaluation_node(state)

    baseline_paths = state.control.artifact_paths["baseline_evaluation"]["attempt_1"]
    assert set(baseline_paths) == {"labels_path", "probabilities_path"}
    assert Path(baseline_paths["labels_path"]).exists()
    assert Path(baseline_paths["probabilities_path"]).exists()
    assert "attempt_1" in baseline_paths["labels_path"]
    # Search keys remain separate and uncolliding.
    assert set(state.control.artifact_paths["search"]["attempt_1"]) == {
        "prediction_artifact_path",
        "label_artifact_path",
    }
    assert state.control.current_stage is OrchestrationStage.DECISION


def test_baseline_evaluation_node_records_one_error_on_failure(
    separable_frame, artifact_root
) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-baseline-fail")
    state.control.current_stage = OrchestrationStage.BASELINE_EVALUATION
    state.y_train = None  # forces evaluate_dummy_baseline to raise

    baseline_evaluation_node(state)

    assert len(state.control.error_state["baseline_evaluation"]) == 1
    assert state.control.current_stage is OrchestrationStage.BASELINE_EVALUATION


# --- decision --------------------------------------------------------------


def test_decision_node_sets_final_decision_and_finalizes(
    separable_frame, artifact_root
) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-decision")
    _run_through_search(state)
    candidate_evaluation_node(state)
    baseline_evaluation_node(state)

    decision_node(state)

    assert state.control.final_decision in (Decision.ACCEPT, Decision.STOP, Decision.RETRY)
    assert state.decision_result is not None
    if state.control.final_decision in (Decision.ACCEPT, Decision.STOP):
        assert state.control.current_stage is OrchestrationStage.FINALIZED


def test_decision_node_records_one_error_on_failure(separable_frame, artifact_root) -> None:
    state = make_graph_state(separable_frame, artifact_root, "node-decision-fail")
    state.control.current_stage = OrchestrationStage.DECISION
    state.candidate_evaluation = "not an EvaluationResult"
    state.baseline_result = "not a BaselineResult"

    decision_node(state)

    assert len(state.control.error_state["decision"]) == 1
    assert state.control.final_decision is None
    assert state.control.current_stage is OrchestrationStage.DECISION


def test_decision_node_passes_derived_retries_remaining(
    separable_frame, artifact_root
) -> None:
    state = make_graph_state(
        separable_frame,
        artifact_root,
        "node-decision-retries",
        retry_budget=3,
        retries_used=1,
    )
    _run_through_search(state)
    candidate_evaluation_node(state)
    baseline_evaluation_node(state)

    decision_node(state)

    assert state.decision_result.retries_remaining == state.control.retries_remaining == 2


# --- retry -----------------------------------------------------------------


def test_retry_node_consumes_one_retry_and_escalates(separable_frame, artifact_root) -> None:
    state = make_graph_state(
        separable_frame, artifact_root, "node-retry", retry_budget=2, retries_used=0
    )
    base_budget = state.search_config.time_budget_seconds
    base_allowlist = list(state.search_config.estimator_allowlist)

    retry_node(state)

    # Exactly one retry consumed; attempt counter moved forward.
    assert state.control.retries_used == 1
    assert state.control.retries_remaining == 1
    assert state.attempt == 2
    # Escalated config: modestly larger budget, expanded allowlist, same run.
    assert state.search_config.time_budget_seconds > base_budget
    assert "rf" in state.search_config.estimator_allowlist
    for estimator in base_allowlist:
        assert estimator in state.search_config.estimator_allowlist
    assert state.search_config.run_id == "node-retry"
    # Honest warning includes the new attempt number.
    messages = state.control.warnings[RETRY_PLACEHOLDER_KEY]
    assert len(messages) == 1
    assert "attempt 2" in messages[0]
    # Calls no Day 13 function, so no boundary object appears.
    assert state.search_result is None


def test_retry_node_increments_exactly_once_per_call(separable_frame, artifact_root) -> None:
    state = make_graph_state(
        separable_frame, artifact_root, "node-retry-twice", retry_budget=2, retries_used=0
    )

    retry_node(state)
    retry_node(state)

    assert state.control.retries_used == 2
    assert state.attempt == 3
    # The allowlist expansion does not duplicate estimators on repeat calls.
    assert state.search_config.estimator_allowlist.count("rf") == 1
