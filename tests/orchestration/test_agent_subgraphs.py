"""Independent execution tests for the four compiled role subgraphs."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.agents.subgraphs import (
    build_data_subgraph,
    build_evaluation_subgraph,
    build_feature_subgraph,
    build_training_subgraph,
)
from src.modeling.schemas import MetricName, SearchConfig
from src.orchestration.graph_state import GraphState
from src.orchestration.state import OrchestrationStage, OrchestrationState

from .conftest import TARGET_COL, make_graph_state


def _invoke(graph, state):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return graph.invoke(state)


def _date_state(tmp_path: Path) -> GraphState:
    raw_df = pd.DataFrame(
        {
            "last_login_date": pd.to_datetime(
                ["2024-01-10", "2024-01-11", "2024-01-09", "2024-01-08"]
            ),
            TARGET_COL: [0, 1, 0, 1],
        }
    )
    features = raw_df.drop(columns=[TARGET_COL])
    run_id = "feature-subgraph-error"
    return GraphState(
        control=OrchestrationState(
            run_id=run_id,
            current_stage=OrchestrationStage.PROFILE,
        ),
        raw_df=raw_df,
        target_col=TARGET_COL,
        X_train=features.iloc[:2].reset_index(drop=True),
        y_train=np.asarray([0, 1]),
        X_val=features.iloc[2:].reset_index(drop=True),
        y_val=np.asarray([0, 1]),
        artifact_root=str(tmp_path),
        search_config=SearchConfig(
            primary_metric=MetricName.ROC_AUC,
            time_budget_seconds=1,
            estimator_allowlist=["lrl1"],
            random_seed=42,
            run_id=run_id,
        ),
    )


def test_each_role_builder_returns_an_independently_invokable_compiled_graph(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame, str(tmp_path / "artifacts"), "independent-subgraphs"
    )

    data_result = _invoke(build_data_subgraph(), state)
    assert data_result["node_calls"] == ["profile"]
    assert data_result["control"].current_stage is OrchestrationStage.FEATURE_ENGINEERING
    assert data_result["profile"] is not None

    feature_result = _invoke(build_feature_subgraph(), data_result)
    assert feature_result["node_calls"] == [
        "profile",
        "feature_engineering",
        "preprocess",
    ]
    assert feature_result["control"].current_stage is OrchestrationStage.SEARCH
    assert feature_result["preprocessor"] is not None
    assert feature_result["preprocessing_decisions"] is not None

    training_result = _invoke(build_training_subgraph(), feature_result)
    assert training_result["node_calls"][-1] == "search"
    assert training_result["control"].current_stage is OrchestrationStage.CANDIDATE_EVALUATION
    assert training_result["search_result"].run_id == "independent-subgraphs"

    evaluation_result = _invoke(build_evaluation_subgraph(), training_result)
    assert evaluation_result["node_calls"][-3:] == [
        "candidate_evaluation",
        "baseline_evaluation",
        "decision",
    ]
    assert evaluation_result["control"].current_stage is OrchestrationStage.FINALIZED
    assert evaluation_result["decision_result"] is not None


def test_feature_subgraph_stops_before_preprocessing_on_feature_error(tmp_path) -> None:
    data_result = _invoke(build_data_subgraph(), _date_state(tmp_path))

    result = _invoke(build_feature_subgraph(), data_result)

    assert result["node_calls"] == ["profile", "feature_engineering"]
    assert "preprocess" not in result["node_calls"]
    assert result["control"].current_stage is OrchestrationStage.FEATURE_ENGINEERING
    assert "reference_date is required" in result["control"].error_state[
        "feature_engineering"
    ][0]


def test_evaluation_subgraph_stops_after_candidate_error(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame, str(tmp_path / "artifacts"), "evaluation-error"
    )
    prepared = _invoke(build_data_subgraph(), state)
    prepared = _invoke(build_feature_subgraph(), prepared)
    prepared = _invoke(build_training_subgraph(), prepared)
    prepared["search_result"].label_artifact_path = str(tmp_path / "missing.npy")

    result = _invoke(build_evaluation_subgraph(), prepared)

    assert result["node_calls"][-1] == "candidate_evaluation"
    assert "baseline_evaluation" not in result["node_calls"]
    assert "decision" not in result["node_calls"]
    assert result["control"].current_stage is OrchestrationStage.CANDIDATE_EVALUATION
    assert result["control"].error_state["candidate_evaluation"]


def test_evaluation_subgraph_stops_after_baseline_error(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame, str(tmp_path / "artifacts"), "baseline-error"
    )
    prepared = _invoke(build_data_subgraph(), state)
    prepared = _invoke(build_feature_subgraph(), prepared)
    prepared = _invoke(build_training_subgraph(), prepared)

    with patch(
        "src.orchestration.nodes.evaluate_dummy_baseline",
        side_effect=RuntimeError("forced baseline failure"),
    ):
        result = _invoke(build_evaluation_subgraph(), prepared)

    assert result["node_calls"][-2:] == [
        "candidate_evaluation",
        "baseline_evaluation",
    ]
    assert "decision" not in result["node_calls"]
    assert result["control"].current_stage is OrchestrationStage.BASELINE_EVALUATION
    assert result["control"].error_state["baseline_evaluation"]


def test_role_subgraphs_preserve_search_policy_and_run_id(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame, str(tmp_path / "artifacts"), "policy-preservation"
    )
    original_config = state.search_config.to_dict()
    result = _invoke(build_data_subgraph(), state)
    result = _invoke(build_feature_subgraph(), result)
    result = _invoke(build_training_subgraph(), result)

    assert result["control"].run_id == "policy-preservation"
    assert result["search_config"].to_dict() == original_config
    assert result["search_result"].run_id == "policy-preservation"
    for paths in result["control"].artifact_paths["search"].values():
        for artifact_path in paths.values():
            assert Path(artifact_path).exists()
            assert "policy-preservation" in Path(artifact_path).parts
