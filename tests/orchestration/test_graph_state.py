"""Tests for GraphState construction and its relationship to OrchestrationState."""

from __future__ import annotations

from dataclasses import fields

from src.modeling.schemas import MetricName
from src.orchestration.graph_state import GraphState
from src.orchestration.state import OrchestrationStage, OrchestrationState

from .conftest import TARGET_COL, make_control


def test_control_is_a_real_orchestration_state() -> None:
    state = GraphState(control=make_control("run-1"))

    assert isinstance(state.control, OrchestrationState)
    assert state.control.run_id == "run-1"
    assert state.control.current_stage is OrchestrationStage.PROFILE


def test_control_field_contract_is_unchanged() -> None:
    """GraphState must not alter OrchestrationState's own field list."""
    assert [item.name for item in fields(OrchestrationState)] == [
        "run_id",
        "current_stage",
        "error_state",
        "warnings",
        "retry_budget",
        "retries_used",
        "artifact_paths",
        "final_decision",
    ]


def test_transient_fields_default_sensibly() -> None:
    state = GraphState(control=make_control("run-1"))

    assert state.raw_df is None
    assert state.target_col is None
    assert state.reference_date is None
    assert state.X_train is None
    assert state.y_train is None
    assert state.X_val is None
    assert state.y_val is None
    assert state.artifact_root is None
    assert state.search_config is None
    assert state.profile is None
    assert state.preprocessing_decisions is None
    assert state.preprocessor is None
    assert state.search_result is None
    assert state.candidate_evaluation is None
    assert state.baseline_result is None
    assert state.decision_result is None
    assert state.node_calls == []
    assert state.attempt == 1
    assert state.primary_metric is MetricName.ROC_AUC
    assert state.minimum_improvement == 0.0
    assert state.threshold == 0.5
    assert state.random_seed == 42


def test_no_transient_field_duplicates_a_control_field() -> None:
    """Nothing tracked on control may reappear as a transient GraphState field."""
    control_fields = {item.name for item in fields(OrchestrationState)}
    transient_fields = {item.name for item in fields(GraphState)} - {"control"}

    assert control_fields & transient_fields == set()
    for duplicated in ("run_id", "current_stage", "retries_used", "retry_budget"):
        assert duplicated not in transient_fields
    # retries_remaining is a derived property on control, never a graph field.
    assert "retries_remaining" not in transient_fields


def test_node_calls_default_is_not_shared() -> None:
    first = GraphState(control=make_control("a"))
    second = GraphState(control=make_control("b"))
    first.node_calls.append("profile")

    assert second.node_calls == []


def test_populated_construction(separable_frame) -> None:
    state = GraphState(
        control=make_control("run-2"),
        raw_df=separable_frame,
        target_col=TARGET_COL,
        artifact_root="/tmp/example",
        minimum_improvement=0.05,
    )

    assert state.target_col == TARGET_COL
    assert state.raw_df.shape[0] == 80
    assert state.minimum_improvement == 0.05
    assert state.control.retries_remaining == 0
