"""Compiled role subgraphs over the existing orchestration ``GraphState``."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.orchestration.graph_state import GraphState
from src.orchestration.nodes import (
    baseline_evaluation_node,
    candidate_evaluation_node,
    decision_node,
    feature_node,
    preprocess_node,
    profile_node,
    search_node,
)
from src.orchestration.state import OrchestrationStage


def _route_after_feature(state: GraphState) -> str:
    """Continue to preprocessing only when feature engineering succeeded."""
    if state.control.error_state.get(OrchestrationStage.FEATURE_ENGINEERING.value):
        return "end"
    return "preprocess"


def _route_after_candidate_evaluation(state: GraphState) -> str:
    """Continue only when candidate evaluation recorded no error."""
    if state.control.error_state.get(OrchestrationStage.CANDIDATE_EVALUATION.value):
        return "end"
    return "baseline_evaluation"


def _route_after_baseline_evaluation(state: GraphState) -> str:
    """Continue only when baseline evaluation recorded no error."""
    if state.control.error_state.get(OrchestrationStage.BASELINE_EVALUATION.value):
        return "end"
    return "decision"


def build_data_subgraph():
    """Compile the Data role as a one-node profile subgraph."""
    builder = StateGraph(GraphState)
    builder.add_node("profile", profile_node)
    builder.add_edge(START, "profile")
    builder.add_edge("profile", END)
    return builder.compile()


def build_feature_subgraph():
    """Compile feature engineering and preprocessing as the Feature role."""
    builder = StateGraph(GraphState)
    builder.add_node("feature_engineering", feature_node)
    builder.add_node("preprocess", preprocess_node)
    builder.add_edge(START, "feature_engineering")
    builder.add_conditional_edges(
        "feature_engineering",
        _route_after_feature,
        {"preprocess": "preprocess", "end": END},
    )
    builder.add_edge("preprocess", END)
    return builder.compile()


def build_training_subgraph():
    """Compile bounded model search as the Training role."""
    builder = StateGraph(GraphState)
    builder.add_node("search", search_node)
    builder.add_edge(START, "search")
    builder.add_edge("search", END)
    return builder.compile()


def build_evaluation_subgraph():
    """Compile verified candidate, baseline, and decision stages."""
    builder = StateGraph(GraphState)
    builder.add_node("candidate_evaluation", candidate_evaluation_node)
    builder.add_node("baseline_evaluation", baseline_evaluation_node)
    builder.add_node("decision", decision_node)
    builder.add_edge(START, "candidate_evaluation")
    builder.add_conditional_edges(
        "candidate_evaluation",
        _route_after_candidate_evaluation,
        {"baseline_evaluation": "baseline_evaluation", "end": END},
    )
    builder.add_conditional_edges(
        "baseline_evaluation",
        _route_after_baseline_evaluation,
        {"decision": "decision", "end": END},
    )
    builder.add_edge("decision", END)
    return builder.compile()
