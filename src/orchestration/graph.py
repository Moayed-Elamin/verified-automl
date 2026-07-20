"""LangGraph wiring for the Day 13 modeling stages.

The graph is linear through the six real stages, with one conditional edge after
the decision stage. ``retry_placeholder`` is a dead end: retry execution is out
of scope, so nothing routes back to search.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.modeling.schemas import Decision
from src.orchestration.graph_state import GraphState
from src.orchestration.nodes import (
    baseline_evaluation_node,
    candidate_evaluation_node,
    decision_node,
    preprocess_node,
    profile_node,
    retry_placeholder_node,
    search_node,
)

RETRY_PLACEHOLDER = "retry_placeholder"


def route_after_decision(state: GraphState) -> str:
    """Look up the recorded decision. ACCEPT or STOP end the run."""
    if state.control.final_decision in (Decision.ACCEPT, Decision.STOP):
        return "end"
    return RETRY_PLACEHOLDER


def build_graph():
    """Build and compile the orchestration graph."""
    builder = StateGraph(GraphState)

    builder.add_node("profile", profile_node)
    builder.add_node("preprocess", preprocess_node)
    builder.add_node("search", search_node)
    builder.add_node("candidate_evaluation", candidate_evaluation_node)
    builder.add_node("baseline_evaluation", baseline_evaluation_node)
    builder.add_node("decision", decision_node)
    builder.add_node(RETRY_PLACEHOLDER, retry_placeholder_node)

    builder.add_edge(START, "profile")
    builder.add_edge("profile", "preprocess")
    builder.add_edge("preprocess", "search")
    builder.add_edge("search", "candidate_evaluation")
    builder.add_edge("candidate_evaluation", "baseline_evaluation")
    builder.add_edge("baseline_evaluation", "decision")

    builder.add_conditional_edges(
        "decision",
        route_after_decision,
        {"end": END, RETRY_PLACEHOLDER: RETRY_PLACEHOLDER},
    )
    # Dead end by design: retry execution is not implemented.
    builder.add_edge(RETRY_PLACEHOLDER, END)

    return builder.compile()
