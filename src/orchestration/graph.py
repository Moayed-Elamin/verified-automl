"""LangGraph wiring for the deterministic modeling stages.

The graph is linear through the seven real stages, with one conditional edge after
the decision stage. A RETRY decision routes to ``retry``, which consumes one
retry, escalates the search configuration, and loops back to ``search``.

Termination is owned by ``decide_model_action``: it returns STOP once retries
are exhausted, so the loop is bounded by ``retry_budget``. Independently of that
logic, the compiled graph carries an explicit small ``recursion_limit`` as a
hard circuit-breaker (defense-in-depth, not a replacement): if decision logic
ever failed to terminate the loop, the graph raises
``langgraph.errors.GraphRecursionError`` instead of running forever.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.modeling.schemas import Decision
from src.orchestration.graph_state import GraphState
from src.orchestration.nodes import (
    RETRY_NODE,
    baseline_evaluation_node,
    candidate_evaluation_node,
    decision_node,
    feature_node,
    preprocess_node,
    profile_node,
    retry_node,
    search_node,
)

# Hard superstep ceiling baked into the compiled graph. One full first pass is
# 7 supersteps and each retry cycle adds 5 (retry, search, candidate_evaluation,
# baseline_evaluation, decision), so 25 accommodates a retry_budget of 3 with
# headroom while still tripping quickly on a runaway loop.
GRAPH_RECURSION_LIMIT = 25


def route_after_decision(state: GraphState) -> str:
    """Look up the recorded decision. ACCEPT or STOP end the run."""
    if state.control.final_decision in (Decision.ACCEPT, Decision.STOP):
        return "end"
    return RETRY_NODE


def build_graph():
    """Build and compile the orchestration graph with its recursion ceiling."""
    builder = StateGraph(GraphState)

    builder.add_node("profile", profile_node)
    builder.add_node("feature_engineering", feature_node)
    builder.add_node("preprocess", preprocess_node)
    builder.add_node("search", search_node)
    builder.add_node("candidate_evaluation", candidate_evaluation_node)
    builder.add_node("baseline_evaluation", baseline_evaluation_node)
    builder.add_node("decision", decision_node)
    builder.add_node(RETRY_NODE, retry_node)

    builder.add_edge(START, "profile")
    builder.add_edge("profile", "feature_engineering")
    builder.add_edge("feature_engineering", "preprocess")
    builder.add_edge("preprocess", "search")
    builder.add_edge("search", "candidate_evaluation")
    builder.add_edge("candidate_evaluation", "baseline_evaluation")
    builder.add_edge("baseline_evaluation", "decision")

    builder.add_conditional_edges(
        "decision",
        route_after_decision,
        {"end": END, RETRY_NODE: RETRY_NODE},
    )
    # The retry loop: back to search with the escalated configuration.
    builder.add_edge(RETRY_NODE, "search")

    return builder.compile().with_config(recursion_limit=GRAPH_RECURSION_LIMIT)
