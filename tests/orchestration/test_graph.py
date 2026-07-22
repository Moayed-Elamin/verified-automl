"""End-to-end graph tests over synthetic data, including the real retry loop."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
from langgraph.errors import GraphRecursionError

from src.modeling.decision import decide_model_action as real_decide_model_action
from src.modeling.schemas import Decision, DecisionResult
from src.orchestration.graph import (
    GRAPH_RECURSION_LIMIT,
    build_graph,
    route_after_decision,
)
from src.orchestration.graph_state import GraphState
from src.orchestration.nodes import RETRY_NODE, RETRY_PLACEHOLDER_KEY
from src.orchestration.state import OrchestrationStage

from .conftest import make_control, make_graph_state


@pytest.fixture
def artifact_root():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


def _invoke(state: GraphState) -> dict:
    """Run the compiled graph, quieting bounded-search library warnings."""
    graph = build_graph()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return graph.invoke(state)


# --- routing ---------------------------------------------------------------


@pytest.mark.parametrize(
    "decision,expected",
    [
        (Decision.ACCEPT, "end"),
        (Decision.STOP, "end"),
        (Decision.RETRY, RETRY_NODE),
        (None, RETRY_NODE),
    ],
)
def test_route_after_decision(decision, expected) -> None:
    control = make_control("route", current_stage=OrchestrationStage.DECISION)
    control.final_decision = decision

    assert route_after_decision(GraphState(control=control)) == expected


# --- scenario (a): candidate beats baseline on the first attempt ------------


def test_graph_accepts_when_candidate_beats_baseline(separable_frame, artifact_root) -> None:
    state = make_graph_state(
        separable_frame, artifact_root, "graph-accept", minimum_improvement=0.0
    )

    result = _invoke(state)
    control = result["control"]

    assert control.final_decision is Decision.ACCEPT
    assert control.current_stage is OrchestrationStage.FINALIZED
    assert control.error_state == {}
    assert RETRY_PLACEHOLDER_KEY not in control.warnings
    assert control.retries_used == 0
    assert result["attempt"] == 1
    assert result["node_calls"] == [
        "profile",
        "feature_engineering",
        "preprocess",
        "search",
        "candidate_evaluation",
        "baseline_evaluation",
        "decision",
    ]
    # Both stages registered their artifacts under their own nested keys,
    # one level deeper by attempt.
    search_paths = control.artifact_paths["search"]
    assert set(search_paths) == {"attempt_1"}
    assert set(search_paths["attempt_1"]) == {
        "prediction_artifact_path",
        "label_artifact_path",
    }
    baseline_paths = control.artifact_paths["baseline_evaluation"]
    assert set(baseline_paths) == {"attempt_1"}
    assert set(baseline_paths["attempt_1"]) == {"labels_path", "probabilities_path"}
    # The reconstructed paths must point at real files, not just plausible strings.
    for stage_paths in (search_paths["attempt_1"], baseline_paths["attempt_1"]):
        for artifact_path in stage_paths.values():
            assert Path(artifact_path).exists()


# --- scenario (b): full two-attempt retry cycle ending in ACCEPT ------------


def test_two_attempt_cycle_retries_once_then_accepts(separable_frame, artifact_root) -> None:
    state = make_graph_state(
        separable_frame,
        artifact_root,
        "graph-two-attempts",
        minimum_improvement=0.0,
        retry_budget=2,
        retries_used=0,
    )

    call_count = {"n": 0}

    def first_retry_then_real(candidate, baseline, primary_metric, minimum_improvement, retries_remaining):
        """Force RETRY on attempt 1, then delegate to the real Day 13 gate."""
        call_count["n"] += 1
        if call_count["n"] == 1:
            return DecisionResult(
                decision=Decision.RETRY,
                reason="forced RETRY to exercise the loop deterministically",
                candidate_metric=None,
                baseline_metric=None,
                minimum_improvement=minimum_improvement,
                retries_remaining=retries_remaining,
            )
        return real_decide_model_action(
            candidate, baseline, primary_metric, minimum_improvement, retries_remaining
        )

    with patch(
        "src.orchestration.nodes.decide_model_action", side_effect=first_retry_then_real
    ):
        result = _invoke(state)

    control = result["control"]

    # Attempt 2 succeeded through the real decision gate.
    assert control.final_decision is Decision.ACCEPT
    assert control.current_stage is OrchestrationStage.FINALIZED
    # Exactly one loop iteration: retries_used incremented exactly once.
    assert control.retries_used == 1
    assert control.retries_remaining == 1
    assert result["attempt"] == 2
    assert result["node_calls"].count(RETRY_NODE) == 1
    assert result["node_calls"].count("search") == 2
    # Profile and preprocess did not re-run; the loop re-enters at search.
    assert result["node_calls"].count("profile") == 1
    assert result["node_calls"].count("feature_engineering") == 1
    assert result["node_calls"].count("preprocess") == 1
    # The escalated config reached attempt 2.
    assert "rf" in result["search_config"].estimator_allowlist
    # The retry warning names the attempt it started.
    messages = control.warnings[RETRY_PLACEHOLDER_KEY]
    assert len(messages) == 1
    assert "attempt 2" in messages[0]

    # Both attempts' artifacts exist on disk simultaneously at distinct paths:
    # attempt 1's evidence was not overwritten by attempt 2.
    search_paths = control.artifact_paths["search"]
    assert set(search_paths) == {"attempt_1", "attempt_2"}
    for attempt_key in ("attempt_1", "attempt_2"):
        assert set(search_paths[attempt_key]) == {
            "prediction_artifact_path",
            "label_artifact_path",
        }
        for artifact_path in search_paths[attempt_key].values():
            assert Path(artifact_path).exists()
    assert (
        search_paths["attempt_1"]["prediction_artifact_path"]
        != search_paths["attempt_2"]["prediction_artifact_path"]
    )
    baseline_paths = control.artifact_paths["baseline_evaluation"]
    assert set(baseline_paths) == {"attempt_1", "attempt_2"}
    assert (
        baseline_paths["attempt_1"]["labels_path"]
        != baseline_paths["attempt_2"]["labels_path"]
    )
    for attempt_key in ("attempt_1", "attempt_2"):
        for artifact_path in baseline_paths[attempt_key].values():
            assert Path(artifact_path).exists()


# --- scenario (c): budget exhaustion terminates via the Day 13 gate ---------


def test_exhausted_budget_stops_via_day13_decision_gate(separable_frame, artifact_root) -> None:
    # An unreachable improvement bar (baseline prior AUC is 0.5, so observed
    # improvement can never reach 0.99) forces RETRY until retries run out.
    state = make_graph_state(
        separable_frame,
        artifact_root,
        "graph-exhaust",
        minimum_improvement=0.99,
        retry_budget=1,
        retries_used=0,
    )

    # Completing without GraphRecursionError also shows the recursion-limit
    # safety net does not fire under normal bounded operation.
    result = _invoke(state)
    control = result["control"]

    assert control.final_decision is Decision.STOP
    assert control.current_stage is OrchestrationStage.FINALIZED
    # Termination came from decide_model_action's own exhausted-retries branch,
    # not from any new orchestration logic.
    assert "no retries remaining" in result["decision_result"].reason
    assert result["decision_result"].retries_remaining == 0
    # The budget was consumed exactly, never exceeded: one retry per loop.
    assert control.retries_used == control.retry_budget == 1
    assert result["node_calls"].count(RETRY_NODE) == 1
    assert result["node_calls"].count("search") == 2
    assert result["attempt"] == 2


# --- recursion-limit circuit breaker ----------------------------------------


def test_recursion_limit_is_explicit_and_small() -> None:
    assert isinstance(GRAPH_RECURSION_LIMIT, int)
    assert GRAPH_RECURSION_LIMIT <= 25
    # The limit is baked into the compiled graph's config.
    assert build_graph().config["recursion_limit"] == GRAPH_RECURSION_LIMIT


def test_recursion_limit_trips_if_decision_logic_cannot_terminate(
    separable_frame, artifact_root
) -> None:
    """Defense-in-depth: a hypothetically broken decision gate cannot loop forever.

    Profiling is forced to fail, so every downstream node records an error,
    final_decision stays None, and routing keeps choosing retry. The graph must
    hit the recursion ceiling instead of spinning indefinitely.
    """
    state = make_graph_state(
        separable_frame,
        artifact_root,
        "graph-runaway",
        retry_budget=100,
        retries_used=0,
    )

    with patch(
        "src.orchestration.nodes.profile_dataframe",
        side_effect=RuntimeError("forced profiling failure"),
    ):
        with pytest.raises(GraphRecursionError):
            _invoke(state)

    # Even while tripping the breaker, the loop never overspent the budget.
    assert state.control.retries_used <= state.control.retry_budget
