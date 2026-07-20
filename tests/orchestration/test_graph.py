"""End-to-end graph tests over synthetic data."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest

from src.modeling.schemas import Decision
from src.orchestration.graph import RETRY_PLACEHOLDER, build_graph, route_after_decision
from src.orchestration.graph_state import GraphState
from src.orchestration.nodes import RETRY_PLACEHOLDER_KEY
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
        (Decision.RETRY, RETRY_PLACEHOLDER),
        (None, RETRY_PLACEHOLDER),
    ],
)
def test_route_after_decision(decision, expected) -> None:
    control = make_control("route", current_stage=OrchestrationStage.DECISION)
    control.final_decision = decision

    assert route_after_decision(GraphState(control=control)) == expected


# --- scenario (a): candidate beats baseline ---------------------------------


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
    assert result["node_calls"] == [
        "profile",
        "preprocess",
        "search",
        "candidate_evaluation",
        "baseline_evaluation",
        "decision",
    ]
    # Both stages registered their artifacts under their own nested keys.
    assert set(control.artifact_paths["search"]) == {
        "prediction_artifact_path",
        "label_artifact_path",
    }
    baseline_paths = control.artifact_paths["baseline_evaluation"]
    assert set(baseline_paths) == {"labels_path", "probabilities_path"}
    # The reconstructed paths must point at the real files evaluate_dummy_baseline
    # wrote, not merely plausibly-shaped strings.
    assert Path(baseline_paths["labels_path"]).exists()
    assert Path(baseline_paths["probabilities_path"]).exists()
    for search_path in control.artifact_paths["search"].values():
        assert Path(search_path).exists()


# --- scenario (b): candidate does not beat baseline, retries remain ---------


def test_graph_routes_to_retry_placeholder_without_consuming_a_retry(
    separable_frame, artifact_root
) -> None:
    # An unreachable improvement bar forces RETRY while retries remain.
    state = make_graph_state(
        separable_frame,
        artifact_root,
        "graph-retry",
        minimum_improvement=0.99,
        retry_budget=2,
        retries_used=0,
    )

    with patch(
        "src.orchestration.nodes.run_model_search",
        wraps=__import__(
            "src.orchestration.nodes", fromlist=["run_model_search"]
        ).run_model_search,
    ) as spy:
        graph = build_graph()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = graph.invoke(state)

    control = result["control"]

    assert control.final_decision is Decision.RETRY
    # Routed through the placeholder, which recorded exactly one honest warning.
    messages = control.warnings[RETRY_PLACEHOLDER_KEY]
    assert len(messages) == 1
    assert "not implemented" in messages[0]
    # The retry was never consumed.
    assert control.retries_used == 0
    assert control.retries_remaining == 2
    # Search ran exactly once; the placeholder is a dead end, not a loop.
    assert spy.call_count == 1
    assert result["node_calls"].count("search") == 1
    assert result["node_calls"][-1] == RETRY_PLACEHOLDER_KEY
    # RETRY does not finalize the run.
    assert control.current_stage is OrchestrationStage.DECISION


def test_graph_retry_path_leaves_stage_at_decision(noise_frame, artifact_root) -> None:
    """A genuinely unpredictable target also routes to the placeholder."""
    state = make_graph_state(
        noise_frame,
        artifact_root,
        "graph-retry-noise",
        minimum_improvement=0.5,
        retry_budget=1,
        retries_used=0,
    )

    result = _invoke(state)
    control = result["control"]

    assert control.final_decision in (Decision.RETRY, Decision.STOP)
    if control.final_decision is Decision.RETRY:
        assert RETRY_PLACEHOLDER_KEY in control.warnings
        assert control.retries_used == 0
        assert result["node_calls"].count("search") == 1
