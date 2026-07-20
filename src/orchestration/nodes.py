"""Graph nodes wrapping the Day 13 deterministic modeling core.

Each node calls exactly one Day 13 function, maps its result into
``state.control`` using the mapping fixed by
``reports/agentic_automl/day14a_orchestration_contract.md``, and keeps the typed
boundary object itself on a :class:`~src.orchestration.graph_state.GraphState`
transient field rather than flattening it into the control record.

Nodes contain no routing knowledge. A node names only its own stage; the single
stage-order table below owns succession, so no node body encodes "what comes
after me". Every node catches exceptions from its Day 13 call and records one
orchestration-owned message under its own stage key, so a failure marks the run
instead of crashing the graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.eda.profile import profile_dataframe
from src.modeling.baseline import evaluate_dummy_baseline
from src.modeling.decision import decide_model_action
from src.modeling.evaluation import evaluate_predictions
from src.modeling.schemas import Decision, SearchStatus
from src.modeling.search import run_model_search
from src.orchestration.graph_state import GraphState
from src.orchestration.state import OrchestrationStage, OrchestrationState
from src.preprocessing.pipeline import build_preprocessing_pipeline

RETRY_PLACEHOLDER_KEY = "retry_placeholder"
RETRY_PLACEHOLDER_WARNING = (
    "RETRY routing was reached, but retry execution is not implemented. "
    "The run stopped here without re-running search and without consuming a retry."
)

# The single place stage succession is written down. Node bodies reference only
# their own stage, so adding or reordering a stage never edits a node function.
_STAGE_ORDER: tuple[OrchestrationStage, ...] = (
    OrchestrationStage.PROFILE,
    OrchestrationStage.PREPROCESS,
    OrchestrationStage.SEARCH,
    OrchestrationStage.CANDIDATE_EVALUATION,
    OrchestrationStage.BASELINE_EVALUATION,
    OrchestrationStage.DECISION,
    OrchestrationStage.FINALIZED,
)


def _advance(control: OrchestrationState, completed_stage: OrchestrationStage) -> None:
    """Move ``current_stage`` past the stage that just succeeded."""
    index = _STAGE_ORDER.index(completed_stage)
    if index + 1 < len(_STAGE_ORDER):
        control.current_stage = _STAGE_ORDER[index + 1]


def _record_errors(
    control: OrchestrationState, stage: OrchestrationStage, errors: list[str]
) -> None:
    """Append errors under the stage's own key, only when non-empty."""
    if errors:
        control.error_state.setdefault(stage.value, []).extend(str(item) for item in errors)


def _record_warnings(
    control: OrchestrationState, stage: OrchestrationStage, warnings: list[str]
) -> None:
    """Append warnings under the stage's own key, preserved exactly as reported."""
    if warnings:
        control.warnings.setdefault(stage.value, []).extend(str(item) for item in warnings)


def _record_exception(
    control: OrchestrationState, stage: OrchestrationStage, exc: BaseException
) -> None:
    """Represent a pre-result exception as one orchestration-owned message."""
    control.error_state.setdefault(stage.value, []).append(
        f"{stage.value} stage raised {type(exc).__name__}: {exc}"
    )


def profile_node(state: GraphState) -> dict[str, Any]:
    """Profile the training dataframe."""
    stage = OrchestrationStage.PROFILE
    state.node_calls.append(stage.value)
    try:
        profile = profile_dataframe(state.raw_df, state.target_col)
    except Exception as exc:  # noqa: BLE001 - recorded, not swallowed silently
        _record_exception(state.control, stage, exc)
        return {"control": state.control, "node_calls": state.node_calls}

    state.profile = profile
    if state.control.can_advance_from(stage):
        _advance(state.control, stage)
    return {"control": state.control, "profile": profile, "node_calls": state.node_calls}


def preprocess_node(state: GraphState) -> dict[str, Any]:
    """Build the preprocessing transformer from profile evidence."""
    stage = OrchestrationStage.PREPROCESS
    state.node_calls.append(stage.value)
    try:
        preprocessor, decisions = build_preprocessing_pipeline(state.profile, state.target_col)
    except Exception as exc:  # noqa: BLE001
        _record_exception(state.control, stage, exc)
        return {"control": state.control, "node_calls": state.node_calls}

    state.preprocessor = preprocessor
    state.preprocessing_decisions = decisions
    if state.control.can_advance_from(stage):
        _advance(state.control, stage)
    return {
        "control": state.control,
        "preprocessor": preprocessor,
        "preprocessing_decisions": decisions,
        "node_calls": state.node_calls,
    }


def search_node(state: GraphState) -> dict[str, Any]:
    """Run bounded model search and register its artifacts."""
    stage = OrchestrationStage.SEARCH
    state.node_calls.append(stage.value)
    try:
        result = run_model_search(
            state.X_train,
            state.y_train,
            state.X_val,
            state.y_val,
            state.preprocessor,
            state.search_config,
            state.artifact_root,
        )
    except Exception as exc:  # noqa: BLE001
        _record_exception(state.control, stage, exc)
        return {"control": state.control, "node_calls": state.node_calls}

    state.search_result = result
    _record_warnings(state.control, stage, result.warnings)
    _record_errors(state.control, stage, result.errors)

    # Exact field names from SearchResult, registered only when present.
    paths: dict[str, str] = {}
    if result.prediction_artifact_path is not None:
        paths["prediction_artifact_path"] = str(result.prediction_artifact_path)
    if result.label_artifact_path is not None:
        paths["label_artifact_path"] = str(result.label_artifact_path)
    if paths:
        state.control.artifact_paths.setdefault(stage.value, {}).update(paths)

    if state.control.can_advance_from(stage) and result.status == SearchStatus.COMPLETED:
        _advance(state.control, stage)
    return {"control": state.control, "search_result": result, "node_calls": state.node_calls}


def candidate_evaluation_node(state: GraphState) -> dict[str, Any]:
    """Evaluate the candidate's saved validation artifacts."""
    stage = OrchestrationStage.CANDIDATE_EVALUATION
    state.node_calls.append(stage.value)
    try:
        result = evaluate_predictions(
            state.search_result.label_artifact_path,
            state.search_result.prediction_artifact_path,
            threshold=state.threshold,
        )
    except Exception as exc:  # noqa: BLE001
        _record_exception(state.control, stage, exc)
        return {"control": state.control, "node_calls": state.node_calls}

    state.candidate_evaluation = result
    _record_errors(state.control, stage, result.errors)
    if state.control.can_advance_from(stage) and result.valid:
        _advance(state.control, stage)
    return {
        "control": state.control,
        "candidate_evaluation": result,
        "node_calls": state.node_calls,
    }


def baseline_evaluation_node(state: GraphState) -> dict[str, Any]:
    """Evaluate the dummy baseline and register the artifacts it writes."""
    stage = OrchestrationStage.BASELINE_EVALUATION
    state.node_calls.append(stage.value)
    try:
        result = evaluate_dummy_baseline(
            state.y_train,
            state.y_val,
            state.artifact_root,
            state.control.run_id,
            threshold=state.threshold,
            random_seed=state.random_seed,
        )
    except Exception as exc:  # noqa: BLE001
        _record_exception(state.control, stage, exc)
        return {"control": state.control, "node_calls": state.node_calls}

    state.baseline_result = result
    _record_errors(state.control, stage, result.verified_metrics.errors)

    # BaselineResult carries no path fields; these files are written as a side
    # effect. Register the existing paths without recomputing any artifact,
    # mirroring scripts/run_day13_integration.py.
    baseline_dir = (
        Path(state.artifact_root)
        / "agentic_automl"
        / "runs"
        / str(state.control.run_id)
        / "baseline"
    )
    state.control.artifact_paths.setdefault(stage.value, {}).update(
        {
            "labels_path": str(baseline_dir / "baseline_validation_labels.npy"),
            "probabilities_path": str(baseline_dir / "baseline_validation_probabilities.npy"),
        }
    )

    if state.control.can_advance_from(stage) and result.verified_metrics.valid:
        _advance(state.control, stage)
    return {"control": state.control, "baseline_result": result, "node_calls": state.node_calls}


def decision_node(state: GraphState) -> dict[str, Any]:
    """Compare candidate against baseline and record the decision."""
    stage = OrchestrationStage.DECISION
    state.node_calls.append(stage.value)
    try:
        result = decide_model_action(
            state.candidate_evaluation,
            state.baseline_result,
            state.primary_metric,
            state.minimum_improvement,
            state.control.retries_remaining,
        )
    except Exception as exc:  # noqa: BLE001
        _record_exception(state.control, stage, exc)
        return {"control": state.control, "node_calls": state.node_calls}

    state.decision_result = result
    state.control.final_decision = result.decision
    if state.control.can_advance_from(stage) and result.decision in (
        Decision.ACCEPT,
        Decision.STOP,
    ):
        _advance(state.control, stage)
    return {"control": state.control, "decision_result": result, "node_calls": state.node_calls}


def retry_placeholder_node(state: GraphState) -> dict[str, Any]:
    """Record that RETRY was reached without executing a retry.

    Calls no Day 13 function, re-runs nothing, and deliberately leaves
    ``retries_used`` untouched.
    """
    state.node_calls.append(RETRY_PLACEHOLDER_KEY)
    state.control.warnings.setdefault(RETRY_PLACEHOLDER_KEY, []).append(
        RETRY_PLACEHOLDER_WARNING
    )
    return {"control": state.control, "node_calls": state.node_calls}
