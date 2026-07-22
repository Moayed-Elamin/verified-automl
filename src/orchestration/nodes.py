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

import pandas as pd

from src.eda.profile import profile_dataframe
from src.modeling.baseline import evaluate_dummy_baseline
from src.modeling.decision import decide_model_action
from src.modeling.evaluation import evaluate_predictions
from src.modeling.schemas import Decision, SearchConfig, SearchStatus
from src.modeling.search import run_model_search
from src.orchestration.graph_state import GraphState
from src.orchestration.state import OrchestrationStage, OrchestrationState
from src.preprocessing.pipeline import build_preprocessing_pipeline

RETRY_NODE = "retry"
# Warnings key retained from the Day 14C placeholder so existing readers of
# control.warnings keep finding retry history under the same key; only the
# node's behavior changed (it now executes a real retry).
RETRY_PLACEHOLDER_KEY = "retry_placeholder"


def _attempt_key(state: GraphState) -> str:
    """Name of the current attempt, used for artifact nesting and directories."""
    return f"attempt_{state.attempt}"


def _attempt_root(state: GraphState) -> Path:
    """Per-attempt artifact root, so attempts never collide on disk.

    Day 13 functions build their own layout beneath whatever root they are
    given; inserting one attempt segment above that keeps their path-writing
    logic untouched.
    """
    return Path(state.artifact_root) / _attempt_key(state)

# The single place stage succession is written down. Node bodies reference only
# their own stage, so adding or reordering a stage never edits a node function.
_STAGE_ORDER: tuple[OrchestrationStage, ...] = (
    OrchestrationStage.PROFILE,
    OrchestrationStage.FEATURE_ENGINEERING,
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


def feature_node(state: GraphState) -> dict[str, Any]:
    """Apply profile-flagged feature engineering to train and validation data."""
    stage = OrchestrationStage.FEATURE_ENGINEERING
    state.node_calls.append(stage.value)

    try:
        train = state.X_train.copy()
        validation = state.X_val.copy()
        common_columns = set(train.columns) & set(validation.columns)

        temporal_facts = state.profile.get("temporal_facts", {})
        date_like_columns = set(temporal_facts.get("datetime_columns", {}))
        date_like_columns.update(temporal_facts.get("parseable_date_columns", {}))

        recency_columns: list[str] = []
        for candidate in temporal_facts.get("recency_feature_candidates", []):
            column = candidate["column"]
            if (
                column in common_columns
                and column in date_like_columns
                and column not in recency_columns
            ):
                recency_columns.append(column)

        if recency_columns and state.reference_date is None:
            _record_errors(
                state.control,
                stage,
                [
                    "reference_date is required for feature_engineering when "
                    "recency-feature candidates are present."
                ],
            )
            return {"control": state.control, "node_calls": state.node_calls}

        profile_columns = state.profile["columns"]
        correlated_pairs: list[tuple[str, str]] = []
        columns_to_drop: set[str] = set()
        for pair in state.profile.get("high_correlation_pairs", []):
            column_a = pair["column_a"]
            column_b = pair["column_b"]
            if column_a not in common_columns or column_b not in common_columns:
                continue

            correlated_pairs.append((column_a, column_b))
            missing_a = profile_columns[column_a]["missing_count"]
            missing_b = profile_columns[column_b]["missing_count"]
            if missing_a > missing_b:
                columns_to_drop.add(column_a)
            elif missing_b > missing_a:
                columns_to_drop.add(column_b)
            else:
                columns_to_drop.add(min(column_a, column_b))

        conflicting_pairs = [
            (column_a, column_b)
            for column_a, column_b in correlated_pairs
            if column_a in columns_to_drop and column_b in columns_to_drop
        ]
        if conflicting_pairs:
            formatted = ", ".join(
                f"({column_a}, {column_b})" for column_a, column_b in conflicting_pairs
            )
            raise ValueError(
                "correlation pruning choices would drop both columns from "
                f"flagged pair(s): {formatted}"
            )

        if recency_columns:
            reference_date = pd.Timestamp(state.reference_date)
            if pd.isna(reference_date):
                raise ValueError("reference_date must be a valid date or datetime value")

            derived_names = {
                column: f"days_since_{column}" for column in recency_columns
            }
            collisions = sorted(
                derived
                for derived in derived_names.values()
                if derived in train.columns or derived in validation.columns
            )
            if collisions:
                raise ValueError(
                    "recency feature name(s) already exist: " + ", ".join(collisions)
                )

            for column, derived in derived_names.items():
                train[derived] = (
                    reference_date - pd.to_datetime(train[column], errors="coerce")
                ).dt.days
                validation[derived] = (
                    reference_date - pd.to_datetime(validation[column], errors="coerce")
                ).dt.days
            columns_to_drop.update(recency_columns)

        if columns_to_drop:
            ordered_drop = sorted(columns_to_drop)
            train = train.drop(columns=ordered_drop)
            validation = validation.drop(columns=ordered_drop)

        profile = profile_dataframe(train)
    except Exception as exc:  # noqa: BLE001
        _record_exception(state.control, stage, exc)
        return {"control": state.control, "node_calls": state.node_calls}

    state.X_train = train
    state.X_val = validation
    state.profile = profile
    if state.control.can_advance_from(stage):
        _advance(state.control, stage)
    return {
        "control": state.control,
        "X_train": train,
        "X_val": validation,
        "profile": profile,
        "node_calls": state.node_calls,
    }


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
            _attempt_root(state),
        )
    except Exception as exc:  # noqa: BLE001
        _record_exception(state.control, stage, exc)
        return {"control": state.control, "node_calls": state.node_calls}

    state.search_result = result
    _record_warnings(state.control, stage, result.warnings)
    _record_errors(state.control, stage, result.errors)

    # Exact field names from SearchResult, registered only when present, nested
    # one level deeper by attempt so no attempt overwrites another's evidence.
    paths: dict[str, str] = {}
    if result.prediction_artifact_path is not None:
        paths["prediction_artifact_path"] = str(result.prediction_artifact_path)
    if result.label_artifact_path is not None:
        paths["label_artifact_path"] = str(result.label_artifact_path)
    if paths:
        state.control.artifact_paths.setdefault(stage.value, {})[_attempt_key(state)] = paths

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
            _attempt_root(state),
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
    # mirroring scripts/run_day13_integration.py, nested by attempt like search.
    baseline_dir = (
        _attempt_root(state)
        / "agentic_automl"
        / "runs"
        / str(state.control.run_id)
        / "baseline"
    )
    state.control.artifact_paths.setdefault(stage.value, {})[_attempt_key(state)] = {
        "labels_path": str(baseline_dir / "baseline_validation_labels.npy"),
        "probabilities_path": str(baseline_dir / "baseline_validation_probabilities.npy"),
    }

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


def retry_node(state: GraphState) -> dict[str, Any]:
    """Consume one retry and prepare an escalated configuration for search.

    Calls no Day 13 function itself; it only prepares state so search_node runs
    again. This is the ONLY place in the codebase that increments
    ``retries_used``.
    """
    state.node_calls.append(RETRY_NODE)
    state.control.retries_used += 1
    state.attempt += 1

    # Escalation policy below is a placeholder proving the retry-loop mechanism,
    # not a considered modeling policy — the same status the narrow lrl1/small-
    # budget configs already hold in scripts/run_day13_integration.py and the
    # test fixtures ("intentionally small", integration_validation_only). A real
    # policy (which estimators, how much budget, informed by the failed
    # attempt's evidence) is future work.
    previous = state.search_config
    allowlist = list(previous.estimator_allowlist)
    if "rf" not in allowlist:
        allowlist.append("rf")
    state.search_config = SearchConfig(
        task=previous.task,
        primary_metric=previous.primary_metric,
        time_budget_seconds=previous.time_budget_seconds + 1.0,
        estimator_allowlist=allowlist,
        random_seed=previous.random_seed,
        run_id=previous.run_id,
    )

    state.control.warnings.setdefault(RETRY_PLACEHOLDER_KEY, []).append(
        "RETRY decision received: consumed one retry, escalated the search "
        f"configuration, and starting attempt {state.attempt}."
    )
    return {
        "control": state.control,
        "attempt": state.attempt,
        "search_config": state.search_config,
        "node_calls": state.node_calls,
    }
