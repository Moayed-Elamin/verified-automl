"""Tests for the Day 14A orchestration control state."""

from __future__ import annotations

import json
from dataclasses import fields

import pytest

from src.modeling.schemas import Decision
from src.orchestration.state import OrchestrationStage, OrchestrationState


def test_stage_members_and_values() -> None:
    assert [stage.name for stage in OrchestrationStage] == [
        "PROFILE",
        "FEATURE_ENGINEERING",
        "PREPROCESS",
        "SEARCH",
        "CANDIDATE_EVALUATION",
        "BASELINE_EVALUATION",
        "DECISION",
        "AWAITING_APPROVAL",
        "FINALIZED",
    ]
    assert all(stage.value == stage.name.lower() for stage in OrchestrationStage)
    assert OrchestrationStage.SEARCH == "search"


def test_minimal_construction_defaults() -> None:
    state = OrchestrationState(run_id="run-1", current_stage=OrchestrationStage.PROFILE)

    assert state.run_id == "run-1"
    assert state.current_stage is OrchestrationStage.PROFILE
    assert state.error_state == {}
    assert state.warnings == {}
    assert state.retry_budget == 0
    assert state.retries_used == 0
    assert state.artifact_paths == {}
    assert state.final_decision is None


def test_declared_fields_match_contract() -> None:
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


def test_default_containers_are_not_shared() -> None:
    first = OrchestrationState(run_id="a", current_stage=OrchestrationStage.PROFILE)
    second = OrchestrationState(run_id="b", current_stage=OrchestrationStage.PROFILE)
    first.error_state["search"] = ["boom"]

    assert second.error_state == {}


def test_rejects_retries_used_above_budget() -> None:
    with pytest.raises(ValueError, match="retries_used must not exceed retry_budget"):
        OrchestrationState(
            run_id="run-1",
            current_stage=OrchestrationStage.SEARCH,
            retry_budget=2,
            retries_used=3,
        )


def test_rejects_negative_retries_used() -> None:
    with pytest.raises(ValueError, match="retries_used must be non-negative"):
        OrchestrationState(
            run_id="run-1",
            current_stage=OrchestrationStage.SEARCH,
            retry_budget=2,
            retries_used=-1,
        )


def test_rejects_negative_retry_budget() -> None:
    with pytest.raises(ValueError, match="retry_budget must be non-negative"):
        OrchestrationState(
            run_id="run-1",
            current_stage=OrchestrationStage.SEARCH,
            retry_budget=-1,
        )


def test_retries_remaining_is_derived() -> None:
    state = OrchestrationState(
        run_id="run-1",
        current_stage=OrchestrationStage.DECISION,
        retry_budget=3,
        retries_used=1,
    )

    assert state.retries_remaining == 2

    state.retries_used = 3
    assert state.retries_remaining == 0


def test_retries_remaining_is_not_a_settable_field() -> None:
    state = OrchestrationState(
        run_id="run-1",
        current_stage=OrchestrationStage.DECISION,
        retry_budget=3,
        retries_used=1,
    )

    assert "retries_remaining" not in {item.name for item in fields(OrchestrationState)}
    with pytest.raises(AttributeError):
        state.retries_remaining = 99  # type: ignore[misc]

    with pytest.raises(TypeError):
        OrchestrationState(  # type: ignore[call-arg]
            run_id="run-1",
            current_stage=OrchestrationStage.DECISION,
            retries_remaining=2,
        )


def test_final_decision_accepts_enum_string_or_none() -> None:
    accepted = OrchestrationState(
        run_id="run-1",
        current_stage=OrchestrationStage.FINALIZED,
        final_decision=Decision.ACCEPT,
    )
    coerced = OrchestrationState(
        run_id="run-2",
        current_stage=OrchestrationStage.FINALIZED,
        final_decision="STOP",
    )
    undecided = OrchestrationState(
        run_id="run-3",
        current_stage=OrchestrationStage.DECISION,
    )

    assert accepted.final_decision is Decision.ACCEPT
    assert coerced.final_decision is Decision.STOP
    assert undecided.final_decision is None


def test_final_decision_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="Unsupported final_decision"):
        OrchestrationState(
            run_id="run-1",
            current_stage=OrchestrationStage.FINALIZED,
            final_decision="MAYBE",
        )


def test_can_advance_when_stage_entry_absent_or_empty() -> None:
    state = OrchestrationState(
        run_id="run-1",
        current_stage=OrchestrationStage.SEARCH,
        error_state={"search": []},
    )

    assert state.can_advance_from(OrchestrationStage.SEARCH) is True
    assert state.can_advance_from(OrchestrationStage.PROFILE) is True


def test_cannot_advance_when_stage_entry_non_empty() -> None:
    state = OrchestrationState(
        run_id="run-1",
        current_stage=OrchestrationStage.SEARCH,
        error_state={"search": ["search failed"]},
    )

    assert state.can_advance_from(OrchestrationStage.SEARCH) is False


def test_can_advance_ignores_other_stages_errors() -> None:
    state = OrchestrationState(
        run_id="run-1",
        current_stage=OrchestrationStage.CANDIDATE_EVALUATION,
        error_state={"search": ["search failed"]},
    )

    assert state.can_advance_from(OrchestrationStage.CANDIDATE_EVALUATION) is True


def test_stage_errors_persist_when_a_later_stage_succeeds() -> None:
    """Errors are retained per stage, not replaced by a terminal-only record."""
    state = OrchestrationState(
        run_id="run-1",
        current_stage=OrchestrationStage.SEARCH,
        retry_budget=1,
    )

    state.error_state["search"] = ["estimator raised on fold 2"]
    assert state.can_advance_from(OrchestrationStage.SEARCH) is False

    # A later stage completes cleanly and records an empty error list.
    state.error_state["candidate_evaluation"] = []
    state.current_stage = OrchestrationStage.BASELINE_EVALUATION

    assert state.error_state["search"] == ["estimator raised on fold 2"]
    assert state.error_state["candidate_evaluation"] == []
    assert state.can_advance_from(OrchestrationStage.CANDIDATE_EVALUATION) is True
    assert state.can_advance_from(OrchestrationStage.SEARCH) is False


def test_nested_artifact_paths_and_warnings_do_not_collide() -> None:
    state = OrchestrationState(
        run_id="run-1",
        current_stage=OrchestrationStage.BASELINE_EVALUATION,
        artifact_paths={
            "search": {
                "prediction_artifact_path": "runs/run-1/search/predictions.npy",
                "label_artifact_path": "runs/run-1/search/labels.npy",
            },
            "baseline_evaluation": {
                "labels_path": "runs/run-1/baseline/baseline_validation_labels.npy",
                "probabilities_path": (
                    "runs/run-1/baseline/baseline_validation_probabilities.npy"
                ),
            },
        },
        warnings={
            "profile": ["high-cardinality column detected"],
            "search": ["estimator deprecation notice"],
        },
    )

    assert (
        state.artifact_paths["search"]["prediction_artifact_path"]
        == "runs/run-1/search/predictions.npy"
    )
    assert (
        state.artifact_paths["baseline_evaluation"]["labels_path"]
        == "runs/run-1/baseline/baseline_validation_labels.npy"
    )
    assert "labels_path" not in state.artifact_paths["search"]
    assert state.warnings["profile"] == ["high-cardinality column detected"]
    assert state.warnings["search"] == ["estimator deprecation notice"]


def test_to_dict_is_json_serializable_with_plain_stage_value() -> None:
    state = OrchestrationState(
        run_id="run-1",
        current_stage=OrchestrationStage.FINALIZED,
        error_state={"search": ["boom"]},
        warnings={"profile": ["heads up"]},
        retry_budget=2,
        retries_used=1,
        artifact_paths={"search": {"label_artifact_path": "runs/run-1/search/labels.npy"}},
        final_decision="ACCEPT",
    )

    payload = state.to_dict()
    encoded = json.dumps(payload)

    assert payload["current_stage"] == "finalized"
    assert not isinstance(payload["current_stage"], OrchestrationStage)
    assert not isinstance(payload["final_decision"], Decision)
    assert json.loads(encoded) == {
        "run_id": "run-1",
        "current_stage": "finalized",
        "error_state": {"search": ["boom"]},
        "warnings": {"profile": ["heads up"]},
        "retry_budget": 2,
        "retries_used": 1,
        "artifact_paths": {"search": {"label_artifact_path": "runs/run-1/search/labels.npy"}},
        "final_decision": "ACCEPT",
    }
    assert "retries_remaining" not in payload
