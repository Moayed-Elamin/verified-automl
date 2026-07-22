"""Contracts, graph routing, and authority tests for Day 20A approval."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from langgraph.types import Command

from scripts.run_day13_integration import _is_target_feature_name
from src.agents.approvals import (
    APPROVAL_GATE_NODE,
    APPROVAL_REQUEST_NODE,
    ApprovalDecision,
    ApprovalRecord,
    ApprovalRequest,
    ApprovalResponse,
    ApprovalStatus,
    approval_gate_node,
    create_approval_checkpointer,
    validate_approval_response,
)
from src.agents.contracts import AgentRole, SupervisorStatus
from src.agents.supervisor import (
    SUPERVISOR_RECURSION_LIMIT,
    build_agent_handoff_audit,
    build_approval_supervisor_graph,
)
from src.modeling.schemas import Decision
from src.orchestration.nodes import RETRY_NODE
from src.orchestration.state import OrchestrationStage, OrchestrationState

from .conftest import make_graph_state


def _response(request: ApprovalRequest, decision: str) -> ApprovalResponse:
    return ApprovalResponse(
        request_id=request.request_id,
        run_id=request.run_id,
        attempt=request.attempt,
        decision=decision,
    )


def _start_graph(state):
    graph = build_approval_supervisor_graph(create_approval_checkpointer())
    config = {"configurable": {"thread_id": state.control.run_id}}
    result = graph.invoke(state, config=config)
    return graph, config, result


def test_approval_supervisor_recursion_limit_is_explicit() -> None:
    graph = build_approval_supervisor_graph(create_approval_checkpointer())

    assert SUPERVISOR_RECURSION_LIMIT == 30
    assert graph.config["recursion_limit"] == SUPERVISOR_RECURSION_LIMIT


def test_first_interrupt_contains_typed_compact_evidence(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame,
        str(tmp_path / "artifacts"),
        "approval-interrupt",
    )
    graph, config, result = _start_graph(state)

    request = result["pending_approval"]
    assert isinstance(request, ApprovalRequest)
    assert result["control"].current_stage is OrchestrationStage.AWAITING_APPROVAL
    assert request.request_id == (
        "approval-interrupt:bounded_model_search:attempt_1"
    )
    assert request.status is ApprovalStatus.PENDING
    assert request.evidence.search_configuration["run_id"] == "approval-interrupt"
    assert request.evidence.completed_node_calls == [
        "profile",
        "feature_engineering",
        "preprocess",
        APPROVAL_REQUEST_NODE,
    ]
    assert request.evidence.train_dimensions[0] > 0
    assert request.evidence.validation_dimensions[0] > 0
    assert not any(
        _is_target_feature_name(name) for name in request.evidence.feature_columns
    )
    assert "raw_df" not in request.to_dict()
    assert "preprocessor" not in request.to_dict()
    assert result["node_calls"].count("search") == 0
    assert graph.get_state(config).next == (APPROVAL_GATE_NODE,)
    assert result["__interrupt__"][0].value == request.to_dict()
    json.dumps(request.to_dict())


def test_direct_command_rejection_terminates_without_training_or_evaluation(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame,
        str(tmp_path / "artifacts"),
        "approval-reject",
    )
    graph, config, first = _start_graph(state)
    request = first["pending_approval"]

    result = graph.invoke(
        Command(resume=_response(request, "reject").to_dict()),
        config=config,
    )
    audit = build_agent_handoff_audit(result)

    assert result["control"].current_stage is OrchestrationStage.FINALIZED
    assert result["control"].final_decision is None
    assert result["node_calls"] == [
        "profile",
        "feature_engineering",
        "preprocess",
        APPROVAL_REQUEST_NODE,
        APPROVAL_GATE_NODE,
    ]
    assert not {"search", "candidate_evaluation", "baseline_evaluation", "decision"}.intersection(
        result["node_calls"]
    )
    assert audit.status is SupervisorStatus.COMPLETED
    assert audit.agent_calls == [AgentRole.DATA, AgentRole.FEATURE]
    assert result["approval_history"][0].status is ApprovalStatus.REJECTED


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda value: value.pop("decision"), "fields are invalid"),
        (lambda value: value.update({"extra": True}), "fields are invalid"),
        (lambda value: value.update({"run_id": "wrong-run"}), "run_id"),
        (lambda value: value.update({"request_id": "stale"}), "stale or mismatched"),
        (lambda value: value.update({"attempt": 2}), "attempt"),
        (lambda value: value.update({"decision": "maybe"}), "approval decision"),
    ],
)
def test_response_validation_rejects_malformed_or_mismatched_values(
    separable_frame, tmp_path, mutation, error
) -> None:
    state = make_graph_state(
        separable_frame,
        str(tmp_path / "artifacts"),
        "approval-invalid",
    )
    _graph, _config, result = _start_graph(state)
    request = result["pending_approval"]
    value = _response(request, "approve").to_dict()
    mutation(value)

    with pytest.raises((TypeError, ValueError), match=error):
        validate_approval_response(value, request, [])


def test_duplicate_response_is_rejected() -> None:
    control = OrchestrationState(
        run_id="approval-duplicate",
        current_stage=OrchestrationStage.AWAITING_APPROVAL,
    )
    state = type("ApprovalState", (), {})()
    state.control = control
    state.attempt = 1
    state.search_config = {
        "run_id": control.run_id,
        "time_budget_seconds": 1.0,
        "estimator_allowlist": ["lrl1"],
    }
    state.node_calls = []
    state.X_train = None
    state.X_val = None
    from src.agents.approvals import build_approval_request

    request = build_approval_request(state)
    response = _response(request, "approve")
    record = ApprovalRecord(request, response, ApprovalStatus.APPROVED)
    with pytest.raises(ValueError, match="already answered"):
        validate_approval_response(response, request, [record])


def test_approval_gate_is_the_single_clearer_of_prior_retry_marker(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame,
        str(tmp_path / "artifacts"),
        "approval-clear-retry",
        retry_budget=1,
        retries_used=1,
    )
    state.attempt = 2
    state.control.current_stage = OrchestrationStage.AWAITING_APPROVAL
    state.control.final_decision = Decision.RETRY
    from src.agents.approvals import build_approval_request

    state.pending_approval = build_approval_request(state)
    response = _response(state.pending_approval, "approve")
    with patch("src.agents.approvals.interrupt", return_value=response.to_dict()):
        approval_gate_node(state)

    assert state.control.final_decision is None
    assert state.control.current_stage is OrchestrationStage.SEARCH
    assert state.approval_history[-1].status is ApprovalStatus.APPROVED


def test_handoff_segmentation_skips_approval_nodes_and_preserves_retry_order() -> None:
    control = OrchestrationState(
        run_id="approval-audit",
        current_stage=OrchestrationStage.FINALIZED,
        retry_budget=1,
        retries_used=1,
        final_decision=Decision.ACCEPT,
    )
    result = {
        "control": control,
        "node_calls": [
            "profile",
            "feature_engineering",
            "preprocess",
            APPROVAL_REQUEST_NODE,
            APPROVAL_GATE_NODE,
            "search",
            "candidate_evaluation",
            "baseline_evaluation",
            "decision",
            RETRY_NODE,
            APPROVAL_REQUEST_NODE,
            APPROVAL_GATE_NODE,
            "search",
            "candidate_evaluation",
            "baseline_evaluation",
            "decision",
        ],
    }

    audit = build_agent_handoff_audit(result)

    assert audit.agent_calls == [
        AgentRole.DATA,
        AgentRole.FEATURE,
        AgentRole.TRAINING,
        AgentRole.EVALUATION,
        AgentRole.TRAINING,
        AgentRole.EVALUATION,
    ]
    assert audit.handoffs[3].decision is Decision.RETRY
    assert audit.handoffs[4].attempt == 2
    assert audit.handoffs[5].decision is Decision.ACCEPT
    assert all(
        APPROVAL_REQUEST_NODE not in handoff.evidence_keys
        and APPROVAL_GATE_NODE not in handoff.evidence_keys
        for handoff in audit.handoffs
    )
