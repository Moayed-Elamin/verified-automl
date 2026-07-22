"""End-to-end tests for the compiled-subgraph LangGraph supervisor."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
from langgraph.graph.state import CompiledStateGraph

from src.agents.contracts import (
    AgentHandoff,
    AgentRole,
    HandoffStatus,
    SupervisorAudit,
    SupervisorStatus,
)
from src.agents.supervisor import (
    SUPERVISOR_RECURSION_LIMIT,
    build_agent_handoff_audit,
    build_supervisor_graph,
)
from src.modeling.decision import decide_model_action as real_decide_model_action
from src.modeling.schemas import Decision, DecisionResult
from src.orchestration.graph import build_graph
from src.orchestration.nodes import RETRY_NODE
from src.orchestration.state import OrchestrationStage

from .conftest import make_graph_state


def _invoke(graph, state):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return graph.invoke(state)


def test_handoff_contract_is_json_safe_and_rejects_invalid_counts() -> None:
    handoff = AgentHandoff(
        role=AgentRole.DATA,
        run_id="contract-run",
        input_stage=OrchestrationStage.PROFILE,
        output_stage=OrchestrationStage.FEATURE_ENGINEERING,
        status=HandoffStatus.COMPLETED,
        evidence_keys=["profile"],
    )
    audit = SupervisorAudit(
        run_id="contract-run",
        status=SupervisorStatus.COMPLETED,
        agent_calls=[AgentRole.DATA],
        handoffs=[handoff],
    )

    assert json.loads(audit.to_json()) == audit.to_dict()
    assert audit.to_dict()["handoffs"][0]["role"] == "data_agent"
    with pytest.raises(ValueError, match="attempt"):
        AgentHandoff(
            role=AgentRole.DATA,
            run_id="contract-run",
            input_stage=OrchestrationStage.PROFILE,
            output_stage=OrchestrationStage.FEATURE_ENGINEERING,
            status=HandoffStatus.COMPLETED,
            attempt=1.5,
        )
    with pytest.raises(ValueError, match="retries_used"):
        SupervisorAudit(
            run_id="contract-run",
            status=SupervisorStatus.COMPLETED,
            retries_used=True,
        )


def test_supervisor_registers_four_real_compiled_subgraphs() -> None:
    subgraphs = dict(build_supervisor_graph().get_subgraphs())

    assert set(subgraphs) == {role.value for role in AgentRole}
    assert all(isinstance(graph, CompiledStateGraph) for graph in subgraphs.values())


def test_supervisor_runs_roles_in_order_and_preserves_evidence(
    separable_frame, tmp_path
) -> None:
    run_id = "supervisor-success"
    result = _invoke(
        build_supervisor_graph(),
        make_graph_state(separable_frame, str(tmp_path / "artifacts"), run_id),
    )
    control = result["control"]
    audit = build_agent_handoff_audit(result)

    assert control.current_stage is OrchestrationStage.FINALIZED
    assert control.final_decision is Decision.ACCEPT
    assert result["node_calls"] == [
        "profile",
        "feature_engineering",
        "preprocess",
        "search",
        "candidate_evaluation",
        "baseline_evaluation",
        "decision",
    ]
    assert audit.status is SupervisorStatus.COMPLETED
    assert audit.agent_calls == [
        AgentRole.DATA,
        AgentRole.FEATURE,
        AgentRole.TRAINING,
        AgentRole.EVALUATION,
    ]
    assert all(handoff.status is HandoffStatus.COMPLETED for handoff in audit.handoffs)
    assert audit.handoffs[-1].decision is Decision.ACCEPT
    assert result["search_result"].run_id == control.run_id == run_id
    assert result["candidate_evaluation"].valid
    assert result["baseline_result"].verified_metrics.valid
    assert result["decision_result"].decision is Decision.ACCEPT
    for attempts in control.artifact_paths.values():
        for paths in attempts.values():
            for artifact_path in paths.values():
                assert Path(artifact_path).exists()
                assert run_id in Path(artifact_path).parts
    json.dumps(audit.to_dict())


def test_retry_crosses_from_evaluation_back_to_training(
    separable_frame, tmp_path
) -> None:
    calls = 0

    def first_retry_then_real(
        candidate, baseline, primary_metric, minimum_improvement, retries_remaining
    ):
        nonlocal calls
        calls += 1
        if calls == 1:
            return DecisionResult(
                decision=Decision.RETRY,
                reason="forced RETRY to verify cross-role supervisor routing",
                candidate_metric=None,
                baseline_metric=None,
                minimum_improvement=minimum_improvement,
                retries_remaining=retries_remaining,
            )
        return real_decide_model_action(
            candidate,
            baseline,
            primary_metric,
            minimum_improvement,
            retries_remaining,
        )

    state = make_graph_state(
        separable_frame,
        str(tmp_path / "artifacts"),
        "supervisor-retry",
        retry_budget=1,
    )
    with patch(
        "src.orchestration.nodes.decide_model_action",
        side_effect=first_retry_then_real,
    ):
        result = _invoke(build_supervisor_graph(), state)

    audit = build_agent_handoff_audit(result)
    assert result["control"].final_decision is Decision.ACCEPT
    assert result["control"].retries_used == 1
    assert result["attempt"] == 2
    assert result["node_calls"].count(RETRY_NODE) == 1
    assert result["node_calls"].count("profile") == 1
    assert result["node_calls"].count("feature_engineering") == 1
    assert result["node_calls"].count("preprocess") == 1
    assert result["node_calls"].count("search") == 2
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
    assert set(result["control"].artifact_paths["search"]) == {
        "attempt_1",
        "attempt_2",
    }


def test_retry_exhaustion_remains_owned_by_decision_gate(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame,
        str(tmp_path / "artifacts"),
        "supervisor-exhaustion",
        minimum_improvement=0.99,
        retry_budget=1,
    )

    result = _invoke(build_supervisor_graph(), state)

    assert result["control"].final_decision is Decision.STOP
    assert result["control"].retries_used == 1
    assert result["decision_result"].decision is Decision.STOP
    assert "no retries remaining" in result["decision_result"].reason


def test_supervisor_terminates_safely_on_role_error(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame, str(tmp_path / "artifacts"), "supervisor-role-error"
    )
    with patch(
        "src.orchestration.nodes.profile_dataframe",
        side_effect=RuntimeError("forced profile failure"),
    ):
        result = _invoke(build_supervisor_graph(), state)

    audit = build_agent_handoff_audit(result)
    assert result["node_calls"] == ["profile"]
    assert result["control"].current_stage is OrchestrationStage.PROFILE
    assert result["control"].final_decision is None
    assert result["control"].error_state["profile"]
    assert audit.status is SupervisorStatus.FAILED
    assert audit.agent_calls == [AgentRole.DATA]
    assert audit.handoffs[0].status is HandoffStatus.FAILED
    assert audit.handoffs[0].error_keys == ["profile"]


def test_supervisor_rejects_run_id_mismatch_before_any_role(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame, str(tmp_path / "artifacts"), "supervisor-run-id"
    )
    state.search_config.run_id = "different-run-id"

    result = _invoke(build_supervisor_graph(), state)

    assert result["node_calls"] == []
    assert result["control"].final_decision is None
    assert "run_id mismatch" in result["control"].error_state["supervisor"][0]
    assert build_agent_handoff_audit(result).status is SupervisorStatus.FAILED


def test_supervisor_rejects_deferred_approval_stage(
    separable_frame, tmp_path
) -> None:
    state = make_graph_state(
        separable_frame, str(tmp_path / "artifacts"), "supervisor-approval"
    )
    state.control.current_stage = OrchestrationStage.AWAITING_APPROVAL

    result = _invoke(build_supervisor_graph(), state)

    assert result["node_calls"] == []
    assert result["control"].final_decision is None
    assert "not supported" in result["control"].error_state["supervisor"][0]
    assert build_agent_handoff_audit(result).status is SupervisorStatus.FAILED


def test_supervisor_matches_flat_graph_decision_and_verified_metrics(
    separable_frame, tmp_path
) -> None:
    flat_state = make_graph_state(
        separable_frame, str(tmp_path / "flat"), "flat-parity"
    )
    supervisor_state = make_graph_state(
        separable_frame, str(tmp_path / "supervisor"), "supervisor-parity"
    )

    flat_result = _invoke(build_graph(), flat_state)
    supervisor_result = _invoke(build_supervisor_graph(), supervisor_state)

    assert (
        supervisor_result["control"].final_decision
        is flat_result["control"].final_decision
    )
    supervisor_candidate = supervisor_result["candidate_evaluation"]
    flat_candidate = flat_result["candidate_evaluation"]
    assert supervisor_candidate.valid is flat_candidate.valid
    assert supervisor_candidate.roc_auc == flat_candidate.roc_auc
    assert supervisor_candidate.sample_count == flat_candidate.sample_count
    assert supervisor_candidate.threshold == flat_candidate.threshold
    assert (
        supervisor_result["baseline_result"].to_dict()
        == flat_result["baseline_result"].to_dict()
    )
    assert supervisor_result["search_config"].estimator_allowlist == ["lrl1"]


def test_supervisor_recursion_limit_is_explicit() -> None:
    graph = build_supervisor_graph()
    assert SUPERVISOR_RECURSION_LIMIT == 30
    assert graph.config["recursion_limit"] == SUPERVISOR_RECURSION_LIMIT
