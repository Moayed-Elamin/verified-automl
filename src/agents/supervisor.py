"""Parent LangGraph supervisor for the four compiled deterministic roles."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agents.approvals import (
    APPROVAL_GATE_NODE,
    APPROVAL_REQUEST_NODE,
    ApprovalStatus,
    approval_gate_node,
    approval_request_node,
    route_after_approval_gate,
)
from src.agents.contracts import (
    AgentHandoff,
    AgentRole,
    HandoffStatus,
    SupervisorAudit,
    SupervisorStatus,
)
from src.agents.subgraphs import (
    build_data_subgraph,
    build_evaluation_subgraph,
    build_feature_subgraph,
    build_training_subgraph,
)
from src.budget.contracts import RunBudgetExceededError
from src.budget.deadline import RUN_BUDGET_ERROR_KEY, RunDeadline
from src.modeling.schemas import Decision
from src.orchestration.graph_state import GraphState
from src.orchestration.nodes import RETRY_NODE, retry_node
from src.orchestration.state import OrchestrationStage

SUPERVISOR_NODE = "supervisor"
SUPERVISOR_ERROR_KEY = "supervisor"
SUPERVISOR_RECURSION_LIMIT = 30


def _record_run_budget_error(state: GraphState, deadline: RunDeadline, boundary: str) -> None:
    """Record the deadline violation once under the run_budget error key."""
    if RUN_BUDGET_ERROR_KEY not in state.control.error_state:
        violation = deadline.violation(boundary=boundary)
        state.control.error_state[RUN_BUDGET_ERROR_KEY] = [violation.message]


def _with_deadline_checks(node_name: str, target: Any, deadline: RunDeadline | None):
    """Wrap one node with cooperative pre- and post-stage deadline checks.

    Enforcement is cooperative: a blocking stage can overrun before its
    post-check runs; subprocess isolation is the escalation path. The
    supervisor node itself never raises — once the violation is recorded, its
    error-state routing already terminates the run gracefully, which preserves
    an authoritatively produced decision. Every other node refuses to start
    after expiry.
    """
    if deadline is None:
        return target
    invoke = target.invoke if hasattr(target, "invoke") else target

    def bounded(state: GraphState) -> Any:
        if deadline.expired():
            _record_run_budget_error(state, deadline, f"before {node_name}")
            if node_name != SUPERVISOR_NODE:
                raise RunBudgetExceededError(
                    deadline.violation(boundary=f"before {node_name}")
                )
        result = invoke(state)
        if deadline.expired():
            # Evidence the stage already produced is preserved; the recorded
            # error terminates the run at the next supervisor routing step.
            _record_run_budget_error(state, deadline, f"after {node_name}")
        return result

    return bounded

_ROLE_BY_NODE = {
    "profile": AgentRole.DATA,
    "feature_engineering": AgentRole.FEATURE,
    "preprocess": AgentRole.FEATURE,
    "search": AgentRole.TRAINING,
    "candidate_evaluation": AgentRole.EVALUATION,
    "baseline_evaluation": AgentRole.EVALUATION,
    "decision": AgentRole.EVALUATION,
}

_STAGE_BY_NODE = {
    node_name: OrchestrationStage(node_name) for node_name in _ROLE_BY_NODE
}

_EVIDENCE_BY_NODE = {
    "profile": ["profile"],
    "feature_engineering": ["profile", "X_train", "X_val"],
    "preprocess": ["preprocessor", "preprocessing_decisions"],
    "search": ["search_result", "artifact_paths.search"],
    "candidate_evaluation": ["candidate_evaluation"],
    "baseline_evaluation": ["baseline_result", "artifact_paths.baseline_evaluation"],
    "decision": ["decision_result", "final_decision"],
}


def _record_supervisor_error(state: GraphState, message: str) -> None:
    """Record a supervisor-owned invariant failure once."""
    messages = state.control.error_state.setdefault(SUPERVISOR_ERROR_KEY, [])
    if message not in messages:
        messages.append(message)


def _supervisor_node(state: GraphState) -> dict[str, Any]:
    """Validate shared authority facts without running any role-owned work."""
    run_id = str(state.control.run_id)
    config_run_id = getattr(state.search_config, "run_id", None)
    if config_run_id is None:
        _record_supervisor_error(state, "search_config must expose a run_id.")
    elif str(config_run_id) != run_id:
        _record_supervisor_error(
            state,
            f"run_id mismatch: control={run_id!r}, search_config={config_run_id!r}.",
        )

    if state.search_result is not None and str(state.search_result.run_id) != run_id:
        _record_supervisor_error(
            state,
            "run_id mismatch: search_result does not match orchestration control.",
        )

    if state.control.current_stage is OrchestrationStage.AWAITING_APPROVAL:
        _record_supervisor_error(
            state, "awaiting_approval is not supported by the Day 18A supervisor."
        )
    return {"control": state.control}


def route_from_supervisor(state: GraphState) -> str:
    """Route solely from authoritative stage, error, and decision evidence."""
    if state.control.error_state:
        return "end"

    stage = state.control.current_stage
    if stage is OrchestrationStage.PROFILE:
        return AgentRole.DATA.value
    if stage in (
        OrchestrationStage.FEATURE_ENGINEERING,
        OrchestrationStage.PREPROCESS,
    ):
        return AgentRole.FEATURE.value
    if stage is OrchestrationStage.SEARCH:
        return AgentRole.TRAINING.value
    if stage in (
        OrchestrationStage.CANDIDATE_EVALUATION,
        OrchestrationStage.BASELINE_EVALUATION,
    ):
        return AgentRole.EVALUATION.value
    if stage is OrchestrationStage.DECISION:
        if state.control.final_decision is Decision.RETRY:
            return RETRY_NODE
        if state.control.final_decision in (Decision.ACCEPT, Decision.STOP):
            return "end"
        return AgentRole.EVALUATION.value
    return "end"


def _route_from_approval_supervisor(state: GraphState) -> str:
    """Insert approval only at the Training entry stage."""
    route = route_from_supervisor(state)
    if route == AgentRole.TRAINING.value:
        return APPROVAL_REQUEST_NODE
    return route


def _compile_supervisor_graph(
    *,
    checkpointer=None,
    require_approval: bool = False,
    deadline: RunDeadline | None = None,
):
    """Compile the shared supervisor topology with optional Training approval."""
    builder = StateGraph(GraphState)

    def add_bounded(node_name: str, target: Any) -> None:
        builder.add_node(node_name, _with_deadline_checks(node_name, target, deadline))

    add_bounded(SUPERVISOR_NODE, _supervisor_node)
    add_bounded(AgentRole.DATA.value, build_data_subgraph())
    add_bounded(AgentRole.FEATURE.value, build_feature_subgraph())
    add_bounded(AgentRole.TRAINING.value, build_training_subgraph())
    add_bounded(AgentRole.EVALUATION.value, build_evaluation_subgraph())
    add_bounded(RETRY_NODE, retry_node)
    if require_approval:
        add_bounded(APPROVAL_REQUEST_NODE, approval_request_node)
        add_bounded(APPROVAL_GATE_NODE, approval_gate_node)

    builder.add_edge(START, SUPERVISOR_NODE)
    builder.add_conditional_edges(
        SUPERVISOR_NODE,
        _route_from_approval_supervisor if require_approval else route_from_supervisor,
        {
            AgentRole.DATA.value: AgentRole.DATA.value,
            AgentRole.FEATURE.value: AgentRole.FEATURE.value,
            **(
                {APPROVAL_REQUEST_NODE: APPROVAL_REQUEST_NODE}
                if require_approval
                else {AgentRole.TRAINING.value: AgentRole.TRAINING.value}
            ),
            AgentRole.EVALUATION.value: AgentRole.EVALUATION.value,
            RETRY_NODE: RETRY_NODE,
            "end": END,
        },
    )
    builder.add_edge(AgentRole.DATA.value, SUPERVISOR_NODE)
    builder.add_edge(AgentRole.FEATURE.value, SUPERVISOR_NODE)
    builder.add_edge(AgentRole.TRAINING.value, SUPERVISOR_NODE)
    builder.add_edge(AgentRole.EVALUATION.value, SUPERVISOR_NODE)
    if require_approval:
        builder.add_edge(RETRY_NODE, APPROVAL_REQUEST_NODE)
        builder.add_edge(APPROVAL_REQUEST_NODE, APPROVAL_GATE_NODE)
        builder.add_conditional_edges(
            APPROVAL_GATE_NODE,
            route_after_approval_gate,
            {"training": AgentRole.TRAINING.value, "end": END},
        )
    else:
        builder.add_edge(RETRY_NODE, AgentRole.TRAINING.value)

    return builder.compile(checkpointer=checkpointer).with_config(
        recursion_limit=SUPERVISOR_RECURSION_LIMIT
    )


def build_supervisor_graph(deadline: RunDeadline | None = None):
    """Compile the original parent graph without human approval."""
    return _compile_supervisor_graph(deadline=deadline)


def build_approval_supervisor_graph(checkpointer, deadline: RunDeadline | None = None):
    """Compile the parent graph with approval before every Training attempt."""
    if checkpointer is None:
        raise ValueError("approval supervisor requires a checkpointer.")
    return _compile_supervisor_graph(
        checkpointer=checkpointer,
        require_approval=True,
        deadline=deadline,
    )


def _result_value(result: GraphState | Mapping[str, Any], key: str) -> Any:
    if isinstance(result, Mapping):
        return result[key]
    return getattr(result, key)


def _optional_result_value(
    result: GraphState | Mapping[str, Any], key: str, default: Any
) -> Any:
    if isinstance(result, Mapping):
        return result.get(key, default)
    return getattr(result, key, default)


def _segment_calls(node_calls: list[str]) -> list[tuple[AgentRole, int, list[str], bool]]:
    """Group deterministic node calls into role invocations and attempts."""
    segments: list[tuple[AgentRole, int, list[str], bool]] = []
    attempt = 1
    index = 0
    while index < len(node_calls):
        node_name = node_calls[index]
        if node_name == RETRY_NODE:
            attempt += 1
            index += 1
            continue
        role = _ROLE_BY_NODE.get(node_name)
        if role is None:
            index += 1
            continue

        calls: list[str] = []
        while index < len(node_calls) and _ROLE_BY_NODE.get(node_calls[index]) is role:
            calls.append(node_calls[index])
            index += 1
        followed_by_retry = index < len(node_calls) and node_calls[index] == RETRY_NODE
        segments.append((role, attempt, calls, followed_by_retry))
    return segments


def _output_stage(
    role: AgentRole,
    calls: list[str],
    error_keys: list[str],
    followed_by_retry: bool,
    final_stage: OrchestrationStage,
) -> OrchestrationStage:
    if error_keys:
        return OrchestrationStage(error_keys[0])
    if role is AgentRole.DATA:
        return OrchestrationStage.FEATURE_ENGINEERING
    if role is AgentRole.FEATURE:
        return OrchestrationStage.SEARCH
    if role is AgentRole.TRAINING:
        return OrchestrationStage.CANDIDATE_EVALUATION
    if followed_by_retry:
        return OrchestrationStage.DECISION
    if "decision" in calls:
        return final_stage
    return _STAGE_BY_NODE[calls[-1]]


def build_agent_handoff_audit(
    result: GraphState | Mapping[str, Any],
) -> SupervisorAudit:
    """Reconstruct typed role handoffs from authoritative graph evidence."""
    control = _result_value(result, "control")
    node_calls = [str(item) for item in _result_value(result, "node_calls")]
    segments = _segment_calls(node_calls)
    handoffs: list[AgentHandoff] = []

    for role, attempt, calls, followed_by_retry in segments:
        error_keys = [
            node_name for node_name in calls if control.error_state.get(node_name)
        ]
        evidence_keys = [
            evidence
            for node_name in calls
            if node_name not in error_keys
            for evidence in _EVIDENCE_BY_NODE[node_name]
        ]
        decision = None
        if role is AgentRole.EVALUATION and "decision" in calls:
            decision = Decision.RETRY if followed_by_retry else control.final_decision
        handoffs.append(
            AgentHandoff(
                role=role,
                run_id=control.run_id,
                input_stage=_STAGE_BY_NODE[calls[0]],
                output_stage=_output_stage(
                    role,
                    calls,
                    error_keys,
                    followed_by_retry,
                    control.current_stage,
                ),
                status=(
                    HandoffStatus.FAILED if error_keys else HandoffStatus.COMPLETED
                ),
                attempt=attempt,
                evidence_keys=list(dict.fromkeys(evidence_keys)),
                error_keys=error_keys,
                decision=decision,
            )
        )

    if control.error_state:
        status = SupervisorStatus.FAILED
    elif (
        control.current_stage is OrchestrationStage.FINALIZED
        and control.final_decision in (Decision.ACCEPT, Decision.STOP)
    ):
        status = SupervisorStatus.COMPLETED
    elif (
        control.current_stage is OrchestrationStage.FINALIZED
        and control.final_decision is None
        and _optional_result_value(result, "approval_history", [])
        and _optional_result_value(result, "approval_history", [])[-1].status
        is ApprovalStatus.REJECTED
    ):
        status = SupervisorStatus.COMPLETED
    else:
        status = SupervisorStatus.RUNNING

    return SupervisorAudit(
        run_id=control.run_id,
        status=status,
        agent_calls=[role for role, _attempt, _calls, _retry in segments],
        handoffs=handoffs,
        retries_used=control.retries_used,
        final_decision=control.final_decision,
        errors=control.error_state,
    )
