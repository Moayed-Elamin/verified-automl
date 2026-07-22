"""Typed human-approval contracts and LangGraph gate nodes for Day 20A."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import interrupt

from src.modeling.schemas import Decision, SerializableContract, coerce_enum
from src.orchestration.state import OrchestrationStage

APPROVAL_REQUEST_NODE = "approval_request"
APPROVAL_GATE_NODE = "approval_gate"
_CHECKPOINT_ALLOWED_TYPES = [
    ("src.orchestration.state", "OrchestrationStage"),
    ("src.orchestration.state", "OrchestrationState"),
    ("src.modeling.schemas", "TaskType"),
    ("src.modeling.schemas", "MetricName"),
    ("src.modeling.schemas", "SearchStatus"),
    ("src.modeling.schemas", "BaselineType"),
    ("src.modeling.schemas", "Decision"),
    ("src.modeling.schemas", "SearchConfig"),
    ("src.modeling.schemas", "SearchResult"),
    ("src.modeling.schemas", "EvaluationResult"),
    ("src.modeling.schemas", "BaselineResult"),
    ("src.modeling.schemas", "DecisionResult"),
    ("src.agents.approvals", "ApprovalStatus"),
    ("src.agents.approvals", "ApprovalDecision"),
    ("src.agents.approvals", "ApprovalEvidence"),
    ("src.agents.approvals", "ApprovalRequest"),
    ("src.agents.approvals", "ApprovalResponse"),
    ("src.agents.approvals", "ApprovalRecord"),
]


class ApprovalDecision(str, Enum):
    """Human response to one bounded Training attempt."""

    APPROVE = "approve"
    REJECT = "reject"


class ApprovalStatus(str, Enum):
    """State of one approval request or aggregate approval audit."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ApprovalRunStatus(str, Enum):
    """Lifecycle status returned by the same-process session API."""

    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass(frozen=True)
class ApprovalEvidence(SerializableContract):
    """Compact evidence shown before authorizing bounded model search."""

    search_configuration: dict[str, Any]
    retries_used: int
    retries_remaining: int
    completed_node_calls: list[str] = field(default_factory=list)
    train_dimensions: list[int] = field(default_factory=list)
    validation_dimensions: list[int] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)
    warnings: dict[str, list[str]] = field(default_factory=dict)
    artifact_paths: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("retries_used", "retries_remaining"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
            object.__setattr__(self, name, int(value))
        object.__setattr__(
            self,
            "completed_node_calls",
            [str(item) for item in self.completed_node_calls],
        )
        object.__setattr__(
            self, "feature_columns", [str(item) for item in self.feature_columns]
        )
        for name in ("train_dimensions", "validation_dimensions"):
            dimensions = list(getattr(self, name))
            if dimensions and (
                len(dimensions) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, Integral)
                    or value < 0
                    for value in dimensions
                )
            ):
                raise ValueError(f"{name} must be empty or contain two dimensions.")
            object.__setattr__(self, name, [int(value) for value in dimensions])
        object.__setattr__(
            self,
            "warnings",
            {
                str(key): [str(message) for message in messages]
                for key, messages in self.warnings.items()
            },
        )
        for name in ("search_configuration", "artifact_paths"):
            copied = copy.deepcopy(getattr(self, name))
            try:
                json.dumps(copied)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{name} must be JSON-serializable.") from exc
            object.__setattr__(self, name, copied)


@dataclass(frozen=True)
class ApprovalRequest(SerializableContract):
    """One deterministic request to authorize a single Training attempt."""

    request_id: str
    run_id: str
    attempt: int
    current_stage: OrchestrationStage | str
    requested_action: str
    reason: str
    evidence: ApprovalEvidence
    status: ApprovalStatus | str = ApprovalStatus.PENDING

    def __post_init__(self) -> None:
        for name in ("request_id", "run_id", "requested_action", "reason"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"{name} must not be empty.")
            object.__setattr__(self, name, value)
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, Integral):
            raise ValueError("attempt must be an integer greater than or equal to one.")
        if int(self.attempt) < 1:
            raise ValueError("attempt must be an integer greater than or equal to one.")
        object.__setattr__(self, "attempt", int(self.attempt))
        object.__setattr__(
            self,
            "current_stage",
            coerce_enum(self.current_stage, OrchestrationStage, "current_stage"),
        )
        object.__setattr__(
            self, "status", coerce_enum(self.status, ApprovalStatus, "status")
        )
        if self.current_stage is not OrchestrationStage.AWAITING_APPROVAL:
            raise ValueError("approval requests must use awaiting_approval stage.")
        if self.status is not ApprovalStatus.PENDING:
            raise ValueError("new approval requests must have pending status.")
        if not isinstance(self.evidence, ApprovalEvidence):
            raise TypeError("evidence must be ApprovalEvidence.")


@dataclass(frozen=True)
class ApprovalResponse(SerializableContract):
    """Human decision bound to one exact approval request."""

    request_id: str
    run_id: str
    attempt: int
    decision: ApprovalDecision | str

    def __post_init__(self) -> None:
        for name in ("request_id", "run_id"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"{name} must not be empty.")
            object.__setattr__(self, name, value)
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, Integral):
            raise ValueError("attempt must be an integer greater than or equal to one.")
        if int(self.attempt) < 1:
            raise ValueError("attempt must be an integer greater than or equal to one.")
        object.__setattr__(self, "attempt", int(self.attempt))
        object.__setattr__(
            self,
            "decision",
            coerce_enum(self.decision, ApprovalDecision, "approval decision"),
        )


@dataclass(frozen=True)
class ApprovalRecord(SerializableContract):
    """Completed request/response pair retained in graph state."""

    request: ApprovalRequest
    response: ApprovalResponse
    status: ApprovalStatus | str

    def __post_init__(self) -> None:
        if not isinstance(self.request, ApprovalRequest):
            raise TypeError("request must be ApprovalRequest.")
        if not isinstance(self.response, ApprovalResponse):
            raise TypeError("response must be ApprovalResponse.")
        object.__setattr__(
            self, "status", coerce_enum(self.status, ApprovalStatus, "status")
        )
        expected = (
            ApprovalStatus.APPROVED
            if self.response.decision is ApprovalDecision.APPROVE
            else ApprovalStatus.REJECTED
        )
        if self.status is not expected:
            raise ValueError("record status must match the approval response.")


@dataclass(frozen=True)
class ApprovalAudit(SerializableContract):
    """Ordered approval history and optional currently pending request."""

    run_id: str
    status: ApprovalStatus | str
    records: list[ApprovalRecord] = field(default_factory=list)
    pending_request: ApprovalRequest | None = None

    def __post_init__(self) -> None:
        run_id = str(self.run_id).strip()
        if not run_id:
            raise ValueError("run_id must not be empty.")
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(
            self, "status", coerce_enum(self.status, ApprovalStatus, "status")
        )
        if any(not isinstance(item, ApprovalRecord) for item in self.records):
            raise TypeError("records must contain ApprovalRecord values.")
        if self.pending_request is not None and not isinstance(
            self.pending_request, ApprovalRequest
        ):
            raise TypeError("pending_request must be ApprovalRequest or None.")


@dataclass(frozen=True)
class ApprovalRunEvent(SerializableContract):
    """Public start/resume result for a same-process approval session."""

    run_id: str
    status: ApprovalRunStatus | str
    approval_request: ApprovalRequest | None = None
    summary: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        run_id = str(self.run_id).strip()
        if not run_id:
            raise ValueError("run_id must not be empty.")
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(
            self,
            "status",
            coerce_enum(self.status, ApprovalRunStatus, "run status"),
        )
        if self.status is ApprovalRunStatus.AWAITING_APPROVAL:
            if self.approval_request is None or self.summary is not None:
                raise ValueError("awaiting events require a request and no summary.")
        elif self.approval_request is not None or self.summary is None:
            raise ValueError("terminal events require a summary and no request.")
        if self.summary is not None:
            try:
                json.dumps(self.summary)
            except (TypeError, ValueError) as exc:
                raise TypeError("summary must be JSON-serializable.") from exc


def create_approval_checkpointer() -> InMemorySaver:
    """Create the trusted, process-local checkpointer required by GraphState."""
    serializer = JsonPlusSerializer(
        pickle_fallback=True,
        allowed_msgpack_modules=_CHECKPOINT_ALLOWED_TYPES,
    )
    return InMemorySaver(serde=serializer)


def _dimensions(value: Any) -> list[int]:
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) < 2:
        return []
    return [int(shape[0]), int(shape[1])]


def _columns(value: Any) -> list[str]:
    columns = getattr(value, "columns", None)
    if columns is None:
        return []
    return [str(item) for item in columns]


def _search_configuration(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    raise TypeError("search_config must be serializable for approval evidence.")


def build_approval_request(state: Any) -> ApprovalRequest:
    """Build a compact request from evidence already present before Training."""
    run_id = str(state.control.run_id)
    attempt = int(state.attempt)
    return ApprovalRequest(
        request_id=f"{run_id}:bounded_model_search:attempt_{attempt}",
        run_id=run_id,
        attempt=attempt,
        current_stage=OrchestrationStage.AWAITING_APPROVAL,
        requested_action="bounded_model_search",
        reason=f"Authorize bounded model search attempt {attempt}.",
        evidence=ApprovalEvidence(
            search_configuration=_search_configuration(state.search_config),
            retries_used=state.control.retries_used,
            retries_remaining=state.control.retries_remaining,
            completed_node_calls=list(state.node_calls),
            train_dimensions=_dimensions(state.X_train),
            validation_dimensions=_dimensions(state.X_val),
            feature_columns=_columns(state.X_train),
            warnings=state.control.warnings,
            artifact_paths=state.control.artifact_paths,
        ),
    )


def coerce_approval_response(value: ApprovalResponse | Mapping[str, Any]) -> ApprovalResponse:
    """Strictly parse a public response without accepting unknown fields."""
    if isinstance(value, ApprovalResponse):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("approval response must be ApprovalResponse or a mapping.")
    expected = {"request_id", "run_id", "attempt", "decision"}
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"approval response fields are invalid; missing={missing}, extra={extra}."
        )
    return ApprovalResponse(**dict(value))


def validate_approval_response(
    value: ApprovalResponse | Mapping[str, Any],
    pending_request: ApprovalRequest | None,
    history: list[ApprovalRecord],
) -> ApprovalResponse:
    """Validate one response before it is supplied to ``Command(resume=...)``."""
    response = coerce_approval_response(value)
    if any(item.request.request_id == response.request_id for item in history):
        raise ValueError(f"approval request {response.request_id!r} was already answered.")
    if pending_request is None:
        raise ValueError("no approval request is pending.")
    if response.run_id != pending_request.run_id:
        raise ValueError("approval response run_id does not match the pending request.")
    if response.request_id != pending_request.request_id:
        raise ValueError("approval response request_id is stale or mismatched.")
    if response.attempt != pending_request.attempt:
        raise ValueError("approval response attempt does not match the pending request.")
    return response


def approval_request_node(state: Any) -> dict[str, Any]:
    """Create one pending request after Feature or the existing retry node."""
    if state.pending_approval is not None:
        raise RuntimeError("cannot create an approval while another request is pending.")
    if any(item.request.attempt == state.attempt for item in state.approval_history):
        raise RuntimeError(f"attempt {state.attempt} already has an approval response.")
    valid_initial = state.control.current_stage is OrchestrationStage.SEARCH
    valid_retry = (
        state.control.current_stage is OrchestrationStage.DECISION
        and state.control.final_decision is Decision.RETRY
        and state.attempt > 1
    )
    if not (valid_initial or valid_retry):
        raise RuntimeError("approval can only be requested before bounded search.")

    state.node_calls.append(APPROVAL_REQUEST_NODE)
    state.control.current_stage = OrchestrationStage.AWAITING_APPROVAL
    state.pending_approval = build_approval_request(state)
    return {
        "control": state.control,
        "pending_approval": state.pending_approval,
        "node_calls": state.node_calls,
    }


def approval_gate_node(state: Any) -> dict[str, Any]:
    """Interrupt without side effects, then record one validated human response."""
    pending = state.pending_approval
    if pending is None:
        raise RuntimeError("approval gate requires a pending request.")

    raw_response = interrupt(pending.to_dict())
    response = validate_approval_response(
        raw_response,
        pending,
        state.approval_history,
    )
    status = (
        ApprovalStatus.APPROVED
        if response.decision is ApprovalDecision.APPROVE
        else ApprovalStatus.REJECTED
    )

    if state.control.final_decision is Decision.RETRY:
        # RETRY belongs to the completed prior attempt. Clear it before approved
        # retraining or approval-rejected termination; decision_node remains the
        # sole producer of ACCEPT, RETRY, and STOP.
        state.control.final_decision = None
    elif state.control.final_decision is not None:
        raise RuntimeError("approval gate received an authoritative terminal decision.")

    record = ApprovalRecord(request=pending, response=response, status=status)
    state.approval_history.append(record)
    state.pending_approval = None
    state.node_calls.append(APPROVAL_GATE_NODE)
    state.control.current_stage = (
        OrchestrationStage.SEARCH
        if status is ApprovalStatus.APPROVED
        else OrchestrationStage.FINALIZED
    )
    return {
        "control": state.control,
        "pending_approval": None,
        "approval_history": state.approval_history,
        "node_calls": state.node_calls,
    }


def route_after_approval_gate(state: Any) -> str:
    """Route an approved attempt to Training and a rejection to termination."""
    if not state.approval_history:
        raise RuntimeError("approval gate completed without an audit record.")
    if state.approval_history[-1].status is ApprovalStatus.APPROVED:
        return "training"
    return "end"


def build_approval_audit(state: Any) -> ApprovalAudit:
    """Project current approval state into one typed JSON-safe audit."""
    if isinstance(state, Mapping):
        control = state["control"]
        pending_approval = state.get("pending_approval")
        approval_history = list(state.get("approval_history", []))
    else:
        control = state.control
        pending_approval = state.pending_approval
        approval_history = list(state.approval_history)
    if pending_approval is not None:
        status = ApprovalStatus.PENDING
    elif approval_history:
        status = approval_history[-1].status
    else:
        status = ApprovalStatus.PENDING
    return ApprovalAudit(
        run_id=control.run_id,
        status=status,
        records=approval_history,
        pending_request=pending_approval,
    )
