"""Serializable contracts for deterministic role handoffs and supervisor audits."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral

from src.modeling.schemas import Decision, SerializableContract, coerce_enum
from src.orchestration.state import OrchestrationStage


class AgentRole(str, Enum):
    """Roles coordinated by the Day 18A supervisor."""

    DATA = "data_agent"
    FEATURE = "feature_agent"
    TRAINING = "training_agent"
    EVALUATION = "evaluation_agent"


class HandoffStatus(str, Enum):
    """Outcome of one role invocation."""

    COMPLETED = "completed"
    FAILED = "failed"


class SupervisorStatus(str, Enum):
    """Terminal interpretation of a supervisor graph result."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class AgentHandoff(SerializableContract):
    """Audit record reconstructed from one completed role invocation."""

    role: AgentRole | str
    run_id: str
    input_stage: OrchestrationStage | str
    output_stage: OrchestrationStage | str
    status: HandoffStatus | str
    attempt: int = 1
    evidence_keys: list[str] = field(default_factory=list)
    error_keys: list[str] = field(default_factory=list)
    decision: Decision | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", coerce_enum(self.role, AgentRole, "role"))
        object.__setattr__(
            self,
            "input_stage",
            coerce_enum(self.input_stage, OrchestrationStage, "input_stage"),
        )
        object.__setattr__(
            self,
            "output_stage",
            coerce_enum(self.output_stage, OrchestrationStage, "output_stage"),
        )
        object.__setattr__(
            self, "status", coerce_enum(self.status, HandoffStatus, "status")
        )
        if self.decision is not None:
            object.__setattr__(
                self, "decision", coerce_enum(self.decision, Decision, "decision")
            )
        if not str(self.run_id).strip():
            raise ValueError("run_id must not be empty.")
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, Integral):
            raise ValueError("attempt must be an integer greater than or equal to one.")
        if int(self.attempt) < 1:
            raise ValueError("attempt must be an integer greater than or equal to one.")
        object.__setattr__(self, "attempt", int(self.attempt))
        object.__setattr__(
            self, "evidence_keys", [str(item) for item in self.evidence_keys]
        )
        object.__setattr__(self, "error_keys", [str(item) for item in self.error_keys])


@dataclass(frozen=True)
class SupervisorAudit(SerializableContract):
    """JSON-safe audit projection built from the authoritative graph result."""

    run_id: str
    status: SupervisorStatus | str
    agent_calls: list[AgentRole | str] = field(default_factory=list)
    handoffs: list[AgentHandoff] = field(default_factory=list)
    retries_used: int = 0
    final_decision: Decision | str | None = None
    errors: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "status", coerce_enum(self.status, SupervisorStatus, "status")
        )
        normalized_calls = [
            coerce_enum(item, AgentRole, "agent_calls") for item in self.agent_calls
        ]
        object.__setattr__(self, "agent_calls", normalized_calls)
        if any(not isinstance(item, AgentHandoff) for item in self.handoffs):
            raise TypeError("handoffs must contain only AgentHandoff values.")
        if self.final_decision is not None:
            object.__setattr__(
                self,
                "final_decision",
                coerce_enum(self.final_decision, Decision, "final_decision"),
            )
        if not str(self.run_id).strip():
            raise ValueError("run_id must not be empty.")
        if isinstance(self.retries_used, bool) or not isinstance(
            self.retries_used, Integral
        ):
            raise ValueError("retries_used must be a non-negative integer.")
        if int(self.retries_used) < 0:
            raise ValueError("retries_used must be a non-negative integer.")
        object.__setattr__(self, "retries_used", int(self.retries_used))
        object.__setattr__(
            self,
            "errors",
            {
                str(key): [str(item) for item in values]
                for key, values in self.errors.items()
            },
        )
