"""Orchestration control state.

This module holds the run-level control record described in
``reports/agentic_automl/day14a_orchestration_contract.md``. It contains no
graph nodes, no routing or stage-order logic, no retry execution, and no
persistence code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.modeling.schemas import Decision, SerializableContract, coerce_enum


class OrchestrationStage(str, Enum):
    """Stages a run may occupy, as fixed by the Day 14A contract."""

    PROFILE = "profile"
    FEATURE_ENGINEERING = "feature_engineering"
    PREPROCESS = "preprocess"
    SEARCH = "search"
    CANDIDATE_EVALUATION = "candidate_evaluation"
    BASELINE_EVALUATION = "baseline_evaluation"
    DECISION = "decision"
    AWAITING_APPROVAL = "awaiting_approval"
    FINALIZED = "finalized"


@dataclass
class OrchestrationState(SerializableContract):
    """Control record for one orchestration run.

    Typed modeling results such as ``SearchResult`` remain the source of truth
    at stage boundaries; their fields are not flattened into this record.
    """

    run_id: str
    current_stage: OrchestrationStage
    error_state: dict[str, list[str]] = field(default_factory=dict)
    warnings: dict[str, list[str]] = field(default_factory=dict)
    retry_budget: int = 0
    retries_used: int = 0
    # Value shape varies per stage: either dict[str, str] directly (field name
    # to path), or dict[str, dict[str, str]] nested by attempt for stages that
    # can run more than once (search, baseline_evaluation). Serialization is
    # unaffected: _jsonable already recurses to any depth.
    artifact_paths: dict[str, dict[str, Any]] = field(default_factory=dict)
    final_decision: Decision | None = None

    def __post_init__(self) -> None:
        if self.retry_budget < 0:
            raise ValueError("retry_budget must be non-negative.")
        if self.retries_used < 0:
            raise ValueError("retries_used must be non-negative.")
        if self.retries_used > self.retry_budget:
            raise ValueError(
                "retries_used must not exceed retry_budget "
                f"(got retries_used={self.retries_used}, retry_budget={self.retry_budget})."
            )
        if self.final_decision is not None:
            self.final_decision = coerce_enum(self.final_decision, Decision, "final_decision")

    @property
    def retries_remaining(self) -> int:
        """Remaining retries, derived rather than stored as a second field."""
        return self.retry_budget - self.retries_used

    def can_advance_from(self, stage: OrchestrationStage) -> bool:
        """Report whether the named stage's own error record permits advancing.

        This checks only that stage's entry in ``error_state``. It encodes no
        knowledge of pipeline stage order.
        """
        return not self.error_state.get(stage.value)
