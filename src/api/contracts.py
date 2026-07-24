"""Typed HTTP request and response contracts for the local approval API.

These models are a transport boundary, not a policy boundary. They validate
only the *shape* of a request. Every *value* policy stays with the existing
authorities: ``_validate_run_id``, ``_validate_time_budget``,
``_validate_retry_budget``, and ``_validate_minimum_improvement`` in
``scripts.run_orchestration_graph``. ``RunRequest`` therefore declares no
value constraints, so an out-of-range budget reaches those helpers and is
reported as a 400 rather than being intercepted here as a 422.

``RunRequest`` deliberately carries no ``artifact_root``. The application
factory owns that path, so a client can never direct the pipeline to write
outside the root the operator chose.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from scripts.run_orchestration_graph import (
    DEFAULT_MINIMUM_IMPROVEMENT,
    DEFAULT_RETRY_BUDGET,
    DEFAULT_TIME_BUDGET_SECONDS,
)
from src.agents.approvals import ApprovalDecision


class RunStatus(str, Enum):
    """Lifecycle status of one API-managed run.

    The four terminal values reuse the exact strings of
    ``src.agents.approvals.ApprovalRunStatus``. ``RUNNING`` is API-only: it
    covers the window where the graph has been dispatched to a worker but has
    not yet reached an approval interrupt or a terminal event. The CLI has no
    representation for that window because it blocks straight through it.
    """

    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"


class RunRequest(BaseModel):
    """One request to start a tracked approval run.

    No field declares a value constraint. That is deliberate: the
    ``_validate_*`` helpers remain the single source of policy truth, so a
    malformed *type* is a 422 and an out-of-range *value* is a 400.
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS
    retry_budget: int = DEFAULT_RETRY_BUDGET
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT
    enable_mlflow: bool = False


class ApprovalRequestBody(BaseModel):
    """One human decision, echoing the identity of the pending request.

    ``extra="forbid"`` plus these four required fields mirror the strictness of
    ``src.agents.approvals.coerce_approval_response`` at the HTTP boundary, so
    an unknown or missing field is rejected before any run state is touched.

    ``attempt`` is the one constrained field. It is an echoed value rather than
    a policy input, so rejecting ``attempt < 1`` as a 422 is correct.
    """

    model_config = ConfigDict(extra="forbid")

    request_id: str
    run_id: str
    attempt: int = Field(ge=1)
    decision: ApprovalDecision


class RunErrorDetail(BaseModel):
    """An exception that escaped the session boundary on a worker thread."""

    type: str
    message: str


class RunStatusResponse(BaseModel):
    """Current lifecycle state of one run.

    ``approval_request`` is populated only while awaiting approval, and
    ``result`` only once terminal. A terminal run carries either ``result``
    (the graph produced a real outcome, including its own recorded failure) or
    ``error`` (an exception escaped the session), never both.
    """

    run_id: str
    status: RunStatus
    approval_request: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: RunErrorDetail | None = None


class HealthResponse(BaseModel):
    """Liveness probe plus the number of runs held in this process."""

    status: str
    run_count: int
