"""Cooperative active-execution deadline for one orchestration run.

The clock counts only active execution: it pauses while a run is parked at a
human-approval interrupt and resumes when a validated response is consumed.
Enforcement is cooperative — checks run at stage boundaries, so a single
blocking stage or SDK call can overrun before the next check. Python cannot
interrupt a blocking call on a worker thread; subprocess isolation is the
escalation path if hard enforcement is ever required.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from src.budget.contracts import (
    BudgetViolation,
    BudgetViolationCode,
    RunBudgetExceededError,
)

RUN_BUDGET_ERROR_KEY = "run_budget"


class RunDeadline:
    """Monotonic, pausable active-time deadline. Thread-safe."""

    def __init__(
        self,
        limit_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        limit = float(limit_seconds)
        if not limit > 0:
            raise ValueError("limit_seconds must be positive.")
        self.limit_seconds = limit
        self._clock = clock
        self._lock = threading.Lock()
        self._active_since: float | None = None
        self._consumed = 0.0
        self._started = False

    def start(self) -> None:
        """Start (or restart after pause) counting active time. Idempotent."""
        with self._lock:
            self._started = True
            if self._active_since is None:
                self._active_since = self._clock()

    def pause(self) -> None:
        """Stop the clock while awaiting human input. Idempotent."""
        with self._lock:
            if self._active_since is not None:
                self._consumed += self._clock() - self._active_since
                self._active_since = None

    def resume(self) -> None:
        """Resume after a validated approval response was consumed."""
        self.start()

    def elapsed_active_seconds(self) -> float:
        with self._lock:
            running = (
                self._clock() - self._active_since
                if self._active_since is not None
                else 0.0
            )
            return self._consumed + running

    def remaining_seconds(self) -> float:
        return self.limit_seconds - self.elapsed_active_seconds()

    def expired(self) -> bool:
        return self._started and self.elapsed_active_seconds() > self.limit_seconds

    def to_evidence(self) -> dict[str, Any]:
        """Strict-JSON-safe snapshot for persisted summaries."""
        return {
            "limit_seconds": self.limit_seconds,
            "elapsed_active_seconds": round(self.elapsed_active_seconds(), 6),
            "expired": self.expired(),
        }

    def violation(self, *, boundary: str) -> BudgetViolation:
        return BudgetViolation(
            code=BudgetViolationCode.RUN_DEADLINE_EXCEEDED,
            message=(
                f"Run deadline of {self.limit_seconds:g}s exceeded after "
                f"{self.elapsed_active_seconds():.3f}s of active execution "
                f"at boundary {boundary!r}."
            ),
            details={"boundary": boundary, **self.to_evidence()},
        )

    def raise_if_expired(self, *, boundary: str) -> None:
        if self.expired():
            raise RunBudgetExceededError(self.violation(boundary=boundary))
