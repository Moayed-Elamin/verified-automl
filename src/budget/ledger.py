"""Per-run artifact byte ledger with atomic reservations and terminal reserve.

The ledger bounds run-owned artifact bytes. Evidence is immutable once
written: over-quota runs terminate with recorded evidence, never by deleting
or rewriting existing artifacts. A fixed terminal-audit allowance inside the
quota keeps room for the final fixed-schema summary that records the
violation itself.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from src.budget.contracts import (
    TERMINAL_AUDIT_RESERVE_BYTES,
    BudgetViolation,
    BudgetViolationCode,
    RunBudgetExceededError,
)


class ArtifactLedger:
    """Thread-safe byte accounting for one run's owned artifacts."""

    def __init__(
        self,
        quota_bytes: int,
        *,
        terminal_reserve_bytes: int = TERMINAL_AUDIT_RESERVE_BYTES,
    ) -> None:
        quota = int(quota_bytes)
        reserve = int(terminal_reserve_bytes)
        if quota < 1:
            raise ValueError("quota_bytes must be a positive integer.")
        if reserve < 0:
            raise ValueError("terminal_reserve_bytes must be non-negative.")
        self.quota_bytes = quota
        # Clamp so a tiny quota still leaves room for ordinary writes.
        self.terminal_reserve_bytes = min(reserve, max(quota - 1, 0))
        self._lock = threading.Lock()
        self._committed = 0
        self._reserved = 0
        self._violations: list[BudgetViolation] = []

    # ------------------------------------------------------------------
    # Reservation protocol for payloads serialized before writing
    # ------------------------------------------------------------------

    def reserve(self, size_bytes: int, *, terminal: bool = False) -> int:
        """Atomically reserve bytes before a write, or raise with evidence.

        Ordinary reservations may not consume the terminal-audit allowance.
        A ``terminal`` reservation is never refused: the fixed allowance is
        sized for the final fixed-schema audit summary, and the record of a
        quota violation must always be persistable — even when uncontrolled
        inner writes already pushed the committed total past the quota.
        """
        size = int(size_bytes)
        if size < 0:
            raise ValueError("size_bytes must be non-negative.")
        with self._lock:
            if not terminal:
                ceiling = self.quota_bytes - self.terminal_reserve_bytes
                projected = self._committed + self._reserved + size
                if projected > ceiling:
                    violation = self._violation(size, ceiling)
                    self._violations.append(violation)
                    raise RunBudgetExceededError(violation)
            self._reserved += size
            return size

    def commit(self, reservation: int) -> None:
        """Convert a reservation into committed bytes after a durable write."""
        size = int(reservation)
        with self._lock:
            self._reserved -= size
            self._committed += size

    def release(self, reservation: int) -> None:
        """Return a reservation when persistence failed before commit."""
        size = int(reservation)
        with self._lock:
            self._reserved -= size

    # ------------------------------------------------------------------
    # Post-hoc accounting for files written by inner authorities
    # ------------------------------------------------------------------

    def charge_committed(self, size_bytes: int) -> BudgetViolation | None:
        """Account bytes already durably written by an inner authority.

        Day 13 functions write their own artifacts; those bytes are measured
        after the stage completes. Over-quota here records a violation for the
        next boundary check — the files already exist and are never deleted.
        """
        size = int(size_bytes)
        if size < 0:
            raise ValueError("size_bytes must be non-negative.")
        with self._lock:
            self._committed += size
            ceiling = self.quota_bytes - self.terminal_reserve_bytes
            if self._committed + self._reserved > ceiling:
                violation = self._violation(0, ceiling)
                self._violations.append(violation)
                return violation
            return None

    def charge_tree(self, root: Path, *, already_charged: int) -> int:
        """Charge the growth of a directory tree since the last measurement.

        Returns the new total size of the tree; the caller stores it and
        passes it back next time so bytes are charged exactly once.
        """
        total = 0
        root = Path(root)
        if root.exists():
            for path in root.rglob("*"):
                if path.is_file():
                    total += path.stat().st_size
        growth = total - int(already_charged)
        if growth > 0:
            self.charge_committed(growth)
        return total

    # ------------------------------------------------------------------
    # Evidence
    # ------------------------------------------------------------------

    @property
    def violated(self) -> bool:
        with self._lock:
            return bool(self._violations)

    def first_violation(self) -> BudgetViolation | None:
        with self._lock:
            return self._violations[0] if self._violations else None

    def raise_if_violated(self) -> None:
        violation = self.first_violation()
        if violation is not None:
            raise RunBudgetExceededError(violation)

    def snapshot(self) -> dict[str, Any]:
        """Strict-JSON-safe snapshot for persisted summaries."""
        with self._lock:
            return {
                "quota_bytes": self.quota_bytes,
                "terminal_reserve_bytes": self.terminal_reserve_bytes,
                "committed_bytes": self._committed,
                "reserved_bytes": self._reserved,
                "violated": bool(self._violations),
            }

    def _violation(self, requested: int, ceiling: int) -> BudgetViolation:
        return BudgetViolation(
            code=BudgetViolationCode.ARTIFACT_QUOTA_EXCEEDED,
            message=(
                f"Artifact quota of {self.quota_bytes} bytes exceeded: "
                f"{self._committed} committed + {self._reserved} reserved "
                f"+ {requested} requested exceeds the {ceiling}-byte ceiling."
            ),
            details={
                "quota_bytes": self.quota_bytes,
                "terminal_reserve_bytes": self.terminal_reserve_bytes,
                "committed_bytes": self._committed,
                "reserved_bytes": self._reserved,
                "requested_bytes": requested,
                "ceiling_bytes": ceiling,
            },
        )
