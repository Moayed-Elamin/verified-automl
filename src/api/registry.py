"""In-process run registry and background execution for the approval API.

This module owns the lifecycle of API-managed runs. It is a transport-layer
concern only: it starts sessions, relays one already-validated approval, and
reports status. It computes no decision, metric, retry count, or approval
outcome. ``src.modeling.decision.decide_model_action`` remains the sole
decision authority, and the Day 20A/20B session objects remain unmodified.

Two properties of the existing system shape the design:

* The human-in-the-loop pause is a LangGraph ``interrupt()`` held in a
  process-local ``InMemorySaver``, so a session must stay alive in this process
  between ``start()`` and each ``resume()``. Runs are not durable: a restart
  loses every run that has not reached a terminal state.
* ``start()`` and ``resume()`` block on bounded model search, so they are
  dispatched to a worker thread and clients poll for status.

Approval responses are validated *synchronously*, before dispatch. The session
validates again internally, but by then a 202 has already been sent, so a stale
request identifier would surface as a failed run instead of a rejected request.

With ``enable_mlflow`` set, the tracker is constructed on a worker thread at
terminal time. Each run builds its own, and the tracking boundary already
converts every exception into a failed ``TrackingAudit``, so the blast radius
stays inside that run's tracking evidence.
"""

from __future__ import annotations

import copy
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.run_approval_supervisor import SUMMARY_FILENAME, _summary_directory
from scripts.run_tracked_approval_supervisor import (
    create_tracked_approval_supervisor_session,
)
from src.agents.approvals import (
    ApprovalDecision,
    ApprovalRecord,
    ApprovalRequest,
    ApprovalRunStatus,
    ApprovalStatus,
    validate_approval_response,
)
from src.api.contracts import (
    ApprovalRequestBody,
    RunErrorDetail,
    RunRequest,
    RunStatus,
    RunStatusResponse,
)

DEFAULT_MAX_WORKERS = 4
_START = "start"
_RESUME = "resume"
_TERMINAL_STATUSES = frozenset(
    {RunStatus.COMPLETED, RunStatus.REJECTED, RunStatus.FAILED}
)


class RegistryError(Exception):
    """Base class for every domain error the API translates to a status code."""


class RunNotFoundError(RegistryError):
    """No run with the requested identifier exists in this process."""


class RunConflictError(RegistryError):
    """The run exists but is not in a state that permits the request."""


class RunRequestError(RegistryError):
    """A run parameter was rejected by an existing validation authority."""


class SummaryNotReadyError(RegistryError):
    """The authoritative approval summary does not exist yet."""


@dataclass
class _RunRecord:
    """Mutable state for one run, guarded by its own lock.

    ``session`` is assigned once and never reassigned, so a worker may read it
    without the lock. Everything below it is guarded.

    The lock is re-entrant because a completion callback can fire in the
    dispatching thread when a worker finishes before ``submit`` returns.
    """

    run_id: str
    session: Any
    lock: threading.RLock
    status: RunStatus
    approval_request: ApprovalRequest | None = None
    approval_history: list[ApprovalRecord] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: RunErrorDetail | None = None
    future: Future | None = None


class RunRegistry:
    """Own every API-managed run, its lock, and the shared worker pool."""

    def __init__(
        self, *, artifact_root: Path, max_workers: int = DEFAULT_MAX_WORKERS
    ) -> None:
        self._artifact_root = Path(artifact_root)
        self._records: dict[str, _RunRecord] = {}
        self._lock = threading.Lock()
        self._closed = False
        # Spawns no threads until the first submit, so an unused app costs none.
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="automl-run"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_run(self, request: RunRequest) -> RunStatusResponse:
        """Create one session synchronously, then dispatch its first step.

        Session construction stays on the request thread so that the existing
        validation and duplicate-run errors map to a status code in this
        response rather than surfacing later as a failed run. Construction is
        cheap: a small synthetic frame plus a graph compile, no training.
        """
        with self._lock:
            if self._closed:
                raise RunConflictError("registry is shut down.")
            # Neither _assert_run_is_new nor the tracking-directory check can
            # see a run that has not reached a terminal state, because no
            # directory is created before then. This closes that window.
            if request.run_id is not None and request.run_id in self._records:
                raise RunConflictError(
                    f"Run {request.run_id!r} is already registered in this process."
                )
            try:
                session = create_tracked_approval_supervisor_session(
                    artifact_root=self._artifact_root,
                    run_id=request.run_id,
                    time_budget_seconds=request.time_budget_seconds,
                    retry_budget=request.retry_budget,
                    minimum_improvement=request.minimum_improvement,
                    enable_mlflow=request.enable_mlflow,
                )
            except FileExistsError as exc:
                raise RunConflictError(str(exc)) from exc
            except ValueError as exc:
                raise RunRequestError(str(exc)) from exc

            run_id = str(session.run_id)
            if run_id in self._records:
                raise RunConflictError(
                    f"Run {run_id!r} is already registered in this process."
                )
            record = _RunRecord(
                run_id=run_id,
                session=session,
                lock=threading.RLock(),
                status=RunStatus.RUNNING,
            )
            self._records[run_id] = record

            with record.lock:
                # Snapshot before dispatch: otherwise the worker may reach an
                # interrupt before this response is built, making the status a
                # race rather than a fact.
                snapshot = self._snapshot(record)
                self._dispatch(record, _START, None)
            return snapshot

    def get_run(self, run_id: str) -> RunStatusResponse:
        """Report one run's current lifecycle state."""
        record = self._record(run_id)
        with record.lock:
            return self._snapshot(record)

    def submit_approval(
        self, run_id: str, body: ApprovalRequestBody
    ) -> RunStatusResponse:
        """Validate one human decision, then dispatch the resume it authorizes.

        The whole critical section runs under the record lock. The guard is the
        ``awaiting_approval`` to ``running`` transition rather than a one-shot
        flag, because a RETRY decision legitimately reopens the gate for the
        next attempt.
        """
        record = self._record(run_id)
        with record.lock:
            if record.status is not RunStatus.AWAITING_APPROVAL:
                raise RunConflictError(
                    f"Run {run_id!r} is not awaiting approval "
                    f"(status={record.status.value})."
                )
            pending = record.approval_request
            try:
                validated = validate_approval_response(
                    body.model_dump(mode="json"),
                    pending,
                    record.approval_history,
                )
            except (ValueError, TypeError) as exc:
                raise RunConflictError(str(exc)) from exc

            status = (
                ApprovalStatus.APPROVED
                if validated.decision is ApprovalDecision.APPROVE
                else ApprovalStatus.REJECTED
            )
            record.approval_history.append(
                ApprovalRecord(request=pending, response=validated, status=status)
            )
            # Commit point. A concurrent approval now fails the status check
            # above, so exactly one caller ever reaches the dispatch below.
            record.approval_request = None
            record.status = RunStatus.RUNNING
            snapshot = self._snapshot(record)
            self._dispatch(record, _RESUME, validated)
            return snapshot

    def read_summary_bytes(self, run_id: str) -> bytes:
        """Return the persisted approval summary exactly as it was written.

        The bytes are served unchanged so the response is identical to the
        authoritative artifact. Re-encoding through a JSON response would
        silently rewrite its separators and indentation.
        """
        record = self._record(run_id)
        with record.lock:
            status = record.status
        if status not in _TERMINAL_STATUSES:
            raise SummaryNotReadyError(
                f"Run {run_id!r} has not produced a summary yet "
                f"(status={status.value})."
            )
        # Recomputed rather than read from the result, so it is available even
        # when an exception escaped the session and there is no result.
        path = _summary_directory(self._artifact_root, run_id) / SUMMARY_FILENAME
        if not path.is_file():
            raise SummaryNotReadyError(
                f"Run {run_id!r} terminated without a persisted summary at {path}."
            )
        return path.read_bytes()

    def run_count(self) -> int:
        """Number of runs held in this process."""
        with self._lock:
            return len(self._records)

    def shutdown(self, *, wait: bool = True) -> None:
        """Stop accepting work and join the worker pool. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        # Drops queued steps that never started; still joins in-flight ones.
        self._executor.shutdown(wait=wait, cancel_futures=True)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _record(self, run_id: str) -> _RunRecord:
        with self._lock:
            record = self._records.get(run_id)
        if record is None:
            raise RunNotFoundError(f"Run {run_id!r} does not exist.")
        return record

    def _snapshot(self, record: _RunRecord) -> RunStatusResponse:
        """Project one record. Callers must hold ``record.lock``."""
        return RunStatusResponse(
            run_id=record.run_id,
            status=record.status,
            approval_request=(
                record.approval_request.to_dict()
                if record.approval_request is not None
                else None
            ),
            result=copy.deepcopy(record.result),
            error=record.error,
        )

    def _dispatch(self, record: _RunRecord, step: str, response: Any) -> None:
        """Schedule one step. Callers must hold ``record.lock``."""
        try:
            future = self._executor.submit(self._execute, record, step, response)
        except RuntimeError as exc:
            # Never leave a record running with nothing scheduled.
            record.status = RunStatus.FAILED
            record.approval_request = None
            record.result = None
            record.error = _error_detail(exc)
            raise RunConflictError(str(exc)) from exc
        record.future = future
        # The record lock is re-entrant because this fires inline when the
        # worker has already finished.
        future.add_done_callback(lambda item: self._on_done(record, item))

    def _execute(self, record: _RunRecord, step: str, response: Any) -> None:
        """Run one session step on a worker thread and record its outcome."""
        try:
            if step == _START:
                event = record.session.start()
            else:
                event = record.session.resume(response)
        except Exception as exc:  # noqa: BLE001 - outer worker boundary
            self._record_failure(record, exc)
            return
        try:
            self._record_event(record, event)
        except Exception as exc:  # noqa: BLE001 - outer worker boundary
            self._record_failure(record, exc)

    def _record_event(self, record: _RunRecord, event: Any) -> None:
        """Record either a fresh approval interrupt or a terminal result.

        A graph failure the session already caught arrives here as an ordinary
        terminal event carrying a real result, so it is reported as ``failed``
        *with* a result and no error. Only an exception escaping the session
        produces the opposite shape.
        """
        if event.status is ApprovalRunStatus.AWAITING_APPROVAL:
            with record.lock:
                record.status = RunStatus.AWAITING_APPROVAL
                record.approval_request = event.approval_request
                record.error = None
            return
        payload = event.result.to_dict()
        with record.lock:
            record.status = RunStatus(event.status.value)
            record.approval_request = None
            record.result = payload
            record.error = None

    def _record_failure(self, record: _RunRecord, exc: BaseException) -> None:
        """Mark a run failed because an exception escaped the session."""
        detail = _error_detail(exc)
        with record.lock:
            record.status = RunStatus.FAILED
            record.approval_request = None
            record.result = None
            record.error = detail

    def _on_done(self, record: _RunRecord, future: Future) -> None:
        """Catch an exception that escaped the worker wrapper itself.

        Nothing ever calls ``future.result()``, so without this a failure here
        would be swallowed and the run would report ``running`` forever.
        """
        if future.cancelled():
            return
        if future.exception() is None:
            return
        with record.lock:
            if record.status is RunStatus.RUNNING:
                record.status = RunStatus.FAILED
                record.approval_request = None
                record.result = None
                record.error = RunErrorDetail(
                    type="RuntimeError", message="worker terminated abnormally."
                )


def _error_detail(exc: BaseException) -> RunErrorDetail:
    """Describe one exception, falling back to its type when it has no message."""
    return RunErrorDetail(
        type=type(exc).__name__, message=str(exc) or type(exc).__name__
    )
