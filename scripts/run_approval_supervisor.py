"""Run the Day 20A supervisor with same-process human approval pauses."""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.types import Command

from scripts.run_orchestration_graph import (
    DEFAULT_MINIMUM_IMPROVEMENT,
    DEFAULT_RETRY_BUDGET,
    DEFAULT_TIME_BUDGET_SECONDS,
    ESTIMATOR_ALLOWLIST,
    RANDOM_SEED,
    TARGET_COLUMN,
    THRESHOLD,
    _assert_raw_features_are_target_free,
    _create_synthetic_dataset,
    _final_feature_columns,
    _jsonable,
    _split_synthetic_dataset,
    _validate_minimum_improvement,
    _validate_retry_budget,
    _validate_run_id,
    _validate_time_budget,
)
from src.agents.approvals import (
    APPROVAL_GATE_NODE,
    APPROVAL_REQUEST_NODE,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalResponse,
    ApprovalRunEvent,
    ApprovalRunStatus,
    ApprovalStatus,
    build_approval_audit,
    create_approval_checkpointer,
    validate_approval_response,
)
from src.agents.supervisor import (
    build_agent_handoff_audit,
    build_approval_supervisor_graph,
)
from src.budget.contracts import BudgetPolicy, RunBudgetExceededError
from src.budget.deadline import RUN_BUDGET_ERROR_KEY, RunDeadline
from src.budget.ledger import ArtifactLedger
from src.modeling.schemas import MetricName, SearchConfig
from src.orchestration.graph_state import GraphState
from src.orchestration.input_validation import validate_prepared_split
from src.orchestration.nodes import RETRY_NODE
from src.orchestration.state import OrchestrationStage, OrchestrationState

SUMMARY_FILENAME = "approval_summary.json"
_ATTEMPT_STAGE_NODES = (
    OrchestrationStage.SEARCH.value,
    OrchestrationStage.CANDIDATE_EVALUATION.value,
    OrchestrationStage.BASELINE_EVALUATION.value,
    OrchestrationStage.DECISION.value,
)


def _generate_run_id() -> str:
    return f"day20a-{uuid4().hex[:12]}"


def _summary_directory(artifact_root: Path, run_id: str) -> Path:
    return artifact_root / "agentic_automl" / "approval_runs" / run_id


def _run_directories(artifact_root: Path, run_id: str, retry_budget: int) -> list[Path]:
    directories = [_summary_directory(artifact_root, run_id)]
    directories.extend(
        artifact_root
        / f"attempt_{attempt}"
        / "agentic_automl"
        / "runs"
        / run_id
        for attempt in range(1, retry_budget + 2)
    )
    return directories


def _assert_run_is_new(artifact_root: Path, run_id: str, retry_budget: int) -> None:
    existing = [
        path
        for path in _run_directories(artifact_root, run_id, retry_budget)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(f"Run {run_id!r} already has artifacts at {existing[0]}.")


def _columns(frame: Any) -> list[str]:
    if frame is None or not hasattr(frame, "columns"):
        return []
    return [str(column) for column in frame.columns]


def _result_value(result: GraphState | Mapping[str, Any], key: str, default=None) -> Any:
    if isinstance(result, Mapping):
        return result.get(key, default)
    return getattr(result, key, default)


def _json_pointer_component(value: Any) -> str:
    return str(value).replace("~", "~0").replace("/", "~1")


def _reporting_safe_summary(
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Copy a summary, encoding non-finite numbers as null with an audit marker."""
    markers: list[dict[str, str]] = []

    def project(value: Any, path: str) -> Any:
        if isinstance(value, bool) or value is None or isinstance(value, str):
            return value
        if isinstance(value, Integral):
            return int(value)
        if isinstance(value, Real):
            numeric = float(value)
            if not math.isfinite(numeric):
                if math.isnan(numeric):
                    source_value = "NaN"
                elif numeric > 0:
                    source_value = "Infinity"
                else:
                    source_value = "-Infinity"
                markers.append(
                    {
                        "path": path or "/",
                        "reason": "non_finite_numeric",
                        "source_value": source_value,
                    }
                )
                return None
            return value.item() if hasattr(value, "item") else value
        if isinstance(value, Mapping):
            return {
                str(key): project(
                    item,
                    f"{path}/{_json_pointer_component(key)}",
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [
                project(item, f"{path}/{index}")
                for index, item in enumerate(value)
            ]
        converted = _jsonable(value)
        if converted is value:
            return value
        return project(converted, path)

    projected = project(dict(summary), "")
    projected["reporting_encoding"] = {"non_finite_fields": markers}
    json.dumps(projected, allow_nan=False)
    return projected


def _write_json_atomically(
    path: Path,
    payload: Mapping[str, Any],
    *,
    ledger: ArtifactLedger | None = None,
    terminal: bool = False,
) -> None:
    """Persist strict JSON without exposing a partial authoritative file.

    With a ledger, the serialized size is reserved atomically before the
    write and committed after it; a failed write releases the reservation.
    Terminal audit summaries draw on the ledger's terminal reserve so the
    quota violation itself can always be recorded.
    """
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    reservation: int | None = None
    if ledger is not None:
        reservation = ledger.reserve(
            len(serialized.encode("utf-8")), terminal=terminal
        )
    temporary_path = path.parent / f".{path.name}.tmp"
    try:
        temporary_path.write_text(serialized, encoding="utf-8")
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        if ledger is not None and reservation is not None:
            ledger.release(reservation)
        raise
    if ledger is not None and reservation is not None:
        ledger.commit(reservation)


def _string_paths(value: Any) -> list[str]:
    """Project arbitrary artifact evidence to a sorted list of string paths."""
    paths: list[str] = []
    if isinstance(value, Mapping):
        for item in value.values():
            paths.extend(_string_paths(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            paths.extend(_string_paths(item))
    elif isinstance(value, (str, Path)):
        paths.append(str(value))
    return sorted(set(paths))


class ApprovalSupervisorSession:
    """Own one checkpointer, compiled graph, and bounded approval run."""

    def __init__(
        self,
        *,
        artifact_root: Path,
        run_id: str,
        initial_state: GraphState,
        graph: Any,
        dataset_source: str = "deterministic_synthetic",
        budget_policy: BudgetPolicy | None = None,
        run_deadline: RunDeadline | None = None,
        artifact_ledger: ArtifactLedger | None = None,
    ) -> None:
        self.artifact_root = artifact_root
        self.run_id = run_id
        self.initial_state = initial_state
        self.graph = graph
        self.dataset_source = str(dataset_source)
        self.budget_policy = budget_policy
        self.run_deadline = run_deadline
        self.artifact_ledger = artifact_ledger
        self._tree_totals: dict[str, int] = {}
        self.config = {"configurable": {"thread_id": run_id}}
        self._raw_train_dimensions = [
            int(initial_state.X_train.shape[0]),
            int(initial_state.X_train.shape[1]),
        ]
        self._raw_validation_dimensions = [
            int(initial_state.X_val.shape[0]),
            int(initial_state.X_val.shape[1]),
        ]
        self._raw_train_columns = _columns(initial_state.X_train)
        self._raw_validation_columns = _columns(initial_state.X_val)
        self._started = False
        self._terminal = False
        self._runtime_warnings: list[str] = []
        self._attempt_records: dict[int, dict[str, Any]] = {}

    def start(self) -> ApprovalRunEvent:
        """Start once and return either the first interrupt or a terminal result."""
        if self._started:
            raise RuntimeError("approval session has already started.")
        self._started = True
        if self.run_deadline is not None:
            self.run_deadline.start()
        return self._invoke(self.initial_state)

    def resume(
        self, response: ApprovalResponse | Mapping[str, Any]
    ) -> ApprovalRunEvent:
        """Validate before consuming the pending LangGraph interrupt."""
        if not self._started:
            raise RuntimeError("approval session must be started before resume.")
        if self._terminal:
            raise RuntimeError("approval session has already terminated.")
        snapshot = self.graph.get_state(self.config)
        if APPROVAL_GATE_NODE not in snapshot.next:
            raise RuntimeError("approval session has no resumable approval interrupt.")
        values = snapshot.values
        pending = values.get("pending_approval")
        history = list(values.get("approval_history", []))
        validated = validate_approval_response(response, pending, history)
        # The clock counts active execution only: it paused at the interrupt
        # and resumes now that a validated response is being consumed.
        if self.run_deadline is not None:
            self.run_deadline.resume()
        return self._invoke(Command(resume=validated.to_dict()))

    def _charge_run_artifacts(self) -> Any:
        """Account bytes Day 13 stages wrote under this run's attempt trees.

        Inner authorities write their own files; growth is measured after
        each graph step and charged exactly once. Files are never deleted to
        recover quota — a violation terminates the run with evidence.
        """
        if self.artifact_ledger is None:
            return None
        retry_budget = int(self.initial_state.control.retry_budget)
        for attempt in range(1, retry_budget + 2):
            directory = (
                self.artifact_root
                / f"attempt_{attempt}"
                / "agentic_automl"
                / "runs"
                / self.run_id
            )
            key = str(directory)
            self._tree_totals[key] = self.artifact_ledger.charge_tree(
                directory, already_charged=self._tree_totals.get(key, 0)
            )
        return self.artifact_ledger.first_violation()

    def _budget_evidence_payload(self) -> dict[str, Any] | None:
        """Strict-JSON budget evidence for persisted summaries."""
        if (
            self.budget_policy is None
            and self.run_deadline is None
            and self.artifact_ledger is None
        ):
            return None
        return {
            "policy": (
                self.budget_policy.to_dict() if self.budget_policy is not None else None
            ),
            "deadline": (
                self.run_deadline.to_evidence()
                if self.run_deadline is not None
                else None
            ),
            "artifact_ledger": (
                self.artifact_ledger.snapshot()
                if self.artifact_ledger is not None
                else None
            ),
        }

    def _invoke(self, value: Any) -> ApprovalRunEvent:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = self.graph.invoke(value, config=self.config)
            except Exception as exc:  # noqa: BLE001 - persist terminal graph failures
                self._capture_warnings(caught)
                snapshot = self.graph.get_state(self.config)
                evidence = snapshot.values or self.initial_state
                return self._terminal_event(evidence, uncaught_exception=exc)
        self._capture_warnings(caught)

        ledger_violation = self._charge_run_artifacts()
        interrupts = result.get("__interrupt__", [])
        if interrupts:
            pending = result.get("pending_approval")
            if not isinstance(pending, ApprovalRequest):
                raise RuntimeError("interrupted graph did not retain a typed request.")
            if len(interrupts) != 1 or interrupts[0].value != pending.to_dict():
                raise RuntimeError("interrupt payload does not match pending approval.")
            if ledger_violation is not None:
                # Over quota while awaiting approval: terminate with evidence
                # instead of asking a human to authorize more spend.
                return self._terminal_event(
                    result,
                    uncaught_exception=RunBudgetExceededError(ledger_violation),
                )
            self._capture_attempt_records(result)
            if self.run_deadline is not None:
                self.run_deadline.pause()
            return ApprovalRunEvent(
                run_id=self.run_id,
                status=ApprovalRunStatus.AWAITING_APPROVAL,
                approval_request=pending,
            )
        if ledger_violation is not None:
            control = _result_value(result, "control")
            messages = control.error_state.setdefault(RUN_BUDGET_ERROR_KEY, [])
            if ledger_violation.message not in messages:
                messages.append(ledger_violation.message)
        return self._terminal_event(result)

    def _capture_warnings(self, caught: list[Any]) -> None:
        self._runtime_warnings = list(
            dict.fromkeys(
                [*self._runtime_warnings, *(str(item.message) for item in caught)]
            )
        )

    def _terminal_event(
        self,
        evidence: GraphState | Mapping[str, Any],
        *,
        uncaught_exception: Exception | None = None,
    ) -> ApprovalRunEvent:
        if self._terminal:
            raise RuntimeError("approval session attempted to finalize more than once.")
        if self.run_deadline is not None:
            self.run_deadline.pause()
        if isinstance(uncaught_exception, RunBudgetExceededError):
            # Guarantee the run_budget entry even when the raising superstep
            # was never checkpointed, so the summary always carries the code.
            try:
                control = _result_value(evidence, "control")
                messages = control.error_state.setdefault(RUN_BUDGET_ERROR_KEY, [])
                if str(uncaught_exception) not in messages:
                    messages.append(str(uncaught_exception))
            except Exception:  # noqa: BLE001 - evidence shape is untrusted here
                pass
        try:
            self._capture_attempt_records(
                evidence,
                uncaught_exception=uncaught_exception,
            )
            normal_summary = self._build_summary(
                evidence,
                uncaught_exception=uncaught_exception,
            )
            summary = _reporting_safe_summary(normal_summary)
        except Exception as summary_exception:  # noqa: BLE001 - terminal safety boundary
            summary = self._build_fallback_summary(
                evidence,
                uncaught_exception=uncaught_exception,
                summary_exception=summary_exception,
            )
        summary_dir = _summary_directory(self.artifact_root, self.run_id)
        summary_path = summary_dir / SUMMARY_FILENAME
        summary_dir.mkdir(parents=True, exist_ok=False)
        _write_json_atomically(
            summary_path, summary, ledger=self.artifact_ledger, terminal=True
        )
        self._terminal = True

        if summary["supervisor_status"] == "failed":
            status = ApprovalRunStatus.FAILED
        elif summary["approval_status"] == ApprovalStatus.REJECTED.value:
            status = ApprovalRunStatus.REJECTED
        else:
            status = ApprovalRunStatus.COMPLETED
        return ApprovalRunEvent(run_id=self.run_id, status=status, summary=summary)

    def _build_fallback_summary(
        self,
        evidence: GraphState | Mapping[str, Any],
        *,
        uncaught_exception: Exception | None,
        summary_exception: Exception,
    ) -> dict[str, Any]:
        """Build a fixed-schema summary with no metric-bearing evidence."""
        approval_status = "unknown"
        approval_request_count = 0
        approval_response_count = 0
        try:
            approval_audit = build_approval_audit(evidence)
            approval_status = approval_audit.status.value
            approval_request_count = int(len(approval_audit.records))
            approval_response_count = int(len(approval_audit.records))
        except Exception:  # noqa: BLE001 - fallback must remain independent
            pass

        retry_budget = int(self.initial_state.control.retry_budget)
        retries_used = 0
        retries_remaining = retry_budget
        current_stage = str(self.initial_state.control.current_stage.value)
        artifact_paths: list[str] = []
        try:
            control = _result_value(evidence, "control")
            current_stage = str(control.current_stage.value)
            retries_used = int(control.retries_used)
            retries_remaining = int(control.retries_remaining)
            artifact_paths = _string_paths(control.artifact_paths)
        except Exception:  # noqa: BLE001 - only safely project fixed fields
            pass

        summary_path = _summary_directory(self.artifact_root, self.run_id) / SUMMARY_FILENAME
        summary = {
            "run_id": self.run_id,
            "current_stage": current_stage,
            "final_decision": None,
            "supervisor_status": "failed",
            "execution_outcome": "summary_construction_failure",
            "degraded_summary": True,
            "approval_status": approval_status,
            "approval_request_count": approval_request_count,
            "approval_response_count": approval_response_count,
            "attempt_records": [],
            "uncaught_exception": (
                {
                    "type": type(uncaught_exception).__name__,
                    "message": str(uncaught_exception),
                }
                if uncaught_exception is not None
                else None
            ),
            "summary_construction_error": {
                "type": type(summary_exception).__name__,
                "message": str(summary_exception),
            },
            "retry_budget": retry_budget,
            "retries_used": retries_used,
            "retries_remaining": retries_remaining,
            "dataset": {
                "source": self.dataset_source,
                "target_column": TARGET_COLUMN,
                "train_dimensions": list(self._raw_train_dimensions),
                "validation_dimensions": list(self._raw_validation_dimensions),
                "train_feature_columns": list(self._raw_train_columns),
                "validation_feature_columns": list(self._raw_validation_columns),
            },
            "warnings": {},
            "runtime_warnings": [str(item) for item in self._runtime_warnings],
            "error_state": {},
            "artifact_paths": {"known": artifact_paths},
            "summary_artifact_path": str(summary_path),
            "reporting_encoding": {"non_finite_fields": []},
        }
        try:
            summary["budget_evidence"] = self._budget_evidence_payload()
        except Exception:  # noqa: BLE001 - fallback must remain independent
            summary["budget_evidence"] = None
        json.dumps(summary, allow_nan=False)
        return summary

    def _capture_attempt_records(
        self,
        evidence: GraphState | Mapping[str, Any],
        *,
        uncaught_exception: Exception | None = None,
    ) -> None:
        """Freeze evidence for approved attempts before mutable state advances."""
        control = _result_value(evidence, "control")
        node_calls = [str(item) for item in _result_value(evidence, "node_calls", [])]
        approval_history = list(_result_value(evidence, "approval_history", []))
        gate_indexes = [
            index
            for index, node_name in enumerate(node_calls)
            if node_name == APPROVAL_GATE_NODE
        ]

        for history_index, approval_record in enumerate(approval_history):
            attempt = int(approval_record.request.attempt)
            if (
                attempt in self._attempt_records
                or approval_record.status is not ApprovalStatus.APPROVED
                or history_index >= len(gate_indexes)
            ):
                continue

            start = gate_indexes[history_index] + 1
            end = len(node_calls)
            for index in range(start, len(node_calls)):
                if node_calls[index] in (
                    RETRY_NODE,
                    APPROVAL_REQUEST_NODE,
                    APPROVAL_GATE_NODE,
                ):
                    end = index
                    break
            attempt_calls = [
                node_name
                for node_name in node_calls[start:end]
                if node_name in _ATTEMPT_STAGE_NODES
            ]
            if not attempt_calls:
                continue

            stage_errors = {
                node_name: list(control.error_state[node_name])
                for node_name in attempt_calls
                if control.error_state.get(node_name)
            }
            attempt_key = f"attempt_{attempt}"
            artifact_paths = {
                stage: dict(control.artifact_paths.get(stage, {}).get(attempt_key, {}))
                for stage in (
                    OrchestrationStage.SEARCH.value,
                    OrchestrationStage.BASELINE_EVALUATION.value,
                )
                if control.artifact_paths.get(stage, {}).get(attempt_key)
            }
            search_result = _result_value(evidence, "search_result")
            candidate_evaluation = _result_value(evidence, "candidate_evaluation")
            baseline_result = _result_value(evidence, "baseline_result")
            decision_result = _result_value(evidence, "decision_result")

            search_available = (
                OrchestrationStage.SEARCH.value in attempt_calls
                and OrchestrationStage.SEARCH.value not in stage_errors
                and OrchestrationStage.SEARCH.value in artifact_paths
            )
            candidate_available = (
                OrchestrationStage.CANDIDATE_EVALUATION.value in attempt_calls
                and OrchestrationStage.CANDIDATE_EVALUATION.value not in stage_errors
                and OrchestrationStage.BASELINE_EVALUATION.value in attempt_calls
            )
            baseline_available = (
                OrchestrationStage.BASELINE_EVALUATION.value in attempt_calls
                and OrchestrationStage.BASELINE_EVALUATION.value not in stage_errors
                and OrchestrationStage.DECISION.value in attempt_calls
            )
            decision_available = (
                OrchestrationStage.DECISION.value in attempt_calls
                and OrchestrationStage.DECISION.value not in stage_errors
                and decision_result is not None
            )
            if uncaught_exception is not None:
                stage_errors.setdefault(
                    "uncaught_exception",
                    [
                        f"{type(uncaught_exception).__name__}: "
                        f"{str(uncaught_exception)}"
                    ],
                )

            record = {
                "attempt": attempt,
                "status": (
                    "failed"
                    if stage_errors or not decision_available
                    else "completed"
                ),
                "approval_status": approval_record.status,
                "search_configuration": (
                    approval_record.request.evidence.search_configuration
                ),
                "node_calls": attempt_calls,
                "search_result": search_result if search_available else None,
                "candidate_evaluation": (
                    candidate_evaluation if candidate_available else None
                ),
                "baseline_result": baseline_result if baseline_available else None,
                "decision_result": decision_result if decision_available else None,
                "warnings": (
                    {
                        OrchestrationStage.SEARCH.value: list(search_result.warnings)
                    }
                    if search_available and search_result.warnings
                    else {}
                ),
                "errors": stage_errors,
                "artifact_paths": artifact_paths,
            }
            self._attempt_records[attempt] = _jsonable(record)

    def _build_summary(
        self,
        evidence: GraphState | Mapping[str, Any],
        *,
        uncaught_exception: Exception | None,
    ) -> dict[str, Any]:
        control = _result_value(evidence, "control")
        audit = build_agent_handoff_audit(evidence)
        approval_audit = build_approval_audit(evidence)
        rejected = approval_audit.status is ApprovalStatus.REJECTED
        if uncaught_exception is not None:
            execution_outcome = "uncaught_exception"
            supervisor_status = "failed"
        elif control.error_state:
            execution_outcome = "node_recorded_failure"
            supervisor_status = "failed"
        elif rejected:
            execution_outcome = "approval_rejected"
            supervisor_status = "completed"
        else:
            execution_outcome = "completed"
            supervisor_status = audit.status

        X_train = _result_value(evidence, "X_train")
        X_val = _result_value(evidence, "X_val")
        preprocessor = _result_value(evidence, "preprocessor")
        search_config = _result_value(evidence, "search_config")
        search_result = _result_value(evidence, "search_result")
        summary_path = _summary_directory(self.artifact_root, self.run_id) / SUMMARY_FILENAME
        summary = {
            "run_id": self.run_id,
            "current_stage": control.current_stage,
            "final_decision": None if rejected or uncaught_exception else control.final_decision,
            "supervisor_status": supervisor_status,
            "execution_outcome": execution_outcome,
            "degraded_summary": False,
            "approval_status": approval_audit.status,
            "approval_audit": approval_audit,
            "approval_request_count": len(approval_audit.records),
            "approval_response_count": len(approval_audit.records),
            "attempt_records": [
                self._attempt_records[attempt]
                for attempt in sorted(self._attempt_records)
            ],
            "checkpoint": {
                "type": "InMemorySaver",
                "thread_id": self.run_id,
                "durable": False,
                "pending_state_persisted": False,
            },
            "uncaught_exception": (
                {
                    "type": type(uncaught_exception).__name__,
                    "message": str(uncaught_exception),
                }
                if uncaught_exception is not None
                else None
            ),
            "summary_construction_error": None,
            "agent_calls": audit.agent_calls,
            "attempt_count": _result_value(evidence, "attempt", 1),
            "retry_budget": control.retry_budget,
            "retries_used": control.retries_used,
            "retries_remaining": control.retries_remaining,
            "node_calls": _result_value(evidence, "node_calls", []),
            "supervisor_audit": audit,
            "dataset": {
                "source": self.dataset_source,
                "target_column": TARGET_COLUMN,
                "train_dimensions": self._raw_train_dimensions,
                "validation_dimensions": self._raw_validation_dimensions,
                "train_feature_columns": self._raw_train_columns,
                "validation_feature_columns": self._raw_validation_columns,
                "post_feature_engineering_columns": _columns(X_train),
                "post_feature_engineering_validation_columns": _columns(X_val),
                "final_model_feature_columns": (
                    _final_feature_columns(preprocessor)
                    if preprocessor is not None and search_result is not None
                    else []
                ),
            },
            "policy": {
                "primary_metric": MetricName.ROC_AUC,
                "threshold": THRESHOLD,
                "minimum_improvement": self.initial_state.minimum_improvement,
                "random_seed": RANDOM_SEED,
            },
            "search_configuration": search_config,
            "search_result": search_result,
            "candidate_evaluation": _result_value(evidence, "candidate_evaluation"),
            "baseline_result": _result_value(evidence, "baseline_result"),
            "decision_result": _result_value(evidence, "decision_result"),
            "error_state": control.error_state,
            "warnings": control.warnings,
            "runtime_warnings": self._runtime_warnings,
            "artifact_paths": control.artifact_paths,
            "summary_artifact_path": summary_path,
            "budget_evidence": self._budget_evidence_payload(),
        }
        return _jsonable(summary)


def _validated_session_parameters(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
) -> tuple[Path, str, float, int, float]:
    """Validate one approval-session request before graph construction."""
    candidate_run_id = _generate_run_id() if run_id is None else run_id
    resolved_run_id = _validate_run_id(candidate_run_id)
    budget = _validate_time_budget(time_budget_seconds)
    retries = _validate_retry_budget(retry_budget)
    improvement = _validate_minimum_improvement(minimum_improvement)
    artifact_root_path = Path(artifact_root)
    _assert_run_is_new(artifact_root_path, resolved_run_id, retries)
    return artifact_root_path, resolved_run_id, budget, retries, improvement


def _build_approval_supervisor_session(
    *,
    artifact_root: Path,
    run_id: str,
    time_budget_seconds: float,
    retry_budget: int,
    minimum_improvement: float,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    dataset_source: str,
    budget_policy: BudgetPolicy | None = None,
    run_deadline: RunDeadline | None = None,
) -> ApprovalSupervisorSession:
    """Build the shared Day 20A state and graph from an explicit split."""
    policy = budget_policy if budget_policy is not None else BudgetPolicy()
    deadline = (
        run_deadline
        if run_deadline is not None
        else RunDeadline(policy.run_deadline_seconds)
    )
    ledger = ArtifactLedger(policy.max_artifact_bytes)
    source = validate_prepared_split(
        X_train,
        y_train,
        X_val,
        y_val,
        dataset_source=dataset_source,
        target_column=TARGET_COLUMN,
        limits=policy,
    )
    _assert_raw_features_are_target_free(X_train, X_val)

    profile_frame = X_train.copy()
    profile_frame[TARGET_COLUMN] = y_train
    search_config = SearchConfig(
        primary_metric=MetricName.ROC_AUC,
        time_budget_seconds=time_budget_seconds,
        estimator_allowlist=ESTIMATOR_ALLOWLIST,
        random_seed=RANDOM_SEED,
        run_id=run_id,
    )
    state = GraphState(
        control=OrchestrationState(
            run_id=run_id,
            current_stage=OrchestrationStage.PROFILE,
            retry_budget=retry_budget,
        ),
        raw_df=profile_frame,
        target_col=TARGET_COLUMN,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        artifact_root=str(artifact_root),
        primary_metric=MetricName.ROC_AUC,
        minimum_improvement=minimum_improvement,
        threshold=THRESHOLD,
        random_seed=RANDOM_SEED,
        search_config=search_config,
    )
    checkpointer = create_approval_checkpointer()
    graph = build_approval_supervisor_graph(checkpointer, deadline=deadline)
    return ApprovalSupervisorSession(
        artifact_root=artifact_root,
        run_id=run_id,
        initial_state=state,
        graph=graph,
        dataset_source=source,
        budget_policy=policy,
        run_deadline=deadline,
        artifact_ledger=ledger,
    )


def create_approval_supervisor_session_from_split(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    *,
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
    dataset_source: str = "prepared_split",
    budget_policy: BudgetPolicy | None = None,
    run_deadline: RunDeadline | None = None,
) -> ApprovalSupervisorSession:
    """Create the Day 20A session from a caller-owned train/validation split."""
    root, resolved_run_id, budget, retries, improvement = (
        _validated_session_parameters(
            artifact_root=artifact_root,
            run_id=run_id,
            time_budget_seconds=time_budget_seconds,
            retry_budget=retry_budget,
            minimum_improvement=minimum_improvement,
        )
    )
    return _build_approval_supervisor_session(
        artifact_root=root,
        run_id=resolved_run_id,
        time_budget_seconds=budget,
        retry_budget=retries,
        minimum_improvement=improvement,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        dataset_source=dataset_source,
        budget_policy=budget_policy,
        run_deadline=run_deadline,
    )


def create_approval_supervisor_session(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
    budget_policy: BudgetPolicy | None = None,
    run_deadline: RunDeadline | None = None,
) -> ApprovalSupervisorSession:
    """Validate, prepare, and compile one same-process approval session."""
    root, resolved_run_id, budget, retries, improvement = (
        _validated_session_parameters(
            artifact_root=artifact_root,
            run_id=run_id,
            time_budget_seconds=time_budget_seconds,
            retry_budget=retry_budget,
            minimum_improvement=minimum_improvement,
        )
    )
    dataset = _create_synthetic_dataset()
    X_train, y_train, X_val, y_val = _split_synthetic_dataset(dataset)
    return _build_approval_supervisor_session(
        artifact_root=root,
        run_id=resolved_run_id,
        time_budget_seconds=budget,
        retry_budget=retries,
        minimum_improvement=improvement,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        dataset_source="deterministic_synthetic",
        budget_policy=budget_policy,
        run_deadline=run_deadline,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Day 20A supervisor with interactive approval."
    )
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--time-budget-seconds", type=float, default=DEFAULT_TIME_BUDGET_SECONDS
    )
    parser.add_argument("--retry-budget", type=int, default=DEFAULT_RETRY_BUDGET)
    parser.add_argument(
        "--minimum-improvement", type=float, default=DEFAULT_MINIMUM_IMPROVEMENT
    )
    return parser.parse_args()


def _prompt_for_decision() -> ApprovalDecision:
    while True:
        value = input("Approval decision [approve/reject]: ").strip().lower()
        try:
            return ApprovalDecision(value)
        except ValueError:
            print("Enter exactly 'approve' or 'reject'.")


def main() -> None:
    args = _parse_args()
    session = create_approval_supervisor_session(
        artifact_root=args.artifact_root,
        run_id=args.run_id,
        time_budget_seconds=args.time_budget_seconds,
        retry_budget=args.retry_budget,
        minimum_improvement=args.minimum_improvement,
    )
    event = session.start()
    while event.status is ApprovalRunStatus.AWAITING_APPROVAL:
        request = event.approval_request
        print(json.dumps(request.to_dict(), indent=2))
        event = session.resume(
            ApprovalResponse(
                request_id=request.request_id,
                run_id=request.run_id,
                attempt=request.attempt,
                decision=_prompt_for_decision(),
            )
        )
    print(json.dumps(event.summary, indent=2))


if __name__ == "__main__":
    main()
