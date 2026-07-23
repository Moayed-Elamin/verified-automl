"""Run the Day 20A supervisor with same-process human approval pauses."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Mapping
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
from src.modeling.schemas import MetricName, SearchConfig
from src.orchestration.graph_state import GraphState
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
    ) -> None:
        self.artifact_root = artifact_root
        self.run_id = run_id
        self.initial_state = initial_state
        self.graph = graph
        self.dataset_source = str(dataset_source)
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
        return self._invoke(Command(resume=validated.to_dict()))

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

        interrupts = result.get("__interrupt__", [])
        if interrupts:
            pending = result.get("pending_approval")
            if not isinstance(pending, ApprovalRequest):
                raise RuntimeError("interrupted graph did not retain a typed request.")
            if len(interrupts) != 1 or interrupts[0].value != pending.to_dict():
                raise RuntimeError("interrupt payload does not match pending approval.")
            self._capture_attempt_records(result)
            return ApprovalRunEvent(
                run_id=self.run_id,
                status=ApprovalRunStatus.AWAITING_APPROVAL,
                approval_request=pending,
            )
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
        self._capture_attempt_records(
            evidence,
            uncaught_exception=uncaught_exception,
        )
        summary = self._build_summary(evidence, uncaught_exception=uncaught_exception)
        summary_dir = _summary_directory(self.artifact_root, self.run_id)
        summary_path = summary_dir / SUMMARY_FILENAME
        summary_dir.mkdir(parents=True, exist_ok=False)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self._terminal = True

        if summary["supervisor_status"] == "failed":
            status = ApprovalRunStatus.FAILED
        elif summary["approval_status"] == ApprovalStatus.REJECTED.value:
            status = ApprovalRunStatus.REJECTED
        else:
            status = ApprovalRunStatus.COMPLETED
        return ApprovalRunEvent(run_id=self.run_id, status=status, summary=summary)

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
) -> ApprovalSupervisorSession:
    """Build the shared Day 20A state and graph from an explicit split."""
    source = str(dataset_source).strip()
    if not source:
        raise ValueError("dataset_source must not be empty.")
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
    graph = build_approval_supervisor_graph(checkpointer)
    return ApprovalSupervisorSession(
        artifact_root=artifact_root,
        run_id=run_id,
        initial_state=state,
        graph=graph,
        dataset_source=source,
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
    )


def create_approval_supervisor_session(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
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
