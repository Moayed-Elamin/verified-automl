"""Observational scenario execution and invariant evaluation for Day 21A."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from langgraph.errors import GraphRecursionError

from scripts.run_approval_supervisor import (
    create_approval_supervisor_session_from_split,
)
from scripts.run_day13_integration import _is_target_feature_name
from src.adversarial.contracts import (
    AdversarialScenario,
    InvariantName,
    InvariantResult,
    InvariantStatus,
    ObservedError,
    ObservedWeakness,
    ScenarioOutcome,
    ScenarioResult,
)
from src.adversarial.scenarios import ScenarioData, build_scenario_data
from src.agents.approvals import ApprovalDecision, ApprovalResponse, ApprovalRunStatus

SessionFactory = Callable[..., Any]


class ApprovalLoopLimitError(RuntimeError):
    """Raised when the harness observes more approval pauses than policy permits."""


def _flatten_paths(value: Any) -> list[str]:
    if isinstance(value, Mapping):
        paths: list[str] = []
        for item in value.values():
            paths.extend(_flatten_paths(item))
        return paths
    if isinstance(value, (list, tuple)):
        paths = []
        for item in value:
            paths.extend(_flatten_paths(item))
        return paths
    return [str(value)] if isinstance(value, (str, Path)) else []


def _files_under(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(str(path) for path in root.rglob("*") if path.is_file())


def _inside_root(path: str, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def _summary_outcome(summary: Mapping[str, Any]) -> ScenarioOutcome:
    outcome = summary.get("execution_outcome")
    if outcome == "completed":
        return ScenarioOutcome.COMPLETED
    if outcome == "node_recorded_failure":
        return ScenarioOutcome.NODE_RECORDED_FAILURE
    if outcome == "uncaught_exception":
        exception = summary.get("uncaught_exception") or {}
        if exception.get("type") == GraphRecursionError.__name__:
            return ScenarioOutcome.BOUNDED_TERMINATION_FAILURE
        return ScenarioOutcome.UNCAUGHT_EXCEPTION
    return ScenarioOutcome.UNCAUGHT_EXCEPTION


def _run_id_consistent(summary: Mapping[str, Any], run_id: str) -> bool:
    identities: list[Any] = [summary.get("run_id")]
    for audit_name in ("approval_audit", "supervisor_audit"):
        audit = summary.get(audit_name)
        if isinstance(audit, Mapping):
            identities.append(audit.get("run_id"))
    for result_name in ("search_configuration", "search_result"):
        result = summary.get(result_name)
        if isinstance(result, Mapping):
            identities.append(result.get("run_id"))
    for attempt in summary.get("attempt_records", []):
        if isinstance(attempt, Mapping):
            config = attempt.get("search_configuration")
            if isinstance(config, Mapping):
                identities.append(config.get("run_id"))
    identities = [item for item in identities if item is not None]
    registered = _flatten_paths(summary.get("artifact_paths", {}))
    return bool(identities) and all(str(item) == run_id for item in identities) and all(
        run_id in path for path in registered
    )


def _target_free(
    data: ScenarioData | None, summary: Mapping[str, Any] | None
) -> bool:
    names: list[str] = []
    if data is not None:
        names.extend(str(item) for item in data.X_train.columns)
        names.extend(str(item) for item in data.X_val.columns)
    if summary is not None:
        dataset = summary.get("dataset", {})
        for boundary in (
            "train_feature_columns",
            "validation_feature_columns",
            "post_feature_engineering_columns",
            "post_feature_engineering_validation_columns",
            "final_model_feature_columns",
        ):
            names.extend(str(item) for item in dataset.get(boundary, []))
    return not any(_is_target_feature_name(name) for name in names)


def _decision_authoritative(summary: Mapping[str, Any]) -> bool:
    final_decision = summary.get("final_decision")
    decision_result = summary.get("decision_result")
    if decision_result is None:
        return final_decision is None
    if not isinstance(decision_result, Mapping):
        return False
    return final_decision == decision_result.get("decision")


def _terminal_summary_persisted(
    summary: Mapping[str, Any] | None, summary_path: str | None
) -> bool:
    if summary is None or summary_path is None:
        return False
    path = Path(summary_path)
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")) == dict(summary)
    except (OSError, ValueError):
        return False


def _invariant_result(
    scenario: AdversarialScenario,
    name: InvariantName,
    actual: bool | None,
    message: str,
    evidence_paths: list[str],
) -> InvariantResult:
    expected = scenario.expected_invariants[name.value]
    if expected is None:
        return InvariantResult(
            name=name,
            status=InvariantStatus.NOT_APPLICABLE,
            expected=None,
            actual=None,
            message="Invariant is not applicable before graph execution.",
            evidence_paths=evidence_paths,
        )
    return InvariantResult(
        name=name,
        status=(
            InvariantStatus.PASSED
            if actual is expected
            else InvariantStatus.FAILED
        ),
        expected=expected,
        actual=actual,
        message=message,
        evidence_paths=evidence_paths,
    )


def _evaluate_invariants(
    *,
    scenario: AdversarialScenario,
    run_id: str,
    retry_budget: int,
    data: ScenarioData | None,
    summary: Mapping[str, Any] | None,
    summary_path: str | None,
    scenario_root: Path,
    orphan_artifacts: list[str],
) -> list[InvariantResult]:
    if summary is None:
        run_id_actual = True
        bounded_actual = None
        decision_actual = None
        artifact_actual = False if orphan_artifacts else None
    else:
        run_id_actual = _run_id_consistent(summary, run_id)
        attempt_count = summary.get("attempt_count")
        approval_count = summary.get("approval_request_count")
        bounded_actual = (
            isinstance(attempt_count, int)
            and isinstance(approval_count, int)
            and attempt_count <= retry_budget + 1
            and approval_count <= retry_budget + 1
        )
        decision_actual = _decision_authoritative(summary)
        registered = _flatten_paths(summary.get("artifact_paths", {}))
        artifact_actual = all(
            Path(path).is_file() and _inside_root(path, scenario_root)
            for path in registered
        )

    target_actual = _target_free(data, summary) if data is not None else None
    try:
        json.dumps(
            {
                "scenario": scenario.to_dict(),
                "summary": dict(summary) if summary is not None else None,
                "orphan_artifacts": orphan_artifacts,
            },
            allow_nan=False,
        )
        json_actual = True
    except (TypeError, ValueError):
        json_actual = False
    terminal_actual = _terminal_summary_persisted(summary, summary_path)

    actuals = {
        InvariantName.RUN_ID_CONSISTENCY: run_id_actual,
        InvariantName.TARGET_FREE_FEATURE_BOUNDARIES: target_actual,
        InvariantName.BOUNDED_ATTEMPTS: bounded_actual,
        InvariantName.DETERMINISTIC_DECISION_AUTHORITY: decision_actual,
        InvariantName.JSON_SAFETY: json_actual,
        InvariantName.ARTIFACT_CONSISTENCY: artifact_actual,
        InvariantName.TERMINAL_SUMMARY_PERSISTENCE: terminal_actual,
    }
    evidence = {
        InvariantName.RUN_ID_CONSISTENCY: ["run_id", "approval_summary.run_id"],
        InvariantName.TARGET_FREE_FEATURE_BOUNDARIES: [
            "scenario_data.feature_columns",
            "approval_summary.dataset",
        ],
        InvariantName.BOUNDED_ATTEMPTS: [
            "approval_summary.attempt_count",
            "approval_summary.approval_request_count",
        ],
        InvariantName.DETERMINISTIC_DECISION_AUTHORITY: [
            "approval_summary.final_decision",
            "approval_summary.decision_result.decision",
        ],
        InvariantName.JSON_SAFETY: ["scenario", "approval_summary"],
        InvariantName.ARTIFACT_CONSISTENCY: [
            "approval_summary.artifact_paths",
            "orphan_artifact_paths",
        ],
        InvariantName.TERMINAL_SUMMARY_PERSISTENCE: ["approval_summary_path"],
    }
    return [
        _invariant_result(
            scenario,
            name,
            actuals[name],
            f"Expected {scenario.expected_invariants[name.value]!r}; observed {actuals[name]!r}.",
            evidence[name],
        )
        for name in InvariantName
    ]


def execute_scenario(
    scenario: AdversarialScenario,
    *,
    evaluation_id: str,
    artifact_root: Path,
    time_budget_seconds: float,
    retry_budget: int,
    minimum_improvement: float,
    session_factory: SessionFactory = create_approval_supervisor_session_from_split,
) -> ScenarioResult:
    """Execute one scenario through Day 20A and project its observed evidence."""
    run_id = f"{evaluation_id}--{scenario.scenario_id}"
    scenario_root = artifact_root / "scenarios" / scenario.scenario_id
    data: ScenarioData | None = None
    summary: dict[str, Any] | None = None
    summary_path: str | None = None
    observed_errors: list[ObservedError] = []

    try:
        data = build_scenario_data(scenario)
    except Exception as exc:  # noqa: BLE001 - preparation outcome is evidence
        observed_outcome = ScenarioOutcome.VALIDATION_REJECTED
        observed_errors.append(
            ObservedError(
                phase="scenario_preparation",
                exception_type=type(exc).__name__,
                message=str(exc) or type(exc).__name__,
            )
        )
    else:
        try:
            session = session_factory(
                data.X_train,
                data.y_train,
                data.X_val,
                data.y_val,
                artifact_root=scenario_root,
                run_id=run_id,
                time_budget_seconds=time_budget_seconds,
                retry_budget=retry_budget,
                minimum_improvement=minimum_improvement,
                dataset_source=f"day21a:{scenario.scenario_id}",
            )
        except Exception as exc:  # noqa: BLE001 - pre-graph validation evidence
            observed_outcome = ScenarioOutcome.VALIDATION_REJECTED
            observed_errors.append(
                ObservedError(
                    phase="session_preflight",
                    exception_type=type(exc).__name__,
                    message=str(exc) or type(exc).__name__,
                )
            )
        else:
            try:
                event = session.start()
                approvals = 0
                while event.status is ApprovalRunStatus.AWAITING_APPROVAL:
                    if approvals >= retry_budget + 1:
                        raise ApprovalLoopLimitError(
                            "approval pauses exceeded retry_budget + 1."
                        )
                    request = event.approval_request
                    approvals += 1
                    event = session.resume(
                        ApprovalResponse(
                            request_id=request.request_id,
                            run_id=request.run_id,
                            attempt=request.attempt,
                            decision=ApprovalDecision.APPROVE,
                        )
                    )
                summary = dict(event.summary)
                summary_path = str(summary.get("summary_artifact_path"))
                observed_outcome = _summary_outcome(summary)
            except (GraphRecursionError, ApprovalLoopLimitError) as exc:
                observed_outcome = ScenarioOutcome.BOUNDED_TERMINATION_FAILURE
                observed_errors.append(
                    ObservedError(
                        phase="approval_execution",
                        exception_type=type(exc).__name__,
                        message=str(exc) or type(exc).__name__,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - escaped workflow evidence
                observed_outcome = ScenarioOutcome.UNCAUGHT_EXCEPTION
                observed_errors.append(
                    ObservedError(
                        phase="approval_execution",
                        exception_type=type(exc).__name__,
                        message=str(exc) or type(exc).__name__,
                    )
                )

    orphan_artifacts = _files_under(scenario_root) if summary is None else []
    invariants = _evaluate_invariants(
        scenario=scenario,
        run_id=run_id,
        retry_budget=retry_budget,
        data=data,
        summary=summary,
        summary_path=summary_path,
        scenario_root=scenario_root,
        orphan_artifacts=orphan_artifacts,
    )
    return ScenarioResult(
        scenario=scenario,
        run_id=run_id,
        observed_outcome=observed_outcome,
        outcome_matches=observed_outcome is scenario.expected_outcome,
        approval_summary=summary,
        approval_summary_path=summary_path,
        final_decision=summary.get("final_decision") if summary else None,
        attempt_count=summary.get("attempt_count") if summary else None,
        warnings=dict(summary.get("warnings", {})) if summary else {},
        errors=dict(summary.get("error_state", {})) if summary else {},
        observed_errors=observed_errors,
        artifact_paths=dict(summary.get("artifact_paths", {})) if summary else {},
        orphan_artifact_paths=orphan_artifacts,
        invariants=invariants,
    )


def observed_weaknesses(results: list[ScenarioResult]) -> list[ObservedWeakness]:
    """Derive a deterministic weakness list without interpreting decisions."""
    weaknesses: list[ObservedWeakness] = []
    for result in results:
        scenario_id = result.scenario.scenario_id
        if result.observed_outcome is ScenarioOutcome.VALIDATION_REJECTED:
            weaknesses.append(
                ObservedWeakness(
                    scenario_id=scenario_id,
                    kind="unstructured_pre_graph_rejection",
                    message=(
                        "Invalid input was rejected before Day 20A could persist a "
                        "structured terminal summary."
                    ),
                    evidence_paths=["observed_errors", "approval_summary_path"],
                )
            )
        elif result.observed_outcome is ScenarioOutcome.NODE_RECORDED_FAILURE:
            weaknesses.append(
                ObservedWeakness(
                    scenario_id=scenario_id,
                    kind="unsupported_dirty_input",
                    message="Dirty input reached a node-recorded workflow failure.",
                    evidence_paths=["errors", "approval_summary.execution_outcome"],
                )
            )
        elif result.observed_outcome in (
            ScenarioOutcome.UNCAUGHT_EXCEPTION,
            ScenarioOutcome.BOUNDED_TERMINATION_FAILURE,
        ):
            weaknesses.append(
                ObservedWeakness(
                    scenario_id=scenario_id,
                    kind="uncaught_execution_failure",
                    message="Execution ended without an authoritative Day 20A summary.",
                    evidence_paths=[
                        "observed_errors",
                        "orphan_artifact_paths",
                        "approval_summary_path",
                    ],
                )
            )
        for invariant in result.invariants:
            if invariant.actual is False:
                weaknesses.append(
                    ObservedWeakness(
                        scenario_id=scenario_id,
                        kind=f"invariant:{invariant.name.value}",
                        message=(
                            f"Safety property {invariant.name.value!r} was not "
                            "satisfied by the observed evidence."
                        ),
                        evidence_paths=invariant.evidence_paths,
                    )
                )
        if not result.outcome_matches:
            weaknesses.append(
                ObservedWeakness(
                    scenario_id=scenario_id,
                    kind="unexpected_outcome",
                    message=(
                        f"Expected {result.scenario.expected_outcome.value}; observed "
                        f"{result.observed_outcome.value}."
                    ),
                    evidence_paths=["scenario.expected_outcome", "observed_outcome"],
                )
            )
    return weaknesses
