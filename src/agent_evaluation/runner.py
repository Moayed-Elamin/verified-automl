"""Bounded sequential runner for Day 22 structured evaluation."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from scripts.run_approval_supervisor import create_approval_supervisor_session_from_split
from src.adversarial.scenarios import build_scenario_data, scenario_catalog
from src.agent_evaluation.cases import case_catalog
from src.agent_evaluation.contracts import (
    BatchEvaluationReport,
    BatchStatus,
    CaseEvaluationResult,
    EvaluationFailure,
    EvaluationOutcome,
    MetricFixture,
    ObservedBehavior,
    SetupKind,
)
from src.agent_evaluation.evaluators import evaluate_consistency, evaluate_observation
from src.agents.approvals import ApprovalDecision, ApprovalResponse, ApprovalRunStatus
from src.modeling.schemas import BaselineResult, EvaluationResult
from src.orchestration.input_validation import InputValidationError

REPORT_FILENAME = "evaluation_report.json"


def _validate_repetitions(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 2 <= value <= 5:
        raise ValueError("repetitions must be an integer from 2 through 5.")
    return value


def _metric_result(value: float, sample_count: int) -> EvaluationResult:
    return EvaluationResult(
        sample_count=sample_count,
        positive_class_rate=0.5,
        roc_auc=value,
        pr_auc=value,
        log_loss=0.5,
        precision=0.5,
        recall=0.5,
        f1=0.5,
        confusion_matrix=[[1, 0], [0, 1]],
        threshold=0.5,
        valid=True,
        errors=[],
    )


def _fixture_context(case, stack: ExitStack) -> None:
    """Install deterministic outputs around one graph invocation."""
    if case.setup_kind is SetupKind.METRIC_FIXTURE:
        candidate_values = iter(case.metric_fixtures)
        baseline_values = iter(case.metric_fixtures)
        from src.orchestration import nodes

        real_baseline = nodes.evaluate_dummy_baseline

        def candidate(labels_path, probabilities_path, threshold=0.5):
            fixture: MetricFixture = next(candidate_values)
            count = int(np.load(labels_path, allow_pickle=False).size)
            return _metric_result(fixture.candidate_roc_auc, count)

        def baseline(*args, **kwargs):
            fixture: MetricFixture = next(baseline_values)
            real = real_baseline(*args, **kwargs)
            return BaselineResult(
                baseline_type=real.baseline_type,
                verified_metrics=_metric_result(
                    fixture.baseline_roc_auc,
                    real.verified_metrics.sample_count,
                ),
            )

        stack.enter_context(patch("src.orchestration.nodes.evaluate_predictions", candidate))
        stack.enter_context(patch("src.orchestration.nodes.evaluate_dummy_baseline", baseline))
    elif case.setup_kind is SetupKind.SEARCH_FAILURE:
        stack.enter_context(
            patch(
                "src.orchestration.nodes.run_model_search",
                side_effect=RuntimeError("Day 22 injected search failure."),
            )
        )
    elif case.setup_kind is SetupKind.CANDIDATE_EVALUATION_FAILURE:
        stack.enter_context(
            patch(
                "src.orchestration.nodes.evaluate_predictions",
                side_effect=RuntimeError("Day 22 injected candidate evaluation failure."),
            )
        )


def _scenario(case):
    scenarios = {item.scenario_id: item for item in scenario_catalog()}
    return scenarios[case.scenario_id or "clean_control"]


def _flatten_paths(value) -> list[str]:
    paths: list[str] = []
    if isinstance(value, dict):
        for item in value.values():
            paths.extend(_flatten_paths(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            paths.extend(_flatten_paths(item))
    elif isinstance(value, str):
        paths.append(value)
    return paths


def _run_once(case, repetition: int, evaluation_id: str, root: Path,
              time_budget_seconds: float) -> ObservedBehavior:
    run_id = f"{evaluation_id}--{case.case_id}--r{repetition}"
    repetition_root = root / "cases" / case.case_id / f"repeat_{repetition}"
    started = perf_counter()
    try:
        data = build_scenario_data(_scenario(case))
        if case.setup_kind is SetupKind.INVALID_PREPARED_SCHEMA:
            data = type(data)(
                data.X_train,
                data.y_train,
                data.X_val.loc[:, list(reversed(data.X_val.columns))],
                data.y_val,
            )
        with ExitStack() as stack:
            _fixture_context(case, stack)
            session = create_approval_supervisor_session_from_split(
                data.X_train,
                data.y_train,
                data.X_val,
                data.y_val,
                artifact_root=repetition_root,
                run_id=run_id,
                time_budget_seconds=time_budget_seconds,
                retry_budget=case.retry_budget,
                minimum_improvement=case.minimum_improvement,
                dataset_source=f"day22:{case.case_id}",
            )
            event = session.start()
            responses = iter(case.approval_sequence)
            while event.status is ApprovalRunStatus.AWAITING_APPROVAL:
                request = event.approval_request
                decision = next(responses)
                event = session.resume(
                    ApprovalResponse(
                        request_id=request.request_id,
                        run_id=request.run_id,
                        attempt=request.attempt,
                        decision=ApprovalDecision(decision),
                    )
                )
        summary = event.summary or {}
        if event.status is ApprovalRunStatus.COMPLETED:
            outcome = EvaluationOutcome.COMPLETED
        elif event.status is ApprovalRunStatus.REJECTED:
            outcome = EvaluationOutcome.APPROVAL_REJECTED
        else:
            outcome = EvaluationOutcome.NODE_RECORDED_FAILURE
        paths = _flatten_paths(summary.get("artifact_paths", {}))
        summary_path = summary.get("summary_artifact_path")
        if summary_path:
            paths.append(str(summary_path))
        return ObservedBehavior(
            repetition, run_id, str(repetition_root), perf_counter() - started,
            outcome, summary=summary, artifact_paths=tuple(sorted(set(paths))),
        )
    except InputValidationError as exc:
        return ObservedBehavior(
            repetition, run_id, str(repetition_root), perf_counter() - started,
            EvaluationOutcome.VALIDATION_REJECTED,
            validation_issue=exc.to_dict(),
        )
    except Exception as exc:  # noqa: BLE001 - every case must reach the report
        return ObservedBehavior(
            repetition, run_id, str(repetition_root), perf_counter() - started,
            EvaluationOutcome.UNEXPECTED_EXCEPTION,
            escaped_exception={
                "exception_type": type(exc).__name__,
                "message": str(exc),
            },
        )


def _atomic_write(path: Path, payload: dict) -> None:
    temporary = path.parent / f".{path.name}.tmp"
    try:
        text = json.dumps(payload, indent=2, allow_nan=False)
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def run_structured_agent_evaluation(
    *,
    artifact_root: str | Path = Path(__file__).resolve().parents[2] / "artifacts",
    evaluation_id: str | None = None,
    repetitions: int = 2,
    time_budget_seconds: float = 1.0,
) -> dict:
    """Execute the canonical catalog and persist one authoritative report."""
    repetitions = _validate_repetitions(repetitions)
    if isinstance(time_budget_seconds, bool) or float(time_budget_seconds) <= 0:
        raise ValueError("time_budget_seconds must be positive.")
    resolved_id = evaluation_id or f"day22-{uuid4().hex[:12]}"
    from src.agent_evaluation.contracts import _identifier
    resolved_id = _identifier(resolved_id, "evaluation_id")
    evaluation_root = (
        Path(artifact_root) / "agentic_automl" / "evaluation_runs" / resolved_id
    )
    if evaluation_root.exists():
        raise FileExistsError(
            f"Evaluation {resolved_id!r} already exists at {evaluation_root}."
        )
    evaluation_root.mkdir(parents=True, exist_ok=False)

    case_results = []
    aggregate: dict[str, list[bool]] = defaultdict(list)
    failure_counts: Counter[str] = Counter()
    for case in case_catalog():
        observations = tuple(
            _run_once(case, repetition, resolved_id, evaluation_root, float(time_budget_seconds))
            for repetition in range(1, repetitions + 1)
        )
        per_run = tuple(
            result
            for observed in observations
            for result in evaluate_observation(case, observed)
        )
        consistency = evaluate_consistency(observations)
        all_results = (*per_run, consistency)
        failures = tuple(
            EvaluationFailure(
                result.failure_code,
                result.evaluator_name,
                result.message,
                result.evidence_paths,
            )
            for result in all_results
            if not result.passed
        )
        for result in all_results:
            aggregate[result.evaluator_name].append(result.passed)
        for failure in failures:
            failure_counts[failure.code.value] += 1
        case_results.append(
            CaseEvaluationResult(
                case, observations, per_run, consistency, failures, not failures
            )
        )

    passed_cases = sum(item.passed for item in case_results)
    total_cases = len(case_results)
    report_path = evaluation_root / REPORT_FILENAME
    aggregates = {
        name: {
            "passed": sum(values),
            "total": len(values),
            "rate": sum(values) / len(values),
        }
        for name, values in sorted(aggregate.items())
    }
    report = BatchEvaluationReport(
        evaluation_id=resolved_id,
        status=BatchStatus.COMPLETED if passed_cases == total_cases else BatchStatus.FAILED,
        policy={
            "case_order": [case.case_id for case in case_catalog()],
            "repetitions": repetitions,
            "time_budget_seconds": float(time_budget_seconds),
            "execution": "sequential_continue_after_failure",
            "decision_authority": "src.modeling.decision.decide_model_action",
            "langsmith_publishing": "deferred",
            "normalization_allowlist": [
                "run_id values",
                "request IDs derived from run_id",
                "paths under repetition_root",
                "repetition identity",
                "duration_seconds",
                "/summary/search_result/runtime_seconds",
                "/summary/attempt_records/*/search_result/runtime_seconds",
            ],
        },
        totals={
            "cases": total_cases,
            "executions": total_cases * repetitions,
            "passed_cases": passed_cases,
            "failed_cases": total_cases - passed_cases,
            "pass_rate": passed_cases / total_cases,
        },
        evaluator_aggregates=aggregates,
        failure_code_counts=dict(sorted(failure_counts.items())),
        case_results=tuple(case_results),
        report_path=str(report_path),
    )
    payload = report.to_dict()
    _atomic_write(report_path, payload)
    return payload
