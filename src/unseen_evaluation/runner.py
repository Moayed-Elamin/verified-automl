"""Day 25 real Adult unseen-dataset evaluation runner."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from scripts.run_approval_supervisor import (
    create_approval_supervisor_session_from_split,
)
from scripts.run_orchestration_graph import RANDOM_SEED, THRESHOLD, _validate_run_id
from src.agents.approvals import (
    ApprovalDecision,
    ApprovalResponse,
    ApprovalRunStatus,
)
from src.budget.contracts import BudgetPolicy
from src.modeling.evaluation import evaluate_predictions
from src.orchestration.input_validation import InputValidationError
from src.unseen_evaluation.adult import (
    ADULT_DATASET_SOURCE,
    fetch_adult_income,
    prepare_adult_split,
    split_fingerprint,
)
from src.unseen_evaluation.contracts import (
    CheckResult,
    Day25EvaluationReport,
    Day25Status,
    RunObservation,
)
from src.unseen_evaluation.normalization import compare_observations

REPORT_FILENAME = "day25_evaluation.json"
EXPECTED_ROUTE = (
    "profile",
    "feature_engineering",
    "preprocess",
    "approval_request",
    "approval_gate",
    "search",
    "candidate_evaluation",
    "baseline_evaluation",
    "decision",
)


def _check(name: str, passed: bool, message: str, *paths: str) -> CheckResult:
    return CheckResult(name, bool(passed), message, tuple(paths))


def _class_counts(values: np.ndarray) -> dict[str, int]:
    labels, counts = np.unique(values, return_counts=True)
    return {
        str(int(label)): int(count)
        for label, count in zip(labels, counts, strict=True)
    }


def _artifact_strings(value: Any) -> list[str]:
    paths: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key.endswith("_path") and isinstance(child, str):
                paths.append(child)
            else:
                paths.extend(_artifact_strings(child))
    elif isinstance(value, list):
        for child in value:
            paths.extend(_artifact_strings(child))
    return paths


def _is_contained(path: str, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def evaluate_terminal_summary(
    summary: dict[str, Any],
    *,
    returned_summary: dict[str, Any],
    repetition_root: Path,
    input_unchanged: bool,
) -> tuple[
    tuple[CheckResult, ...],
    dict[str, Any] | None,
    float | None,
    str | None,
    tuple[str, ...],
]:
    """Independently verify a persisted normal terminal summary."""
    checks: list[CheckResult] = []
    summary_path = str(summary.get("summary_artifact_path", ""))
    checks.append(
        _check(
            "authoritative_summary",
            summary == returned_summary,
            "Persisted summary equals returned terminal evidence.",
            summary_path,
        )
    )
    checks.append(
        _check(
            "exact_route",
            tuple(summary.get("node_calls", [])) == EXPECTED_ROUTE,
            "Node route matches the predeclared Day 25 route.",
            "/node_calls",
        )
    )
    counts_ok = (
        summary.get("approval_request_count") == 1
        and summary.get("approval_response_count") == 1
        and summary.get("attempt_count") == 1
        and summary.get("approval_status") == "approved"
    )
    checks.append(
        _check(
            "bounded_approval_and_attempt",
            counts_ok,
            "Exactly one approval pair and no more than one attempt were recorded.",
            "/approval_request_count",
            "/approval_response_count",
            "/attempt_count",
        )
    )

    independent: dict[str, Any] | None = None
    improvement: float | None = None
    expected_decision: str | None = None
    decision_ok = False
    try:
        search = summary["search_result"]
        independent_result = evaluate_predictions(
            search["label_artifact_path"],
            search["prediction_artifact_path"],
            threshold=THRESHOLD,
        )
        independent = independent_result.to_dict()
        candidate_roc = float(independent["roc_auc"])
        baseline_roc = float(
            summary["baseline_result"]["verified_metrics"]["roc_auc"]
        )
        improvement = candidate_roc - baseline_roc
        expected_decision = "ACCEPT" if improvement >= 0.05 else "STOP"
        attempts = summary.get("attempt_records", [])
        decisions = [
            summary.get("final_decision"),
            (summary.get("decision_result") or {}).get("decision"),
            attempts[0].get("decision") if len(attempts) == 1 else None,
        ]
        decision_ok = (
            independent == summary.get("candidate_evaluation")
            and all(value == expected_decision for value in decisions)
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        decision_error = f"{type(exc).__name__}: {exc}"
    else:
        decision_error = ""
    checks.append(
        _check(
            "independent_metrics_and_decision",
            decision_ok,
            (
                "Persisted metrics and all decisions agree with independent evaluation."
                if decision_ok
                else f"Independent metric or decision verification failed: {decision_error}"
            ),
            "/candidate_evaluation",
            "/baseline_result/verified_metrics/roc_auc",
            "/decision_result/decision",
        )
    )

    artifact_paths = sorted(
        set(_artifact_strings(summary) + ([summary_path] if summary_path else []))
    )
    artifacts_ok = bool(artifact_paths) and all(
        Path(path).is_file() and _is_contained(path, repetition_root)
        for path in artifact_paths
    )
    checks.append(
        _check(
            "artifact_authority",
            artifacts_ok,
            "All declared artifacts exist beneath the repetition root.",
            *artifact_paths,
        )
    )
    try:
        json.dumps(summary, allow_nan=False)
        strict_json = True
    except (TypeError, ValueError):
        strict_json = False
    budget = summary.get("budget_evidence")
    budget_ok = (
        isinstance(budget, dict)
        and isinstance(budget.get("policy"), dict)
        and isinstance(budget.get("deadline"), dict)
        and isinstance(budget.get("artifact_ledger"), dict)
        and not bool(budget["artifact_ledger"].get("violated"))
        and not bool((summary.get("error_state") or {}).get("run_budget"))
    )
    checks.extend(
        (
            _check(
                "strict_json",
                strict_json,
                "The authoritative summary is strict JSON.",
                summary_path,
            ),
            _check(
                "budget_evidence",
                budget_ok,
                "Budget evidence is complete and records no silent violation.",
                "/budget_evidence",
            ),
            _check(
                "caller_input_immutability",
                input_unchanged,
                "Caller-owned split values and schema are unchanged.",
                "/split/fingerprint",
            ),
        )
    )
    return tuple(checks), independent, improvement, expected_decision, tuple(artifact_paths)


def _execute_repetition(
    repetition: int,
    evaluation_id: str,
    evaluation_root: Path,
    split: tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray],
    fingerprint: str,
    policy: BudgetPolicy,
) -> RunObservation:
    repetition_root = evaluation_root / "repetitions" / f"repeat_{repetition}"
    run_id = _validate_run_id(f"{evaluation_id}--r{repetition}")
    X_train, y_train, X_val, y_val = split
    started = time.perf_counter()
    request_dict: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    validation_issue: dict[str, Any] | None = None
    escaped_exception: dict[str, str] | None = None
    independent = None
    improvement = None
    expected_decision = None
    artifact_paths: tuple[str, ...] = ()
    checks: tuple[CheckResult, ...]
    try:
        session = create_approval_supervisor_session_from_split(
            X_train,
            y_train,
            X_val,
            y_val,
            artifact_root=repetition_root,
            run_id=run_id,
            time_budget_seconds=3.0,
            retry_budget=0,
            minimum_improvement=0.05,
            dataset_source=ADULT_DATASET_SOURCE,
            budget_policy=policy,
        )
        first = session.start()
        if (
            first.status is not ApprovalRunStatus.AWAITING_APPROVAL
            or first.approval_request is None
        ):
            raise RuntimeError("Day 25 expected exactly one pending approval request.")
        request = first.approval_request
        request_dict = request.to_dict()
        terminal = session.resume(
            ApprovalResponse(
                request_id=request.request_id,
                run_id=request.run_id,
                attempt=request.attempt,
                decision=ApprovalDecision.APPROVE,
            )
        )
        if terminal.summary is None:
            raise RuntimeError("Day 25 terminal event did not contain a summary.")
        summary_path = Path(str(terminal.summary["summary_artifact_path"]))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        unchanged = split_fingerprint(*split) == fingerprint
        if terminal.status is ApprovalRunStatus.COMPLETED:
            (
                checks,
                independent,
                improvement,
                expected_decision,
                artifact_paths,
            ) = evaluate_terminal_summary(
                summary,
                returned_summary=terminal.summary,
                repetition_root=repetition_root,
                input_unchanged=unchanged,
            )
        else:
            budget_issue = (summary.get("error_state") or {}).get("run_budget")
            valid_budget_stop = (
                terminal.status is ApprovalRunStatus.FAILED
                and isinstance(budget_issue, dict)
            )
            node_failure = summary.get("execution_outcome") == "node_recorded_failure"
            artifact_paths = tuple(
                sorted(set(_artifact_strings(summary) + [str(summary_path)]))
            )
            contained = all(
                Path(path).is_file() and _is_contained(path, repetition_root)
                for path in artifact_paths
            )
            try:
                json.dumps(summary, allow_nan=False)
                strict_json = True
            except (TypeError, ValueError):
                strict_json = False
            checks = (
                _check(
                    "terminal_outcome",
                    valid_budget_stop,
                    (
                        "A typed budget termination is valid system behavior."
                        if valid_budget_stop
                        else (
                            "The workflow recorded a node failure; system correctness "
                            "therefore fails."
                            if node_failure
                            else "The terminal outcome was neither completed nor a "
                            "typed budget termination."
                        )
                    ),
                    "/execution_outcome",
                    "/error_state",
                ),
                _check(
                    "authoritative_summary",
                    summary == terminal.summary,
                    "Persisted summary equals returned terminal evidence.",
                    str(summary_path),
                ),
                _check(
                    "strict_json",
                    strict_json,
                    "The authoritative summary is strict JSON.",
                    str(summary_path),
                ),
                _check(
                    "artifact_authority",
                    contained,
                    "Terminal artifacts remain authoritative and contained.",
                    *artifact_paths,
                ),
                _check(
                    "caller_input_immutability",
                    unchanged,
                    "Caller-owned split remains unchanged.",
                    "/split/fingerprint",
                ),
            )
    except InputValidationError as exc:
        validation_issue = exc.to_dict()
        no_artifacts = not repetition_root.exists()
        checks = (
            _check(
                "typed_validation_rejection",
                True,
                "Prepared input rejection used InputValidationError.",
                "/validation_issue",
            ),
            _check(
                "preflight_artifact_absence",
                no_artifacts,
                "Preflight rejection created no repetition artifacts.",
                str(repetition_root),
            ),
            _check(
                "caller_input_immutability",
                split_fingerprint(*split) == fingerprint,
                "Caller-owned split remains unchanged.",
                "/split/fingerprint",
            ),
        )
    except Exception as exc:  # noqa: BLE001 - batch evidence must capture escapes
        escaped_exception = {"type": type(exc).__name__, "message": str(exc)}
        checks = (
            _check(
                "escaped_exception",
                False,
                f"Unexpected exception escaped: {type(exc).__name__}: {exc}",
                "/escaped_exception",
            ),
        )
    duration = time.perf_counter() - started
    return RunObservation(
        repetition=repetition,
        run_id=run_id,
        repetition_root=str(repetition_root),
        duration_seconds=duration,
        approval_request=request_dict,
        summary=summary,
        validation_issue=validation_issue,
        escaped_exception=escaped_exception,
        artifact_paths=artifact_paths,
        independent_evaluation=independent,
        computed_improvement=improvement,
        expected_decision=expected_decision,
        checks=checks,
        system_correctness=all(item.passed for item in checks),
    )


def _atomic_write_report(report: Day25EvaluationReport) -> None:
    path = Path(report.report_path)
    temporary = path.with_name(f".{path.name}.tmp")
    payload = json.dumps(report.to_dict(), indent=2, allow_nan=False)
    try:
        temporary.write_text(payload + "\n", encoding="utf-8")
        os.replace(temporary, path)
    except Exception:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def run_day25_evaluation(
    *,
    artifact_root: str | Path,
    evaluation_id: str | None = None,
) -> Day25EvaluationReport:
    """Fetch Adult once, execute two isolated repetitions, and persist the report."""
    resolved_id = _validate_run_id(
        evaluation_id or f"day25-adult-income-{uuid4().hex[:12]}"
    )
    root = Path(artifact_root).resolve()
    evaluation_root = root / "agentic_automl" / "unseen_runs" / resolved_id
    if evaluation_root.exists():
        raise FileExistsError(
            f"Evaluation {resolved_id!r} already exists at {evaluation_root}."
        )

    # Fetch and validate before creating the Day 25 evaluation directory.
    features, target, dataset, mapping = fetch_adult_income()
    policy = BudgetPolicy()
    split = prepare_adult_split(features, target, policy=policy)
    fingerprint = split_fingerprint(*split)
    X_train, y_train, X_val, y_val = split
    evaluation_root.mkdir(parents=True)

    observations = tuple(
        _execute_repetition(
            repetition, resolved_id, evaluation_root, split, fingerprint, policy
        )
        for repetition in (1, 2)
    )
    differences = compare_observations(observations[0], observations[1])
    system_correctness = all(item.system_correctness for item in observations)
    reproducibility = not differences
    report_path = evaluation_root / REPORT_FILENAME
    report = Day25EvaluationReport(
        evaluation_id=resolved_id,
        status=(
            Day25Status.COMPLETED
            if system_correctness and reproducibility
            else Day25Status.FAILED
        ),
        system_correctness=system_correctness,
        reproducibility=reproducibility,
        dataset=dataset,
        target_mapping=mapping,
        split={
            "random_seed": RANDOM_SEED,
            "validation_fraction": 0.25,
            "fingerprint_sha256": fingerprint,
            "train_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
            "validation_shape": [int(X_val.shape[0]), int(X_val.shape[1])],
            "train_class_counts": _class_counts(y_train),
            "validation_class_counts": _class_counts(y_val),
        },
        policy={
            "dataset_source": ADULT_DATASET_SOURCE,
            "search_budget_seconds": 3.0,
            "retry_budget": 0,
            "minimum_roc_auc_improvement": 0.05,
            "approval_decision": "approve",
            "budget_policy": policy.to_dict(),
            "normalization_allowlist": [
                "run IDs and derived approval request IDs",
                "paths below each repetition root",
                "observation duration_seconds",
                "explicit search runtime_seconds",
                "active-execution elapsed/remaining timing",
            ],
        },
        observations=observations,
        differences=differences,
        report_path=str(report_path),
        warnings=(),
    )
    _atomic_write_report(report)
    return report
