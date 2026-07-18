"""Deterministic candidate-versus-baseline decision gate."""

from __future__ import annotations

import math
from numbers import Integral

from src.modeling.schemas import (
    BaselineResult,
    Decision,
    DecisionResult,
    EvaluationResult,
    MetricName,
)

SUPPORTED_DECISION_METRICS = (
    MetricName.ROC_AUC,
    MetricName.PR_AUC,
    MetricName.PRECISION,
    MetricName.RECALL,
    MetricName.F1,
)


def _validate_minimum_improvement(minimum_improvement: float) -> float:
    """Validate the minimum required metric improvement."""
    if isinstance(minimum_improvement, bool):
        raise ValueError("minimum_improvement must be finite and greater than or equal to zero.")
    try:
        value = float(minimum_improvement)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "minimum_improvement must be finite and greater than or equal to zero."
        ) from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("minimum_improvement must be finite and greater than or equal to zero.")
    return value


def _validate_retries_remaining(retries_remaining: int) -> int:
    """Validate and normalize the remaining retry count."""
    if isinstance(retries_remaining, bool) or not isinstance(retries_remaining, Integral):
        raise ValueError("retries_remaining must be an integer greater than or equal to zero.")
    value = int(retries_remaining)
    if value < 0:
        raise ValueError("retries_remaining must be an integer greater than or equal to zero.")
    return value


def _coerce_metric(primary_metric: MetricName | str) -> MetricName:
    """Convert the selected metric to a supported modeling metric enum."""
    if isinstance(primary_metric, MetricName):
        metric = primary_metric
    elif isinstance(primary_metric, str):
        try:
            metric = MetricName(primary_metric)
        except ValueError as exc:
            allowed = ", ".join(metric.value for metric in SUPPORTED_DECISION_METRICS)
            raise ValueError(
                f"Unsupported primary_metric {primary_metric!r}. Supported decision metrics: "
                f"{allowed}."
            ) from exc
    else:
        raise TypeError("primary_metric must be a MetricName or supported metric string.")

    if metric == MetricName.LOG_LOSS:
        raise ValueError(
            "log_loss cannot be used as the primary decision metric because lower log loss "
            "is better and the current improvement formula is higher-is-better only."
        )
    if metric not in SUPPORTED_DECISION_METRICS:
        allowed = ", ".join(item.value for item in SUPPORTED_DECISION_METRICS)
        raise ValueError(
            f"Unsupported primary_metric {metric.value!r}. Supported decision metrics: {allowed}."
        )
    return metric


def _metric_value(
    evaluation: EvaluationResult,
    metric: MetricName,
    source_name: str,
) -> tuple[float | None, str | None]:
    """Read and validate a metric value from an evaluation result."""
    marker = object()
    raw_value = getattr(evaluation, metric.value, marker)
    if raw_value is marker:
        return None, f"{source_name} metric {metric.value} is unavailable"
    if raw_value is None:
        return None, f"{source_name} metric {metric.value} is None"
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return None, f"{source_name} metric {metric.value} is not numeric"
    if not math.isfinite(value):
        return None, f"{source_name} metric {metric.value} is not finite"
    return value, None


def _stop_result(
    *,
    reason: str,
    metric: MetricName,
    candidate_metric: float | None,
    baseline_metric: float | None,
    minimum_improvement: float,
    retries_remaining: int,
    improvement: float | None = None,
) -> DecisionResult:
    """Build a STOP result with a reason that includes metric and improvement."""
    improvement_text = "unavailable" if improvement is None else f"{improvement:.12g}"
    return DecisionResult(
        decision=Decision.STOP,
        reason=f"{reason}; metric={metric.value}; observed improvement={improvement_text}.",
        candidate_metric=candidate_metric,
        baseline_metric=baseline_metric,
        minimum_improvement=minimum_improvement,
        retries_remaining=retries_remaining,
    )


def decide_model_action(
    candidate: EvaluationResult,
    baseline: BaselineResult,
    primary_metric: MetricName | str,
    minimum_improvement: float,
    retries_remaining: int,
) -> DecisionResult:
    """Compare verified candidate and baseline metrics and choose the next action."""
    minimum_improvement_value = _validate_minimum_improvement(minimum_improvement)
    retries_remaining_value = _validate_retries_remaining(retries_remaining)
    metric = _coerce_metric(primary_metric)

    if not isinstance(candidate, EvaluationResult):
        raise TypeError("candidate must be an EvaluationResult.")
    if not isinstance(baseline, BaselineResult):
        raise TypeError("baseline must be a BaselineResult.")
    if not isinstance(getattr(baseline, "verified_metrics", None), EvaluationResult):
        raise TypeError("baseline.verified_metrics must be an EvaluationResult.")

    baseline_evaluation = baseline.verified_metrics
    if not candidate.valid:
        return _stop_result(
            reason="candidate evaluation is invalid",
            metric=metric,
            candidate_metric=None,
            baseline_metric=None,
            minimum_improvement=minimum_improvement_value,
            retries_remaining=retries_remaining_value,
        )
    if not baseline_evaluation.valid:
        return _stop_result(
            reason="baseline verified evaluation is invalid",
            metric=metric,
            candidate_metric=None,
            baseline_metric=None,
            minimum_improvement=minimum_improvement_value,
            retries_remaining=retries_remaining_value,
        )

    candidate_metric, candidate_error = _metric_value(candidate, metric, "candidate")
    if candidate_error is not None:
        return _stop_result(
            reason=candidate_error,
            metric=metric,
            candidate_metric=None,
            baseline_metric=None,
            minimum_improvement=minimum_improvement_value,
            retries_remaining=retries_remaining_value,
        )

    baseline_metric, baseline_error = _metric_value(
        baseline_evaluation,
        metric,
        "baseline",
    )
    if baseline_error is not None:
        return _stop_result(
            reason=baseline_error,
            metric=metric,
            candidate_metric=candidate_metric,
            baseline_metric=None,
            minimum_improvement=minimum_improvement_value,
            retries_remaining=retries_remaining_value,
        )

    improvement = candidate_metric - baseline_metric
    if improvement >= minimum_improvement_value:
        decision = Decision.ACCEPT
        reason = (
            f"ACCEPT: metric={metric.value}; candidate={candidate_metric:.12g}; "
            f"baseline={baseline_metric:.12g}; observed improvement={improvement:.12g}; "
            f"minimum improvement={minimum_improvement_value:.12g}."
        )
    elif retries_remaining_value > 0:
        decision = Decision.RETRY
        reason = (
            f"RETRY: metric={metric.value}; candidate={candidate_metric:.12g}; "
            f"baseline={baseline_metric:.12g}; observed improvement={improvement:.12g}; "
            f"minimum improvement={minimum_improvement_value:.12g}; "
            f"retries remaining={retries_remaining_value}."
        )
    else:
        return _stop_result(
            reason=(
                f"insufficient improvement; candidate={candidate_metric:.12g}; "
                f"baseline={baseline_metric:.12g}; minimum improvement="
                f"{minimum_improvement_value:.12g}; no retries remaining"
            ),
            metric=metric,
            candidate_metric=candidate_metric,
            baseline_metric=baseline_metric,
            minimum_improvement=minimum_improvement_value,
            retries_remaining=retries_remaining_value,
            improvement=improvement,
        )

    return DecisionResult(
        decision=decision,
        reason=reason,
        candidate_metric=candidate_metric,
        baseline_metric=baseline_metric,
        minimum_improvement=minimum_improvement_value,
        retries_remaining=retries_remaining_value,
    )
