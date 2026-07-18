from __future__ import annotations

import unittest

import numpy as np

from src.modeling.decision import decide_model_action
from src.modeling.schemas import (
    BaselineResult,
    BaselineType,
    Decision,
    EvaluationResult,
    MetricName,
)


def _evaluation(*, valid: bool = True, **metrics) -> EvaluationResult:
    defaults = {
        "roc_auc": 0.75,
        "pr_auc": 0.65,
        "log_loss": 0.4,
        "precision": 0.6,
        "recall": 0.5,
        "f1": 0.55,
    }
    defaults.update(metrics)
    return EvaluationResult(
        sample_count=8,
        positive_class_rate=0.5,
        confusion_matrix=[[3, 1], [2, 2]],
        threshold=0.5,
        valid=valid,
        **defaults,
    )


def _baseline(evaluation: EvaluationResult | None = None) -> BaselineResult:
    return BaselineResult(
        baseline_type=BaselineType.MAJORITY_CLASS,
        verified_metrics=evaluation or _evaluation(roc_auc=0.6),
    )


class DecisionGateTests(unittest.TestCase):
    def test_accept_when_improvement_exceeds_minimum(self) -> None:
        candidate = _evaluation(roc_auc=0.82)
        baseline = _baseline(_evaluation(roc_auc=0.7))

        result = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 1)

        self.assertEqual(result.decision, Decision.ACCEPT)
        self.assertEqual(result.candidate_metric, 0.82)
        self.assertEqual(result.baseline_metric, 0.7)
        self.assertEqual(result.minimum_improvement, 0.05)
        self.assertEqual(result.retries_remaining, 1)
        self.assertIn("roc_auc", result.reason)
        self.assertIn("observed improvement", result.reason)

    def test_accept_when_improvement_exactly_equals_minimum(self) -> None:
        candidate = _evaluation(roc_auc=0.75)
        baseline = _baseline(_evaluation(roc_auc=0.5))

        result = decide_model_action(candidate, baseline, "roc_auc", 0.25, 0)

        self.assertEqual(result.decision, Decision.ACCEPT)
        self.assertEqual(result.candidate_metric, 0.75)
        self.assertEqual(result.baseline_metric, 0.5)

    def test_retry_when_improvement_is_insufficient_and_retries_remain(self) -> None:
        candidate = _evaluation(roc_auc=0.72)
        baseline = _baseline(_evaluation(roc_auc=0.7))

        result = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 2)

        self.assertEqual(result.decision, Decision.RETRY)
        self.assertEqual(result.candidate_metric, 0.72)
        self.assertEqual(result.baseline_metric, 0.7)
        self.assertEqual(result.retries_remaining, 2)
        self.assertIn("retries remaining=2", result.reason)

    def test_stop_when_improvement_is_insufficient_and_retries_are_exhausted(self) -> None:
        candidate = _evaluation(roc_auc=0.72)
        baseline = _baseline(_evaluation(roc_auc=0.7))

        result = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 0)

        self.assertEqual(result.decision, Decision.STOP)
        self.assertEqual(result.candidate_metric, 0.72)
        self.assertEqual(result.baseline_metric, 0.7)
        self.assertIn("no retries remaining", result.reason)
        self.assertIn("observed improvement", result.reason)

    def test_stop_for_invalid_candidate_evaluation(self) -> None:
        candidate = _evaluation(valid=False, roc_auc=0.9)
        baseline = _baseline(_evaluation(roc_auc=0.7))

        result = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 1)

        self.assertEqual(result.decision, Decision.STOP)
        self.assertIsNone(result.candidate_metric)
        self.assertIn("candidate evaluation is invalid", result.reason)
        self.assertIn("roc_auc", result.reason)

    def test_stop_for_invalid_baseline_evaluation(self) -> None:
        candidate = _evaluation(roc_auc=0.9)
        baseline = _baseline(_evaluation(valid=False, roc_auc=0.7))

        result = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 1)

        self.assertEqual(result.decision, Decision.STOP)
        self.assertIsNone(result.baseline_metric)
        self.assertIn("baseline verified evaluation is invalid", result.reason)

    def test_missing_metric_handling(self) -> None:
        candidate = _evaluation(pr_auc=0.9)
        delattr(candidate, "pr_auc")
        baseline = _baseline(_evaluation(pr_auc=0.7))

        result = decide_model_action(candidate, baseline, MetricName.PR_AUC, 0.05, 1)

        self.assertEqual(result.decision, Decision.STOP)
        self.assertIn("unavailable", result.reason)
        self.assertIn("pr_auc", result.reason)

    def test_none_metric_handling(self) -> None:
        candidate = _evaluation(roc_auc=None)
        baseline = _baseline(_evaluation(roc_auc=0.7))

        result = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 1)

        self.assertEqual(result.decision, Decision.STOP)
        self.assertIsNone(result.candidate_metric)
        self.assertIn("is None", result.reason)

    def test_nan_metric_handling(self) -> None:
        candidate = _evaluation(roc_auc=np.nan)
        baseline = _baseline(_evaluation(roc_auc=0.7))

        result = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 1)

        self.assertEqual(result.decision, Decision.STOP)
        self.assertIn("not finite", result.reason)

    def test_infinite_metric_handling(self) -> None:
        candidate = _evaluation(roc_auc=0.8)
        baseline = _baseline(_evaluation(roc_auc=np.inf))

        result = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 1)

        self.assertEqual(result.decision, Decision.STOP)
        self.assertEqual(result.candidate_metric, 0.8)
        self.assertIsNone(result.baseline_metric)
        self.assertIn("not finite", result.reason)

    def test_negative_minimum_improvement_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "minimum_improvement"):
            decide_model_action(_evaluation(), _baseline(), MetricName.ROC_AUC, -0.01, 1)

    def test_non_finite_minimum_improvement_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "minimum_improvement"):
            decide_model_action(_evaluation(), _baseline(), MetricName.ROC_AUC, np.inf, 1)

    def test_negative_retries_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "retries_remaining"):
            decide_model_action(_evaluation(), _baseline(), MetricName.ROC_AUC, 0.01, -1)

    def test_non_integer_retries_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "retries_remaining"):
            decide_model_action(_evaluation(), _baseline(), MetricName.ROC_AUC, 0.01, 1.5)

    def test_bool_retries_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "retries_remaining"):
            decide_model_action(_evaluation(), _baseline(), MetricName.ROC_AUC, 0.01, True)

    def test_candidate_wrong_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "candidate must be an EvaluationResult"):
            decide_model_action(object(), _baseline(), MetricName.ROC_AUC, 0.01, 1)

    def test_baseline_wrong_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "baseline must be a BaselineResult"):
            decide_model_action(_evaluation(), object(), MetricName.ROC_AUC, 0.01, 1)

    def test_malformed_baseline_verified_metrics_is_rejected(self) -> None:
        malformed = object.__new__(BaselineResult)
        malformed.baseline_type = BaselineType.MAJORITY_CLASS
        malformed.verified_metrics = object()

        with self.assertRaisesRegex(TypeError, "baseline.verified_metrics"):
            decide_model_action(_evaluation(), malformed, MetricName.ROC_AUC, 0.01, 1)

    def test_unsupported_metric_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported primary_metric"):
            decide_model_action(_evaluation(), _baseline(), "accuracy", 0.01, 1)

    def test_unsupported_metric_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "primary_metric"):
            decide_model_action(_evaluation(), _baseline(), object(), 0.01, 1)

    def test_log_loss_decision_metric_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "log_loss cannot be used"):
            decide_model_action(_evaluation(), _baseline(), MetricName.LOG_LOSS, 0.01, 1)

    def test_deterministic_repeated_decisions(self) -> None:
        candidate = _evaluation(roc_auc=0.72)
        baseline = _baseline(_evaluation(roc_auc=0.7))

        first = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 2)
        second = decide_model_action(candidate, baseline, MetricName.ROC_AUC, 0.05, 2)

        self.assertEqual(first.to_dict(), second.to_dict())


if __name__ == "__main__":
    unittest.main()
