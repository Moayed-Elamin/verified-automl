from __future__ import annotations

import json
import unittest

from src.modeling.schemas import (
    BaselineResult,
    BaselineType,
    Decision,
    DecisionResult,
    EvaluationResult,
    MetricName,
    SearchConfig,
    SearchResult,
    SearchStatus,
    TaskType,
)


class ModelingSchemaTests(unittest.TestCase):
    def test_valid_search_config(self) -> None:
        config = SearchConfig(
            task="binary_classification",
            primary_metric="pr_auc",
            time_budget_seconds=30,
            estimator_allowlist=["candidate_a", "candidate_b"],
            random_seed=7,
            run_id="run-001",
        )

        self.assertEqual(config.task, TaskType.BINARY_CLASSIFICATION)
        self.assertEqual(config.primary_metric, MetricName.PR_AUC)
        self.assertEqual(config.time_budget_seconds, 30)
        self.assertEqual(config.estimator_allowlist, ["candidate_a", "candidate_b"])
        self.assertEqual(config.random_seed, 7)
        self.assertEqual(config.run_id, "run-001")

    def test_unsupported_task_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported task"):
            SearchConfig(task="regression")

    def test_invalid_time_budget_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "time_budget_seconds must be positive"):
            SearchConfig(time_budget_seconds=0)

    def test_invalid_threshold_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "threshold must be between 0 and 1"):
            EvaluationResult(sample_count=10, threshold=1.1)

    def test_decision_enum_values(self) -> None:
        self.assertEqual(Decision.ACCEPT.value, "ACCEPT")
        self.assertEqual(Decision.RETRY.value, "RETRY")
        self.assertEqual(Decision.STOP.value, "STOP")

    def test_serialization_to_dict_and_json(self) -> None:
        metrics = EvaluationResult(
            sample_count=100,
            positive_class_rate=0.2,
            roc_auc=0.75,
            pr_auc=0.4,
            log_loss=0.55,
            precision=0.3,
            recall=0.6,
            f1=0.4,
            confusion_matrix=[[70, 10], [8, 12]],
            threshold=0.35,
            valid=True,
        )
        baseline = BaselineResult(
            baseline_type=BaselineType.MAJORITY_CLASS,
            verified_metrics=metrics,
        )

        payload = baseline.to_dict()
        self.assertEqual(payload["baseline_type"], "majority_class")
        self.assertEqual(payload["verified_metrics"]["threshold"], 0.35)
        self.assertEqual(payload["verified_metrics"]["confusion_matrix"], [[70, 10], [8, 12]])

        round_trip = json.loads(baseline.to_json())
        self.assertEqual(round_trip, payload)

    def test_default_values(self) -> None:
        config = SearchConfig()
        result = EvaluationResult(sample_count=0)

        self.assertEqual(config.task, TaskType.BINARY_CLASSIFICATION)
        self.assertEqual(config.primary_metric, MetricName.ROC_AUC)
        self.assertEqual(config.time_budget_seconds, 60.0)
        self.assertEqual(config.estimator_allowlist, [])
        self.assertEqual(config.random_seed, 42)
        self.assertTrue(config.run_id)

        self.assertEqual(result.threshold, 0.5)
        self.assertEqual(result.confusion_matrix, [[0, 0], [0, 0]])
        self.assertFalse(result.valid)
        self.assertEqual(result.errors, [])

    def test_warnings_and_errors_are_preserved(self) -> None:
        search = SearchResult(
            run_id="run-002",
            selected_estimator=None,
            warnings=["small validation set"],
            errors=["candidate failed"],
            status="failed",
        )
        metrics = EvaluationResult(
            sample_count=5,
            valid=False,
            errors=["missing probability artifact"],
        )

        self.assertEqual(search.status, SearchStatus.FAILED)
        self.assertEqual(search.warnings, ["small validation set"])
        self.assertEqual(search.errors, ["candidate failed"])
        self.assertEqual(search.to_dict()["status"], "failed")
        self.assertEqual(metrics.errors, ["missing probability artifact"])

    def test_decision_result_serialization(self) -> None:
        decision = DecisionResult(
            decision=Decision.RETRY,
            reason="candidate did not improve enough",
            candidate_metric=0.72,
            baseline_metric=0.70,
            minimum_improvement=0.05,
            retries_remaining=1,
        )

        self.assertEqual(
            decision.to_dict(),
            {
                "decision": "RETRY",
                "reason": "candidate did not improve enough",
                "candidate_metric": 0.72,
                "baseline_metric": 0.70,
                "minimum_improvement": 0.05,
                "retries_remaining": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
