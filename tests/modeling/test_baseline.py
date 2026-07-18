from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.modeling.baseline import evaluate_dummy_baseline
from src.modeling.schemas import BaselineResult, BaselineType, EvaluationResult


class RecordingDummyClassifier:
    instances: list["RecordingDummyClassifier"] = []

    def __init__(self, strategy=None, random_state=None) -> None:
        self.strategy = strategy
        self.random_state = random_state
        self.fit_X = None
        self.fit_y = None
        self.classes_ = np.array([0, 1])
        self.positive_rate = None
        RecordingDummyClassifier.instances.append(self)

    def fit(self, X, y):
        self.fit_X = np.asarray(X).copy()
        self.fit_y = np.asarray(y).copy()
        self.positive_rate = float(np.mean(self.fit_y))
        return self

    def predict_proba(self, X):
        row_count = np.asarray(X).shape[0]
        positive = np.full(row_count, self.positive_rate, dtype=float)
        return np.column_stack([1.0 - positive, positive])


class BaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        RecordingDummyClassifier.instances.clear()

    def test_training_labels_are_used_for_fitting_not_validation_labels(self) -> None:
        y_train = np.array([0, 0, 0, 1])
        y_val = np.array([1, 1, 0, 1, 0, 1])

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "src.modeling.baseline.DummyClassifier",
                RecordingDummyClassifier,
            ):
                evaluate_dummy_baseline(y_train, y_val, tmpdir, "fit-source")

        classifier = RecordingDummyClassifier.instances[0]
        self.assertEqual(classifier.strategy, "prior")
        self.assertEqual(classifier.random_state, 42)
        self.assertEqual(classifier.fit_X.shape, (len(y_train), 1))
        np.testing.assert_array_equal(classifier.fit_y, y_train)
        self.assertNotEqual(float(np.mean(classifier.fit_y)), float(np.mean(y_val)))

    def test_deterministic_repeated_output_and_artifacts(self) -> None:
        y_train = np.array([0, 0, 1, 1, 1])
        y_val = np.array([0, 1, 0, 1])

        with tempfile.TemporaryDirectory() as tmpdir:
            first = evaluate_dummy_baseline(y_train, y_val, tmpdir, "repeat")
            labels_path = (
                Path(tmpdir)
                / "agentic_automl"
                / "runs"
                / "repeat"
                / "baseline"
                / "baseline_validation_labels.npy"
            )
            probabilities_path = (
                Path(tmpdir)
                / "agentic_automl"
                / "runs"
                / "repeat"
                / "baseline"
                / "baseline_validation_probabilities.npy"
            )
            first_probabilities = np.load(probabilities_path)
            second = evaluate_dummy_baseline(y_train, y_val, tmpdir, "repeat")
            second_probabilities = np.load(probabilities_path)

            self.assertTrue(labels_path.exists())
            self.assertTrue(probabilities_path.exists())
            np.testing.assert_array_equal(np.load(labels_path), y_val)
            np.testing.assert_array_equal(first_probabilities, second_probabilities)
            self.assertEqual(first.to_dict(), second.to_dict())
            self.assertEqual(first.verified_metrics.sample_count, len(y_val))

    def test_evaluator_is_called_with_saved_artifacts_and_threshold(self) -> None:
        y_train = np.array([0, 0, 1, 1])
        y_val = np.array([0, 1, 0, 1])
        verified = EvaluationResult(
            sample_count=4,
            positive_class_rate=0.5,
            roc_auc=0.5,
            pr_auc=0.5,
            log_loss=0.7,
            precision=0.5,
            recall=1.0,
            f1=2 / 3,
            confusion_matrix=[[0, 2], [0, 2]],
            threshold=0.4,
            valid=True,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "src.modeling.baseline.evaluate_predictions",
                return_value=verified,
            ) as evaluator:
                result = evaluate_dummy_baseline(
                    y_train,
                    y_val,
                    tmpdir,
                    "uses-evaluator",
                    threshold=0.4,
                )

            evaluator.assert_called_once()
            labels_path, probabilities_path = evaluator.call_args.args
            self.assertEqual(evaluator.call_args.kwargs, {"threshold": 0.4})
            self.assertEqual(Path(labels_path).name, "baseline_validation_labels.npy")
            self.assertEqual(
                Path(probabilities_path).name,
                "baseline_validation_probabilities.npy",
            )
            self.assertTrue(Path(labels_path).exists())
            self.assertTrue(Path(probabilities_path).exists())

        self.assertIs(result.verified_metrics, verified)

    def test_baseline_result_is_populated(self) -> None:
        y_train = np.array([0, 0, 1, 1, 1])
        y_val = np.array([0, 1, 0, 1])

        with tempfile.TemporaryDirectory() as tmpdir:
            result = evaluate_dummy_baseline(y_train, y_val, tmpdir, "populated")

        self.assertIsInstance(result, BaselineResult)
        self.assertEqual(result.baseline_type, BaselineType.MAJORITY_CLASS)
        self.assertTrue(result.verified_metrics.valid)
        self.assertEqual(result.verified_metrics.sample_count, len(y_val))

    def test_empty_input_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "y_train must not be empty"):
                evaluate_dummy_baseline([], [0, 1], tmpdir, "empty-train")
            with self.assertRaisesRegex(ValueError, "y_val must not be empty"):
                evaluate_dummy_baseline([0, 1], [], tmpdir, "empty-val")

    def test_invalid_labels_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "y_train.*binary classes 0 and 1"):
                evaluate_dummy_baseline([0, 2, 1], [0, 1], tmpdir, "bad-train")
            with self.assertRaisesRegex(ValueError, "y_val.*binary classes 0 and 1"):
                evaluate_dummy_baseline([0, 1], [0, 2], tmpdir, "bad-val")

    def test_one_class_training_labels_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "y_train.*both binary classes"):
                evaluate_dummy_baseline([0, 0, 0], [0, 1], tmpdir, "one-class")

    def test_invalid_threshold_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "threshold"):
                evaluate_dummy_baseline([0, 1], [0, 1], tmpdir, "bad-threshold", 1.1)
            with self.assertRaisesRegex(ValueError, "threshold"):
                evaluate_dummy_baseline([0, 1], [0, 1], tmpdir, "bool-threshold", True)


if __name__ == "__main__":
    unittest.main()
