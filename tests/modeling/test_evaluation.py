from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.modeling.evaluation import evaluate_predictions


def _write_artifacts(root: str | Path, labels, probabilities) -> tuple[Path, Path]:
    root_path = Path(root)
    labels_path = root_path / "validation_labels.npy"
    probabilities_path = root_path / "validation_probabilities.npy"
    np.save(labels_path, np.asarray(labels))
    np.save(probabilities_path, np.asarray(probabilities))
    return labels_path, probabilities_path


class EvaluationTests(unittest.TestCase):
    def test_correct_metric_calculation(self) -> None:
        labels = np.array([0, 1, 0, 1, 0, 1])
        probabilities = np.array([0.05, 0.9, 0.4, 0.8, 0.2, 0.55])
        threshold = 0.5
        predictions = (probabilities >= threshold).astype(int)

        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, labels, probabilities
            )
            result = evaluate_predictions(labels_path, probabilities_path, threshold)

        self.assertTrue(result.valid)
        self.assertEqual(result.sample_count, len(labels))
        self.assertAlmostEqual(result.positive_class_rate, float(labels.mean()))
        self.assertAlmostEqual(result.roc_auc, roc_auc_score(labels, probabilities))
        self.assertAlmostEqual(
            result.pr_auc, average_precision_score(labels, probabilities)
        )
        self.assertAlmostEqual(
            result.log_loss, log_loss(labels, probabilities, labels=[0, 1])
        )
        self.assertAlmostEqual(
            result.precision, precision_score(labels, predictions, zero_division=0)
        )
        self.assertAlmostEqual(
            result.recall, recall_score(labels, predictions, zero_division=0)
        )
        self.assertAlmostEqual(
            result.f1, f1_score(labels, predictions, zero_division=0)
        )
        self.assertEqual(
            result.confusion_matrix,
            confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        )
        self.assertEqual(result.threshold, threshold)
        self.assertEqual(result.errors, [])

    def test_threshold_based_predictions_and_confusion_matrix(self) -> None:
        labels = np.array([0, 1, 0, 1, 1, 0])
        probabilities = np.array([0.1, 0.65, 0.8, 0.75, 0.4, 0.3])

        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, labels, probabilities
            )
            result = evaluate_predictions(labels_path, probabilities_path, threshold=0.7)

        self.assertEqual(result.confusion_matrix, [[2, 1], [2, 1]])
        self.assertAlmostEqual(result.precision, 0.5)
        self.assertAlmostEqual(result.recall, 1 / 3)
        self.assertAlmostEqual(result.f1, 0.4)

    def test_mismatched_lengths_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, [0, 1, 0], [0.1, 0.9]
            )
            with self.assertRaisesRegex(ValueError, "same length"):
                evaluate_predictions(labels_path, probabilities_path)

    def test_empty_arrays_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(tmpdir, [], [])
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                evaluate_predictions(labels_path, probabilities_path)

    def test_nan_probabilities_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, [0, 1, 0], [0.1, np.nan, 0.3]
            )
            with self.assertRaisesRegex(ValueError, "NaN or infinite"):
                evaluate_predictions(labels_path, probabilities_path)

    def test_infinite_probabilities_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, [0, 1, 0], [0.1, np.inf, 0.3]
            )
            with self.assertRaisesRegex(ValueError, "NaN or infinite"):
                evaluate_predictions(labels_path, probabilities_path)

    def test_probabilities_outside_range_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, [0, 1, 0], [0.1, 1.1, 0.3]
            )
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                evaluate_predictions(labels_path, probabilities_path)

    def test_invalid_labels_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, [0, 2, 1], [0.1, 0.6, 0.9]
            )
            with self.assertRaisesRegex(ValueError, "binary classes 0 and 1"):
                evaluate_predictions(labels_path, probabilities_path)

    def test_one_class_labels_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, [0, 0, 0], [0.1, 0.2, 0.3]
            )
            with self.assertRaisesRegex(ValueError, "both binary classes"):
                evaluate_predictions(labels_path, probabilities_path)

    def test_invalid_threshold_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, [0, 1, 0], [0.1, 0.8, 0.3]
            )
            with self.assertRaisesRegex(ValueError, "threshold"):
                evaluate_predictions(labels_path, probabilities_path, threshold=1.01)

    def test_missing_artifact_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path = Path(tmpdir) / "validation_labels.npy"
            np.save(labels_path, np.array([0, 1]))
            probabilities_path = Path(tmpdir) / "missing_probabilities.npy"

            with self.assertRaisesRegex(FileNotFoundError, "artifact not found"):
                evaluate_predictions(labels_path, probabilities_path)

    def test_malformed_multidimensional_artifact_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, [[0, 1], [1, 0]], [0.1, 0.9, 0.8, 0.2]
            )
            with self.assertRaisesRegex(ValueError, "one-dimensional"):
                evaluate_predictions(labels_path, probabilities_path)

    def test_metadata_metrics_are_ignored(self) -> None:
        labels = np.array([0, 1, 0, 1])
        probabilities = np.array([0.2, 0.8, 0.1, 0.7])

        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, labels, probabilities
            )
            metadata_path = Path(tmpdir) / "search_metadata.json"
            metadata_path.write_text(
                json.dumps({"roc_auc": 0.0, "pr_auc": 0.0, "log_loss": 99.0}),
                encoding="utf-8",
            )

            result = evaluate_predictions(labels_path, probabilities_path)

        self.assertAlmostEqual(result.roc_auc, roc_auc_score(labels, probabilities))
        self.assertNotEqual(result.roc_auc, 0.0)
        self.assertAlmostEqual(
            result.pr_auc, average_precision_score(labels, probabilities)
        )
        self.assertNotEqual(result.log_loss, 99.0)

    def test_repeated_evaluation_is_deterministic(self) -> None:
        labels = np.array([0, 1, 0, 1, 1, 0])
        probabilities = np.array([0.05, 0.6, 0.4, 0.7, 0.9, 0.2])

        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path, probabilities_path = _write_artifacts(
                tmpdir, labels, probabilities
            )
            first = evaluate_predictions(labels_path, probabilities_path, threshold=0.6)
            second = evaluate_predictions(labels_path, probabilities_path, threshold=0.6)

        self.assertEqual(first.to_dict(), second.to_dict())


if __name__ == "__main__":
    unittest.main()
