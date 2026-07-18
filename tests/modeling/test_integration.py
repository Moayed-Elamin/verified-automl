from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_day13_integration import (
    POLICY_SCOPE,
    SYNTHETIC_DATA_NOTES,
    TARGET_COLUMN,
    _create_synthetic_dataset,
    _generate_run_id,
    _is_target_feature_name,
    _split_synthetic_dataset,
    run_day13_integration,
)


class Day13IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary_directory = tempfile.TemporaryDirectory()
        cls.artifact_root = Path(cls.temporary_directory.name) / "artifacts"
        cls.run_id = "day13e1-integration-test"
        cls.summary = run_day13_integration(
            artifact_root=cls.artifact_root,
            run_id=cls.run_id,
            time_budget_seconds=3,
        )
        cls.run_dir = (
            cls.artifact_root / "agentic_automl" / "runs" / cls.run_id
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary_directory.cleanup()

    def test_complete_real_flaml_workflow_and_summary(self):
        summary = self.summary
        self.assertEqual(summary["run_id"], self.run_id)
        self.assertTrue(summary["selected_estimator"])
        self.assertTrue(summary["candidate_evaluation"]["valid"])
        self.assertTrue(summary["baseline"]["verified_metrics"]["valid"])
        self.assertIn(summary["decision"]["decision"], {"ACCEPT", "RETRY", "STOP"})

        candidate = summary["candidate_evaluation"]
        baseline = summary["baseline"]["verified_metrics"]
        self.assertEqual(candidate["sample_count"], baseline["sample_count"])
        self.assertEqual(candidate["threshold"], baseline["threshold"])

        summary_path = self.run_dir / "day13_summary.json"
        self.assertTrue(summary_path.exists())
        saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_summary, summary)

        required_fields = {
            "run_id",
            "policy_scope",
            "synthetic_data_notes",
            "train_dimensions",
            "validation_dimensions",
            "target_balance",
            "train_feature_columns",
            "validation_feature_columns",
            "final_feature_columns",
            "selected_estimator",
            "search_runtime_seconds",
            "candidate_evaluation",
            "baseline",
            "decision",
            "primary_metric",
            "observed_improvement",
            "search_configuration",
            "search_artifact_paths",
            "baseline_artifact_paths",
            "summary_artifact_path",
            "package_versions",
            "warnings",
        }
        self.assertTrue(required_fields.issubset(saved_summary))
        self.assertEqual(
            set(saved_summary["package_versions"]),
            {"python", "numpy", "pandas", "scikit_learn", "flaml"},
        )

    def test_target_is_absent_from_every_feature_boundary(self):
        dataset = _create_synthetic_dataset()
        X_train, _y_train, X_val, _y_val = _split_synthetic_dataset(dataset)
        self.assertNotIn(TARGET_COLUMN, X_train.columns)
        self.assertNotIn(TARGET_COLUMN, X_val.columns)

        self.assertNotIn(TARGET_COLUMN, self.summary["train_feature_columns"])
        self.assertNotIn(TARGET_COLUMN, self.summary["validation_feature_columns"])
        self.assertFalse(
            any(
                _is_target_feature_name(name)
                for name in self.summary["final_feature_columns"]
            )
        )
        self.assertGreater(len(self.summary["final_feature_columns"]), 0)

    def test_artifacts_share_run_id_and_budget_reaches_search(self):
        artifact_paths = [
            *self.summary["search_artifact_paths"].values(),
            *self.summary["baseline_artifact_paths"].values(),
            self.summary["summary_artifact_path"],
        ]
        for artifact_path in artifact_paths:
            path = Path(artifact_path)
            self.assertTrue(path.exists(), path)
            self.assertIn(self.run_id, path.parts)

        metadata_path = Path(self.summary["search_artifact_paths"]["metadata"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["run_id"], self.run_id)
        self.assertEqual(metadata["search_config"]["time_budget_seconds"], 3.0)
        self.assertEqual(metadata["search_config"]["estimator_allowlist"], ["lrl1"])
        self.assertEqual(self.summary["search_configuration"]["time_budget_seconds"], 3.0)

    def test_integration_policy_and_synthetic_notes_are_explicit(self):
        self.assertEqual(self.summary["policy_scope"], POLICY_SCOPE)
        self.assertEqual(POLICY_SCOPE, "integration_validation_only")
        self.assertEqual(self.summary["synthetic_data_notes"], SYNTHETIC_DATA_NOTES)
        self.assertIn("rounded to one decimal", SYNTHETIC_DATA_NOTES[0])
        self.assertEqual(self.summary["primary_metric"], "roc_auc")
        self.assertEqual(self.summary["candidate_evaluation"]["threshold"], 0.5)
        self.assertEqual(self.summary["decision"]["minimum_improvement"], 0.0)
        self.assertEqual(self.summary["decision"]["retries_remaining"], 0)

    def test_generated_run_ids_are_safe_and_not_fixed(self):
        first = _generate_run_id()
        second = _generate_run_id()
        self.assertRegex(first, r"^day13e1-[0-9a-f]{12}$")
        self.assertRegex(second, r"^day13e1-[0-9a-f]{12}$")
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, self.run_id)

    def test_existing_run_directory_is_not_overwritten(self):
        summary_path = self.run_dir / "day13_summary.json"
        original_summary = summary_path.read_text(encoding="utf-8")
        with self.assertRaises(FileExistsError):
            run_day13_integration(
                artifact_root=self.artifact_root,
                run_id=self.run_id,
                time_budget_seconds=3,
            )
        self.assertEqual(summary_path.read_text(encoding="utf-8"), original_summary)

    def test_budget_below_one_second_is_rejected_before_run_creation(self):
        rejected_run_id = "day13e1-rejected-budget"
        with self.assertRaisesRegex(ValueError, "at least 1 second"):
            run_day13_integration(
                artifact_root=self.artifact_root,
                run_id=rejected_run_id,
                time_budget_seconds=0.5,
            )
        rejected_run_dir = (
            self.artifact_root / "agentic_automl" / "runs" / rejected_run_id
        )
        self.assertFalse(rejected_run_dir.exists())


if __name__ == "__main__":
    unittest.main()
