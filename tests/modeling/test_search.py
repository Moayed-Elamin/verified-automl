from __future__ import annotations

import inspect
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.modeling.schemas import MetricName, SearchConfig, SearchStatus
from src.modeling.search import FLAML_AUTOML_INSTALL_COMMAND, run_model_search


class RecordingPreprocessor:
    def __init__(self, train_output=None, val_output=None) -> None:
        self.train_output = train_output
        self.val_output = val_output
        self.fit_calls: list[tuple[pd.DataFrame, np.ndarray | None]] = []
        self.transform_calls: list[pd.DataFrame] = []

    def fit(self, X: pd.DataFrame, y=None):
        y_copy = None if y is None else np.asarray(y).copy()
        self.fit_calls.append((X.copy(), y_copy))
        return self

    def transform(self, X: pd.DataFrame):
        self.transform_calls.append(X.copy())
        if len(self.transform_calls) == 1 and self.train_output is not None:
            return self.train_output
        if len(self.transform_calls) == 2 and self.val_output is not None:
            return self.val_output
        return X.to_numpy(dtype=float)


class IdentityPreprocessor:
    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame):
        return X.to_numpy(dtype=float)


class FakeAutoML:
    instances: list["FakeAutoML"] = []

    def __init__(self) -> None:
        self.fit_kwargs = None
        self.best_estimator = "fake_estimator"
        self.best_config = {"alpha": np.float64(0.2), "depth": np.int64(3)}
        FakeAutoML.instances.append(self)

    def fit(self, **kwargs):
        self.fit_kwargs = kwargs
        return self

    def predict_proba(self, X):
        positive = np.linspace(0.2, 0.8, X.shape[0])
        return np.column_stack([1.0 - positive, positive])


def _sample_data():
    X_train = pd.DataFrame(
        {
            "feature_a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "feature_b": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        }
    )
    y_train = np.array([0, 1, 0, 1, 0, 1])
    X_val = pd.DataFrame(
        {
            "feature_a": [6.0, 7.0, 8.0, 9.0],
            "feature_b": [1.0, 1.0, 0.0, 0.0],
        }
    )
    y_val = np.array([0, 1, 0, 1])
    return X_train, y_train, X_val, y_val


class ModelSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeAutoML.instances.clear()

    @patch("src.modeling.search._load_flaml_automl", return_value=(FakeAutoML, "test-flaml"))
    def test_run_model_search_fits_train_only_and_passes_validation_to_flaml(self, _load):
        X_train, y_train, X_val, y_val = _sample_data()
        preprocessor = RecordingPreprocessor()
        config = SearchConfig(
            primary_metric=MetricName.PR_AUC,
            time_budget_seconds=12,
            estimator_allowlist=["fake_estimator"],
            random_seed=123,
            run_id="unit-run",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_model_search(
                X_train,
                y_train,
                X_val,
                y_val,
                preprocessor,
                config,
                tmpdir,
            )

            self.assertEqual(len(preprocessor.fit_calls), 1)
            self.assertTrue(preprocessor.fit_calls[0][0].equals(X_train))
            np.testing.assert_array_equal(preprocessor.fit_calls[0][1], y_train)
            self.assertEqual(len(preprocessor.transform_calls), 2)
            self.assertTrue(preprocessor.transform_calls[0].equals(X_train))
            self.assertTrue(preprocessor.transform_calls[1].equals(X_val))

            automl = FakeAutoML.instances[0]
            self.assertIsNotNone(automl.fit_kwargs)
            np.testing.assert_array_equal(automl.fit_kwargs["X_train"], X_train.to_numpy())
            np.testing.assert_array_equal(automl.fit_kwargs["y_train"], y_train)
            np.testing.assert_array_equal(automl.fit_kwargs["X_val"], X_val.to_numpy())
            np.testing.assert_array_equal(automl.fit_kwargs["y_val"], y_val)
            self.assertEqual(automl.fit_kwargs["task"], "classification")
            self.assertEqual(automl.fit_kwargs["metric"], "pr_auc")
            self.assertEqual(automl.fit_kwargs["time_budget"], 12)
            self.assertEqual(automl.fit_kwargs["estimator_list"], ["fake_estimator"])
            self.assertEqual(automl.fit_kwargs["seed"], 123)
            self.assertFalse(automl.fit_kwargs["retrain_full"])

            run_dir = Path(tmpdir) / "agentic_automl" / "runs" / "unit-run"
            labels_path = run_dir / "validation_labels.npy"
            probabilities_path = run_dir / "validation_probabilities.npy"
            metadata_path = run_dir / "search_metadata.json"
            self.assertTrue(labels_path.exists())
            self.assertTrue(probabilities_path.exists())
            self.assertTrue(metadata_path.exists())

            np.testing.assert_array_equal(np.load(labels_path), y_val)
            self.assertEqual(np.load(probabilities_path).shape, (len(y_val),))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["run_id"], "unit-run")
            self.assertEqual(metadata["selected_estimator"], "fake_estimator")
            self.assertEqual(metadata["best_config"], {"alpha": 0.2, "depth": 3})
            self.assertEqual(metadata["search_config"]["primary_metric"], "pr_auc")
            self.assertEqual(metadata["training_row_count"], len(X_train))
            self.assertEqual(metadata["validation_row_count"], len(X_val))
            self.assertEqual(metadata["transformed_train_shape"], [len(X_train), 2])
            self.assertEqual(metadata["transformed_validation_shape"], [len(X_val), 2])
            self.assertEqual(metadata["flaml_version"], "test-flaml")
            self.assertEqual(
                metadata["flaml_automl_install_command"], FLAML_AUTOML_INSTALL_COMMAND
            )

            self.assertEqual(result.status, SearchStatus.COMPLETED)
            self.assertEqual(result.run_id, "unit-run")
            self.assertEqual(result.selected_estimator, "fake_estimator")
            self.assertEqual(result.best_config, {"alpha": 0.2, "depth": 3})
            self.assertEqual(result.prediction_artifact_path, str(probabilities_path))
            self.assertEqual(result.label_artifact_path, str(labels_path))
            self.assertEqual(result.warnings, [])
            self.assertEqual(result.errors, [])

    def test_mismatched_training_rows_fail(self):
        X_train, y_train, X_val, y_val = _sample_data()
        with self.assertRaisesRegex(ValueError, "Training row count mismatch"):
            run_model_search(
                X_train,
                y_train[:-1],
                X_val,
                y_val,
                RecordingPreprocessor(),
                SearchConfig(),
                tempfile.gettempdir(),
            )

    def test_mismatched_validation_rows_fail(self):
        X_train, y_train, X_val, y_val = _sample_data()
        with self.assertRaisesRegex(ValueError, "Validation row count mismatch"):
            run_model_search(
                X_train,
                y_train,
                X_val,
                y_val[:-1],
                RecordingPreprocessor(),
                SearchConfig(),
                tempfile.gettempdir(),
            )

    def test_mismatched_feature_columns_fail(self):
        X_train, y_train, X_val, y_val = _sample_data()
        X_val = X_val.rename(columns={"feature_b": "different_feature"})
        with self.assertRaisesRegex(ValueError, "feature columns must match"):
            run_model_search(
                X_train,
                y_train,
                X_val,
                y_val,
                RecordingPreprocessor(),
                SearchConfig(),
                tempfile.gettempdir(),
            )

    def test_empty_datasets_fail(self):
        X_train, y_train, X_val, y_val = _sample_data()
        with self.assertRaisesRegex(ValueError, "X_train must not be empty"):
            run_model_search(
                X_train.iloc[0:0],
                y_train[0:0],
                X_val,
                y_val,
                RecordingPreprocessor(),
                SearchConfig(),
                tempfile.gettempdir(),
            )

    @patch("src.modeling.search._load_flaml_automl", return_value=(FakeAutoML, "test-flaml"))
    def test_invalid_transformed_values_fail(self, _load):
        X_train, y_train, X_val, y_val = _sample_data()
        preprocessor = RecordingPreprocessor(
            val_output=np.array(
                [
                    [0.0, 1.0],
                    [1.0, np.inf],
                    [2.0, 3.0],
                    [4.0, 5.0],
                ]
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "NaN or infinite"):
                run_model_search(
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    preprocessor,
                    SearchConfig(run_id="bad-transform"),
                    tmpdir,
                )

    def test_missing_binary_class_fails(self):
        X_train, y_train, X_val, _y_val = _sample_data()
        with self.assertRaisesRegex(ValueError, "binary classes 0 and 1"):
            run_model_search(
                X_train,
                y_train,
                X_val,
                np.array([0, 0, 0, 0]),
                RecordingPreprocessor(),
                SearchConfig(),
                tempfile.gettempdir(),
            )

    def test_public_signature_has_no_test_set_interface(self):
        signature = inspect.signature(run_model_search)
        self.assertNotIn("X_test", signature.parameters)
        self.assertNotIn("y_test", signature.parameters)
        self.assertFalse(
            any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in signature.parameters.values()
            )
        )

    def test_missing_flaml_dependency_message_is_clear(self):
        from src.modeling import search as search_module

        real_import = __import__

        def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "flaml":
                raise ImportError("blocked flaml import")
            return real_import(name, globals, locals, fromlist, level)

        with patch("builtins.__import__", side_effect=blocked_import):
            with self.assertRaisesRegex(ImportError, "Install the AutoML extra"):
                search_module._load_flaml_automl()

    def test_tiny_real_flaml_integration(self):
        try:
            import flaml
            from flaml import AutoML  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"FLAML AutoML is unavailable: {exc}")

        X_train = pd.DataFrame(
            {
                "feature_a": np.linspace(0.0, 1.0, 20),
                "feature_b": [0.0, 1.0] * 10,
            }
        )
        y_train = np.array([0, 1] * 10)
        X_val = pd.DataFrame(
            {
                "feature_a": np.linspace(0.1, 0.9, 8),
                "feature_b": [0.0, 1.0] * 4,
            }
        )
        y_val = np.array([0, 1] * 4)
        config = SearchConfig(
            time_budget_seconds=1,
            estimator_allowlist=["lrl1"],
            random_seed=42,
            run_id="real-flaml-smoke",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = run_model_search(
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    IdentityPreprocessor(),
                    config,
                    tmpdir,
                )

            self.assertEqual(result.status, SearchStatus.COMPLETED)
            self.assertEqual(result.run_id, "real-flaml-smoke")
            self.assertTrue(result.selected_estimator)
            self.assertTrue(Path(result.label_artifact_path).exists())
            self.assertTrue(Path(result.prediction_artifact_path).exists())
            metadata_path = (
                Path(tmpdir)
                / "agentic_automl"
                / "runs"
                / "real-flaml-smoke"
                / "search_metadata.json"
            )
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["flaml_version"], flaml.__version__)
            self.assertEqual(metadata["search_config"]["estimator_allowlist"], ["lrl1"])


if __name__ == "__main__":
    unittest.main()
