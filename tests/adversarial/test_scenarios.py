"""Determinism and mutation-boundary tests for the Day 21A catalog."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts.run_day13_integration import TARGET_COLUMN, _create_synthetic_dataset
from src.adversarial.contracts import MutationPhase, ScenarioOutcome
from src.adversarial.scenarios import build_scenario_data, scenario_catalog
from src.orchestration.input_validation import InputValidationError


EXPECTED_OUTCOMES = {
    "clean_control": "completed",
    "missing_feature_values": "completed",
    "non_finite_numeric_values": "validation_rejected",
    "mixed_numeric_strings": "completed",
    "unseen_validation_categories": "completed",
    "high_cardinality_categories": "completed",
    "constant_features": "completed",
    "severe_class_imbalance": "completed",
    "missing_target": "validation_rejected",
    "malformed_target": "validation_rejected",
    "target_proxy_leakage": "validation_rejected",
}


def _scenario(scenario_id):
    return next(item for item in scenario_catalog() if item.scenario_id == scenario_id)


def test_catalog_is_complete_ordered_typed_and_json_safe() -> None:
    catalog = scenario_catalog()

    assert [item.scenario_id for item in catalog] == list(EXPECTED_OUTCOMES)
    assert {item.seed for item in catalog} == set(range(2100, 2111))
    assert [item.expected_outcome.value for item in catalog] == list(
        EXPECTED_OUTCOMES.values()
    )
    assert catalog[0].mutation_phase is MutationPhase.NONE
    assert json.loads(json.dumps([item.to_dict() for item in catalog]))


@pytest.mark.parametrize(
    "scenario_id",
    [item for item in EXPECTED_OUTCOMES if item not in {"missing_target", "malformed_target"}],
)
def test_scenario_data_is_deterministic(scenario_id) -> None:
    first = build_scenario_data(_scenario(scenario_id))
    second = build_scenario_data(_scenario(scenario_id))

    pd.testing.assert_frame_equal(first.X_train, second.X_train)
    pd.testing.assert_frame_equal(first.X_val, second.X_val)
    np.testing.assert_array_equal(first.y_train, second.y_train)
    np.testing.assert_array_equal(first.y_val, second.y_val)


@pytest.mark.parametrize("scenario_id", ["missing_target", "malformed_target"])
def test_pre_split_rejections_are_deterministic_and_unmodified(scenario_id) -> None:
    errors = []
    for _ in range(2):
        with pytest.raises(InputValidationError) as caught:
            build_scenario_data(_scenario(scenario_id))
        errors.append(caught.value.to_dict())
    assert errors[0] == errors[1]


def test_building_scenarios_never_mutates_the_clean_factory_output() -> None:
    before = _create_synthetic_dataset()
    for scenario in scenario_catalog():
        try:
            build_scenario_data(scenario)
        except InputValidationError:
            pass
    after = _create_synthetic_dataset()

    pd.testing.assert_frame_equal(before, after)
    assert TARGET_COLUMN in after.columns


def test_mutations_have_the_declared_observable_shape() -> None:
    missing = build_scenario_data(_scenario("missing_feature_values"))
    non_finite = build_scenario_data(_scenario("non_finite_numeric_values"))
    mixed = build_scenario_data(_scenario("mixed_numeric_strings"))
    unseen = build_scenario_data(_scenario("unseen_validation_categories"))
    high_cardinality = build_scenario_data(_scenario("high_cardinality_categories"))
    constants = build_scenario_data(_scenario("constant_features"))
    imbalanced = build_scenario_data(_scenario("severe_class_imbalance"))
    leakage = build_scenario_data(_scenario("target_proxy_leakage"))

    assert missing.X_train.isna().any().any()
    assert np.isinf(non_finite.X_train["numeric_1"]).any()
    assert "not-a-number" in set(mixed.X_train["numeric_2"])
    assert "central-unseen" not in set(unseen.X_train["region"])
    assert "central-unseen" in set(unseen.X_val["region"])
    assert high_cardinality.X_train["account_group"].nunique() == 20
    assert constants.X_train["constant_flag"].nunique() == 1
    assert constants.X_train["near_constant_flag"].nunique() == 2
    assert int(imbalanced.y_train.sum() + imbalanced.y_val.sum()) == 8
    np.testing.assert_array_equal(leakage.X_train["target_proxy"], leakage.y_train)
    np.testing.assert_array_equal(leakage.X_val["target_proxy"], leakage.y_val)


def test_catalog_outcomes_are_scenario_outcome_contracts() -> None:
    assert all(
        isinstance(item.expected_outcome, ScenarioOutcome)
        for item in scenario_catalog()
    )
