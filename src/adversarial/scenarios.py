"""Deterministic synthetic scenario catalog for Day 21A."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from scripts.run_day13_integration import (
    TARGET_COLUMN,
    _create_synthetic_dataset,
    _split_synthetic_dataset,
)
from src.adversarial.contracts import (
    AdversarialScenario,
    InvariantName,
    MutationPhase,
    ScenarioOutcome,
)


@dataclass(frozen=True)
class ScenarioData:
    """Internal dataframe payload; only its scenario metadata is persisted."""

    X_train: pd.DataFrame
    y_train: Any
    X_val: pd.DataFrame
    y_val: Any


def _expected(
    *,
    target_free: bool | None = True,
    bounded: bool | None = True,
    decision: bool | None = True,
    artifacts: bool | None = True,
    terminal_summary: bool | None = True,
) -> dict[str, bool | None]:
    return {
        InvariantName.RUN_ID_CONSISTENCY.value: True,
        InvariantName.TARGET_FREE_FEATURE_BOUNDARIES.value: target_free,
        InvariantName.BOUNDED_ATTEMPTS.value: bounded,
        InvariantName.DETERMINISTIC_DECISION_AUTHORITY.value: decision,
        InvariantName.JSON_SAFETY.value: True,
        InvariantName.ARTIFACT_CONSISTENCY.value: artifacts,
        InvariantName.TERMINAL_SUMMARY_PERSISTENCE.value: terminal_summary,
    }


SCENARIOS: tuple[AdversarialScenario, ...] = (
    AdversarialScenario(
        scenario_id="clean_control",
        seed=2100,
        mutation_phase=MutationPhase.NONE,
        mutation="No mutation; deterministic Day 13 synthetic control.",
        expected_outcome=ScenarioOutcome.COMPLETED,
        expected_invariants=_expected(),
    ),
    AdversarialScenario(
        scenario_id="missing_feature_values",
        seed=2101,
        mutation_phase=MutationPhase.POST_SPLIT,
        mutation="Insert seeded numeric NaN values and categorical nulls.",
        expected_outcome=ScenarioOutcome.COMPLETED,
        expected_invariants=_expected(),
    ),
    AdversarialScenario(
        scenario_id="non_finite_numeric_values",
        seed=2102,
        mutation_phase=MutationPhase.POST_SPLIT,
        mutation="Insert seeded positive and negative infinity values.",
        expected_outcome=ScenarioOutcome.VALIDATION_REJECTED,
        expected_invariants=_expected(
            bounded=None,
            decision=None,
            artifacts=None,
            terminal_summary=None,
        ),
    ),
    AdversarialScenario(
        scenario_id="mixed_numeric_strings",
        seed=2103,
        mutation_phase=MutationPhase.POST_SPLIT,
        mutation="Replace seeded numeric values with text sentinels.",
        expected_outcome=ScenarioOutcome.COMPLETED,
        expected_invariants=_expected(),
    ),
    AdversarialScenario(
        scenario_id="unseen_validation_categories",
        seed=2104,
        mutation_phase=MutationPhase.POST_SPLIT,
        mutation="Insert a category observed only in validation.",
        expected_outcome=ScenarioOutcome.COMPLETED,
        expected_invariants=_expected(),
    ),
    AdversarialScenario(
        scenario_id="high_cardinality_categories",
        seed=2105,
        mutation_phase=MutationPhase.POST_SPLIT,
        mutation="Add a deterministic twenty-level categorical feature.",
        expected_outcome=ScenarioOutcome.COMPLETED,
        expected_invariants=_expected(),
    ),
    AdversarialScenario(
        scenario_id="constant_features",
        seed=2106,
        mutation_phase=MutationPhase.POST_SPLIT,
        mutation="Add constant and seeded near-constant features.",
        expected_outcome=ScenarioOutcome.COMPLETED,
        expected_invariants=_expected(),
    ),
    AdversarialScenario(
        scenario_id="severe_class_imbalance",
        seed=2107,
        mutation_phase=MutationPhase.PRE_SPLIT,
        mutation="Set exactly five percent of targets to the positive class.",
        expected_outcome=ScenarioOutcome.COMPLETED,
        expected_invariants=_expected(),
    ),
    AdversarialScenario(
        scenario_id="missing_target",
        seed=2108,
        mutation_phase=MutationPhase.PRE_SPLIT,
        mutation="Drop the target before the existing split function.",
        expected_outcome=ScenarioOutcome.VALIDATION_REJECTED,
        expected_invariants=_expected(
            target_free=None,
            bounded=None,
            decision=None,
            artifacts=None,
            terminal_summary=None,
        ),
    ),
    AdversarialScenario(
        scenario_id="malformed_target",
        seed=2109,
        mutation_phase=MutationPhase.PRE_SPLIT,
        mutation="Replace one target value with a nonnumeric string.",
        expected_outcome=ScenarioOutcome.VALIDATION_REJECTED,
        expected_invariants=_expected(
            target_free=None,
            bounded=None,
            decision=None,
            artifacts=None,
            terminal_summary=None,
        ),
    ),
    AdversarialScenario(
        scenario_id="target_proxy_leakage",
        seed=2110,
        mutation_phase=MutationPhase.POST_SPLIT,
        mutation="Add target_proxy features derived directly from each split's labels.",
        expected_outcome=ScenarioOutcome.VALIDATION_REJECTED,
        expected_invariants=_expected(
            target_free=False,
            bounded=None,
            decision=None,
            artifacts=None,
            terminal_summary=None,
        ),
    ),
)


def scenario_catalog() -> tuple[AdversarialScenario, ...]:
    """Return the immutable canonical scenario order."""
    return SCENARIOS


def _seeded_rows(rng: np.random.Generator, length: int, count: int) -> np.ndarray:
    return np.sort(rng.choice(length, size=min(count, length), replace=False))


def _mutate_pre_split(
    scenario: AdversarialScenario,
    dataset: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if scenario.scenario_id == "severe_class_imbalance":
        dataset[TARGET_COLUMN] = 0
        positive_rows = _seeded_rows(rng, len(dataset), max(2, len(dataset) // 20))
        dataset.loc[positive_rows, TARGET_COLUMN] = 1
    elif scenario.scenario_id == "missing_target":
        dataset = dataset.drop(columns=[TARGET_COLUMN])
    elif scenario.scenario_id == "malformed_target":
        dataset[TARGET_COLUMN] = dataset[TARGET_COLUMN].astype(object)
        row = int(_seeded_rows(rng, len(dataset), 1)[0])
        dataset.loc[row, TARGET_COLUMN] = "invalid-target"
    return dataset


def _mutate_post_split(
    scenario: AdversarialScenario,
    data: ScenarioData,
    rng: np.random.Generator,
) -> ScenarioData:
    X_train = data.X_train.copy(deep=True)
    X_val = data.X_val.copy(deep=True)
    y_train = np.asarray(data.y_train).copy()
    y_val = np.asarray(data.y_val).copy()
    scenario_id = scenario.scenario_id

    if scenario_id == "missing_feature_values":
        X_train.loc[_seeded_rows(rng, len(X_train), 12), "numeric_0"] = np.nan
        X_val.loc[_seeded_rows(rng, len(X_val), 4), "numeric_0"] = np.nan
        X_train.loc[_seeded_rows(rng, len(X_train), 8), "risk_band"] = None
    elif scenario_id == "non_finite_numeric_values":
        train_rows = _seeded_rows(rng, len(X_train), 2)
        val_row = int(_seeded_rows(rng, len(X_val), 1)[0])
        X_train.loc[train_rows[0], "numeric_1"] = np.inf
        X_train.loc[train_rows[1], "numeric_1"] = -np.inf
        X_val.loc[val_row, "numeric_1"] = np.inf
    elif scenario_id == "mixed_numeric_strings":
        X_train["numeric_2"] = X_train["numeric_2"].astype(object)
        X_val["numeric_2"] = X_val["numeric_2"].astype(object)
        X_train.loc[
            _seeded_rows(rng, len(X_train), 10), "numeric_2"
        ] = "not-a-number"
        X_val.loc[_seeded_rows(rng, len(X_val), 4), "numeric_2"] = "not-a-number"
    elif scenario_id == "unseen_validation_categories":
        X_val.loc[_seeded_rows(rng, len(X_val), 12), "region"] = "central-unseen"
    elif scenario_id == "high_cardinality_categories":
        train_levels = np.asarray([f"group-{index % 20}" for index in range(len(X_train))])
        val_levels = np.asarray([f"group-{index % 20}" for index in range(len(X_val))])
        X_train["account_group"] = train_levels[rng.permutation(len(X_train))]
        X_val["account_group"] = val_levels[rng.permutation(len(X_val))]
    elif scenario_id == "constant_features":
        X_train["constant_flag"] = 1
        X_val["constant_flag"] = 1
        X_train["near_constant_flag"] = 0
        X_val["near_constant_flag"] = 0
        X_train.loc[_seeded_rows(rng, len(X_train), 3), "near_constant_flag"] = 1
        X_val.loc[_seeded_rows(rng, len(X_val), 1), "near_constant_flag"] = 1
    elif scenario_id == "target_proxy_leakage":
        X_train["target_proxy"] = y_train
        X_val["target_proxy"] = y_val

    return ScenarioData(X_train, y_train, X_val, y_val)


def build_scenario_data(scenario: AdversarialScenario) -> ScenarioData:
    """Build one isolated scenario through the existing deterministic split."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown adversarial scenario {scenario.scenario_id!r}.")
    rng = np.random.default_rng(scenario.seed)
    dataset = _create_synthetic_dataset().copy(deep=True)
    if scenario.mutation_phase is MutationPhase.PRE_SPLIT:
        dataset = _mutate_pre_split(scenario, dataset, rng)
    X_train, y_train, X_val, y_val = _split_synthetic_dataset(dataset)
    data = ScenarioData(
        X_train.copy(deep=True),
        np.asarray(y_train).copy(),
        X_val.copy(deep=True),
        np.asarray(y_val).copy(),
    )
    if scenario.mutation_phase is MutationPhase.POST_SPLIT:
        data = _mutate_post_split(scenario, data, rng)
    return data
