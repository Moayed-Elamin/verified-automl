"""Deterministic adversarial evaluation contracts and helpers."""

from src.adversarial.contracts import (
    AdversarialScenario,
    InvariantName,
    InvariantResult,
    InvariantStatus,
    MutationPhase,
    ObservedError,
    ObservedWeakness,
    RobustnessReport,
    RobustnessStatus,
    ScenarioOutcome,
    ScenarioResult,
)
from src.adversarial.evaluation import execute_scenario, observed_weaknesses
from src.adversarial.scenarios import ScenarioData, build_scenario_data, scenario_catalog

__all__ = [
    "AdversarialScenario",
    "InvariantName",
    "InvariantResult",
    "InvariantStatus",
    "MutationPhase",
    "ObservedError",
    "ObservedWeakness",
    "RobustnessReport",
    "RobustnessStatus",
    "ScenarioData",
    "ScenarioOutcome",
    "ScenarioResult",
    "build_scenario_data",
    "execute_scenario",
    "observed_weaknesses",
    "scenario_catalog",
]
