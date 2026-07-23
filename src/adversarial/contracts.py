"""Typed, JSON-safe contracts for Day 21A robustness evaluation."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from typing import Any

from src.modeling.schemas import SerializableContract, coerce_enum

SCENARIO_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class MutationPhase(str, Enum):
    NONE = "none"
    PRE_SPLIT = "pre_split"
    POST_SPLIT = "post_split"


class ScenarioOutcome(str, Enum):
    COMPLETED = "completed"
    VALIDATION_REJECTED = "validation_rejected"
    NODE_RECORDED_FAILURE = "node_recorded_failure"
    UNCAUGHT_EXCEPTION = "uncaught_exception"
    BOUNDED_TERMINATION_FAILURE = "bounded_termination_failure"


class InvariantName(str, Enum):
    RUN_ID_CONSISTENCY = "run_id_consistency"
    TARGET_FREE_FEATURE_BOUNDARIES = "target_free_feature_boundaries"
    BOUNDED_ATTEMPTS = "bounded_attempts"
    DETERMINISTIC_DECISION_AUTHORITY = "deterministic_decision_authority"
    JSON_SAFETY = "json_safety"
    ARTIFACT_CONSISTENCY = "artifact_consistency"
    TERMINAL_SUMMARY_PERSISTENCE = "terminal_summary_persistence"


class InvariantStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


class RobustnessStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"


def _json_copy(value: Any, field_name: str) -> Any:
    copied = copy.deepcopy(value)
    try:
        json.dumps(copied, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{field_name} must be JSON-serializable.") from exc
    return copied


@dataclass(frozen=True)
class AdversarialScenario(SerializableContract):
    scenario_id: str
    seed: int
    mutation_phase: MutationPhase | str
    mutation: str
    expected_outcome: ScenarioOutcome | str
    expected_invariants: dict[str, bool | None]

    def __post_init__(self) -> None:
        scenario_id = str(self.scenario_id).strip()
        if not SCENARIO_ID_PATTERN.fullmatch(scenario_id):
            raise ValueError("scenario_id must be a lowercase path-safe identifier.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
            raise ValueError("seed must be an integer.")
        mutation = str(self.mutation).strip()
        if not mutation:
            raise ValueError("mutation must not be empty.")
        phase = coerce_enum(self.mutation_phase, MutationPhase, "mutation phase")
        outcome = coerce_enum(self.expected_outcome, ScenarioOutcome, "scenario outcome")
        expected: dict[str, bool | None] = {}
        for name, value in self.expected_invariants.items():
            invariant = coerce_enum(name, InvariantName, "invariant name")
            if value is not None and not isinstance(value, bool):
                raise TypeError("expected invariant values must be bool or None.")
            expected[invariant.value] = value
        required = {item.value for item in InvariantName}
        if set(expected) != required:
            raise ValueError("expected_invariants must define every invariant exactly once.")
        object.__setattr__(self, "scenario_id", scenario_id)
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "mutation_phase", phase)
        object.__setattr__(self, "mutation", mutation)
        object.__setattr__(self, "expected_outcome", outcome)
        object.__setattr__(self, "expected_invariants", expected)


@dataclass(frozen=True)
class ObservedError(SerializableContract):
    phase: str
    exception_type: str
    message: str
    validation_issue: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("phase", "exception_type", "message"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"{name} must not be empty.")
            object.__setattr__(self, name, value)
        if self.validation_issue is not None:
            if not isinstance(self.validation_issue, dict):
                raise TypeError("validation_issue must be a mapping or None.")
            object.__setattr__(
                self,
                "validation_issue",
                _json_copy(self.validation_issue, "validation_issue"),
            )


@dataclass(frozen=True)
class InvariantResult(SerializableContract):
    name: InvariantName | str
    status: InvariantStatus | str
    expected: bool | None
    actual: bool | None
    message: str
    evidence_paths: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        name = coerce_enum(self.name, InvariantName, "invariant name")
        status = coerce_enum(self.status, InvariantStatus, "invariant status")
        if self.expected is not None and not isinstance(self.expected, bool):
            raise TypeError("expected must be bool or None.")
        if self.actual is not None and not isinstance(self.actual, bool):
            raise TypeError("actual must be bool or None.")
        if self.expected is None:
            if status is not InvariantStatus.NOT_APPLICABLE or self.actual is not None:
                raise ValueError("not-applicable invariants require expected=actual=None.")
        else:
            required_status = (
                InvariantStatus.PASSED
                if self.actual is self.expected
                else InvariantStatus.FAILED
            )
            if status is not required_status:
                raise ValueError("invariant status must reflect expected versus actual.")
        message = str(self.message).strip()
        if not message:
            raise ValueError("message must not be empty.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "message", message)
        object.__setattr__(
            self, "evidence_paths", [str(item) for item in self.evidence_paths]
        )


@dataclass(frozen=True)
class ObservedWeakness(SerializableContract):
    scenario_id: str
    kind: str
    message: str
    evidence_paths: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not SCENARIO_ID_PATTERN.fullmatch(str(self.scenario_id)):
            raise ValueError("weakness scenario_id must reference a valid scenario.")
        for name in ("kind", "message"):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"{name} must not be empty.")
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "evidence_paths", [str(item) for item in self.evidence_paths]
        )


@dataclass(frozen=True)
class ScenarioResult(SerializableContract):
    scenario: AdversarialScenario
    run_id: str
    observed_outcome: ScenarioOutcome | str
    outcome_matches: bool
    approval_summary: dict[str, Any] | None
    approval_summary_path: str | None
    final_decision: str | None
    attempt_count: int | None
    warnings: dict[str, Any]
    errors: dict[str, Any]
    observed_errors: list[ObservedError]
    artifact_paths: dict[str, Any]
    orphan_artifact_paths: list[str]
    invariants: list[InvariantResult]

    def __post_init__(self) -> None:
        if not isinstance(self.scenario, AdversarialScenario):
            raise TypeError("scenario must be an AdversarialScenario.")
        run_id = str(self.run_id).strip()
        if not run_id:
            raise ValueError("run_id must not be empty.")
        outcome = coerce_enum(self.observed_outcome, ScenarioOutcome, "scenario outcome")
        if outcome is not self.scenario.expected_outcome and self.outcome_matches:
            raise ValueError("outcome_matches cannot be true for a mismatched outcome.")
        if outcome is self.scenario.expected_outcome and not self.outcome_matches:
            raise ValueError("outcome_matches cannot be false for a matched outcome.")
        if self.attempt_count is not None:
            if isinstance(self.attempt_count, bool) or not isinstance(
                self.attempt_count, Integral
            ):
                raise ValueError("attempt_count must be an integer or None.")
            object.__setattr__(self, "attempt_count", int(self.attempt_count))
        if any(not isinstance(item, ObservedError) for item in self.observed_errors):
            raise TypeError("observed_errors must contain ObservedError values.")
        if any(not isinstance(item, InvariantResult) for item in self.invariants):
            raise TypeError("invariants must contain InvariantResult values.")
        if [item.name.value for item in self.invariants] != [
            item.value for item in InvariantName
        ]:
            raise ValueError("invariants must contain every invariant in canonical order.")
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "observed_outcome", outcome)
        object.__setattr__(self, "warnings", _json_copy(self.warnings, "warnings"))
        object.__setattr__(self, "errors", _json_copy(self.errors, "errors"))
        object.__setattr__(
            self, "artifact_paths", _json_copy(self.artifact_paths, "artifact_paths")
        )
        if self.approval_summary is not None:
            object.__setattr__(
                self,
                "approval_summary",
                _json_copy(self.approval_summary, "approval_summary"),
            )
        if self.approval_summary_path is not None:
            object.__setattr__(
                self, "approval_summary_path", str(self.approval_summary_path)
            )
        object.__setattr__(
            self,
            "orphan_artifact_paths",
            [str(item) for item in self.orphan_artifact_paths],
        )


@dataclass(frozen=True)
class RobustnessReport(SerializableContract):
    evaluation_id: str
    status: RobustnessStatus | str
    all_expectations_met: bool
    policy: dict[str, Any]
    scenario_results: list[ScenarioResult]
    observed_weaknesses: list[ObservedWeakness]
    report_path: str

    def __post_init__(self) -> None:
        evaluation_id = str(self.evaluation_id).strip()
        if not evaluation_id:
            raise ValueError("evaluation_id must not be empty.")
        status = coerce_enum(self.status, RobustnessStatus, "robustness status")
        if any(not isinstance(item, ScenarioResult) for item in self.scenario_results):
            raise TypeError("scenario_results must contain ScenarioResult values.")
        if any(
            not isinstance(item, ObservedWeakness)
            for item in self.observed_weaknesses
        ):
            raise TypeError("observed_weaknesses must contain ObservedWeakness values.")
        ids = [item.scenario.scenario_id for item in self.scenario_results]
        if ids != list(dict.fromkeys(ids)):
            raise ValueError("scenario_results must have unique ordered scenario IDs.")
        expected_met = all(
            item.outcome_matches
            and all(
                invariant.status is not InvariantStatus.FAILED
                for invariant in item.invariants
            )
            for item in self.scenario_results
        )
        if bool(self.all_expectations_met) is not expected_met:
            raise ValueError("all_expectations_met must match scenario evidence.")
        required_status = (
            RobustnessStatus.COMPLETED if expected_met else RobustnessStatus.FAILED
        )
        if status is not required_status:
            raise ValueError("report status must match expectation results.")
        report_path = str(self.report_path).strip()
        if not report_path:
            raise ValueError("report_path must not be empty.")
        object.__setattr__(self, "evaluation_id", evaluation_id)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "policy", _json_copy(self.policy, "policy"))
        object.__setattr__(self, "report_path", report_path)
