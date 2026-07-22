"""Typed, evidence-grounded advisory reports for Day 18B supervisor summaries."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from pathlib import Path
from typing import Any

from src.agents.contracts import AgentRole, HandoffStatus, SupervisorStatus
from src.modeling.schemas import Decision, SerializableContract, coerce_enum
from src.orchestration.state import OrchestrationStage


class ReportStatus(str, Enum):
    """Aggregate execution status of one role report."""

    COMPLETED = "completed"
    FAILED = "failed"
    NOT_EXECUTED = "not_executed"


class StatementKind(str, Enum):
    """Authority category for one report statement."""

    VERIFIED_FACT = "verified_fact"
    WARNING = "warning"
    ERROR = "error"
    ADVISORY_RECOMMENDATION = "advisory_recommendation"


@dataclass(frozen=True)
class EvidenceReference(SerializableContract):
    """One resolved pointer into the authoritative Day 18B summary."""

    path: str
    value: Any

    def __post_init__(self) -> None:
        if not str(self.path).strip():
            raise ValueError("evidence path must not be empty.")
        object.__setattr__(self, "path", str(self.path))
        try:
            json.dumps(self.value)
        except (TypeError, ValueError) as exc:
            raise TypeError("evidence value must be JSON-serializable.") from exc


@dataclass(frozen=True)
class ReportStatement(SerializableContract):
    """A grounded fact, diagnostic, or fixed-rule process recommendation."""

    kind: StatementKind | str
    name: str
    message: str
    evidence: list[EvidenceReference]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "kind", coerce_enum(self.kind, StatementKind, "statement kind")
        )
        if not str(self.name).strip():
            raise ValueError("statement name must not be empty.")
        if not str(self.message).strip():
            raise ValueError("statement message must not be empty.")
        if not self.evidence:
            raise ValueError("every report statement must include evidence.")
        if any(not isinstance(item, EvidenceReference) for item in self.evidence):
            raise TypeError("statement evidence must contain EvidenceReference values.")
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "message", str(self.message))


@dataclass(frozen=True)
class AgentInvocationReport(SerializableContract):
    """One role invocation reconstructed from an authoritative handoff."""

    attempt: int
    status: HandoffStatus | str
    input_stage: OrchestrationStage | str
    output_stage: OrchestrationStage | str
    evidence_keys: list[str] = field(default_factory=list)
    error_keys: list[str] = field(default_factory=list)
    decision: Decision | str | None = None
    handoff_evidence: list[EvidenceReference] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, Integral):
            raise ValueError("attempt must be an integer greater than or equal to one.")
        if int(self.attempt) < 1:
            raise ValueError("attempt must be an integer greater than or equal to one.")
        object.__setattr__(self, "attempt", int(self.attempt))
        object.__setattr__(
            self, "status", coerce_enum(self.status, HandoffStatus, "handoff status")
        )
        object.__setattr__(
            self,
            "input_stage",
            coerce_enum(self.input_stage, OrchestrationStage, "input stage"),
        )
        object.__setattr__(
            self,
            "output_stage",
            coerce_enum(self.output_stage, OrchestrationStage, "output stage"),
        )
        if self.decision is not None:
            object.__setattr__(
                self, "decision", coerce_enum(self.decision, Decision, "decision")
            )
        if any(not isinstance(item, EvidenceReference) for item in self.handoff_evidence):
            raise TypeError("handoff_evidence must contain EvidenceReference values.")
        object.__setattr__(
            self, "evidence_keys", [str(item) for item in self.evidence_keys]
        )
        object.__setattr__(self, "error_keys", [str(item) for item in self.error_keys])


@dataclass(frozen=True)
class AgentReport(SerializableContract):
    """Exactly one aggregate report for one supervisor role."""

    role: AgentRole | str
    status: ReportStatus | str
    invocations: list[AgentInvocationReport] = field(default_factory=list)
    statements: list[ReportStatement] = field(default_factory=list)
    recommendations: list[ReportStatement] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", coerce_enum(self.role, AgentRole, "role"))
        object.__setattr__(
            self, "status", coerce_enum(self.status, ReportStatus, "report status")
        )
        if any(not isinstance(item, AgentInvocationReport) for item in self.invocations):
            raise TypeError("invocations must contain AgentInvocationReport values.")
        if any(not isinstance(item, ReportStatement) for item in self.statements):
            raise TypeError("statements must contain ReportStatement values.")
        if any(not isinstance(item, ReportStatement) for item in self.recommendations):
            raise TypeError("recommendations must contain ReportStatement values.")
        if any(
            item.kind is not StatementKind.ADVISORY_RECOMMENDATION
            for item in self.recommendations
        ):
            raise ValueError("recommendations must be advisory_recommendation statements.")
        if self.status is ReportStatus.NOT_EXECUTED and self.invocations:
            raise ValueError("not_executed reports must not contain invocations.")
        if self.status is not ReportStatus.NOT_EXECUTED and not self.invocations:
            raise ValueError("executed reports must contain at least one invocation.")


@dataclass(frozen=True)
class SupervisorRunReport(SerializableContract):
    """Four-role advisory projection over one authoritative supervisor summary."""

    run_id: str
    supervisor_status: SupervisorStatus | str
    final_decision: Decision | str | None
    retries_used: int
    role_reports: list[AgentReport]
    attempt_count: int = 1
    retry_budget: int = 0
    retries_remaining: int = 0
    agent_calls: list[AgentRole | str] = field(default_factory=list)
    node_calls: list[str] = field(default_factory=list)
    errors: dict[str, list[str]] = field(default_factory=dict)
    warnings: dict[str, list[str]] = field(default_factory=dict)
    runtime_warnings: list[str] = field(default_factory=list)
    recommendations: list[ReportStatement] = field(default_factory=list)
    source_summary_path: str | None = None
    report_artifact_path: str | None = None

    def __post_init__(self) -> None:
        if not str(self.run_id).strip():
            raise ValueError("run_id must not be empty.")
        object.__setattr__(self, "run_id", str(self.run_id))
        object.__setattr__(
            self,
            "supervisor_status",
            coerce_enum(self.supervisor_status, SupervisorStatus, "supervisor status"),
        )
        if self.final_decision is not None:
            object.__setattr__(
                self,
                "final_decision",
                coerce_enum(self.final_decision, Decision, "final decision"),
            )
        for name in (
            "attempt_count",
            "retry_budget",
            "retries_used",
            "retries_remaining",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be a non-negative integer.")
            if int(value) < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
            object.__setattr__(self, name, int(value))
        object.__setattr__(
            self,
            "agent_calls",
            [coerce_enum(item, AgentRole, "agent call") for item in self.agent_calls],
        )
        object.__setattr__(self, "node_calls", [str(item) for item in self.node_calls])
        for name in ("errors", "warnings"):
            values = getattr(self, name)
            object.__setattr__(
                self,
                name,
                {
                    str(key): [str(item) for item in messages]
                    for key, messages in values.items()
                },
            )
        expected_roles = list(AgentRole)
        actual_roles = [report.role for report in self.role_reports]
        if actual_roles != expected_roles:
            raise ValueError(
                "role_reports must contain exactly Data, Feature, Training, and "
                "Evaluation reports in supervisor order."
            )
        if any(
            item.kind is not StatementKind.ADVISORY_RECOMMENDATION
            for item in self.recommendations
        ):
            raise ValueError("recommendations must be advisory_recommendation statements.")
        object.__setattr__(
            self, "runtime_warnings", [str(item) for item in self.runtime_warnings]
        )
        if self.source_summary_path is not None:
            object.__setattr__(self, "source_summary_path", str(self.source_summary_path))
        if self.report_artifact_path is not None:
            object.__setattr__(self, "report_artifact_path", str(self.report_artifact_path))


_ROLE_EVIDENCE_PREFIXES: dict[AgentRole, tuple[str, ...]] = {
    AgentRole.DATA: (
        "dataset.source",
        "dataset.target_column",
        "dataset.train_dimensions",
        "dataset.validation_dimensions",
        "error_state.profile",
        "warnings.profile",
        "supervisor_audit.handoffs",
    ),
    AgentRole.FEATURE: (
        "dataset.train_feature_columns",
        "dataset.validation_feature_columns",
        "dataset.post_feature_engineering_columns",
        "dataset.post_feature_engineering_validation_columns",
        "dataset.final_model_feature_columns",
        "error_state.feature_engineering",
        "error_state.preprocess",
        "warnings.feature_engineering",
        "warnings.preprocess",
        "supervisor_audit.handoffs",
    ),
    AgentRole.TRAINING: (
        "policy",
        "search_configuration",
        "search_result",
        "artifact_paths.search",
        "attempt_count",
        "retry_budget",
        "retries_used",
        "retries_remaining",
        "error_state.search",
        "warnings.search",
        "warnings.retry_placeholder",
        "supervisor_audit.handoffs",
    ),
    AgentRole.EVALUATION: (
        "candidate_evaluation",
        "baseline_result",
        "decision_result",
        "final_decision",
        "artifact_paths.baseline_evaluation",
        "error_state.candidate_evaluation",
        "error_state.baseline_evaluation",
        "error_state.decision",
        "warnings.candidate_evaluation",
        "warnings.baseline_evaluation",
        "warnings.decision",
        "supervisor_audit.handoffs",
    ),
}

_ERROR_STAGES = {
    AgentRole.DATA: ("profile",),
    AgentRole.FEATURE: ("feature_engineering", "preprocess"),
    AgentRole.TRAINING: ("search",),
    AgentRole.EVALUATION: (
        "candidate_evaluation",
        "baseline_evaluation",
        "decision",
    ),
}

_WARNING_STAGES = {
    **_ERROR_STAGES,
    AgentRole.TRAINING: ("search", "retry_placeholder"),
}


def _path_is_allowed(role: AgentRole, path: str) -> bool:
    return any(
        path == prefix or path.startswith(f"{prefix}.")
        for prefix in _ROLE_EVIDENCE_PREFIXES[role]
    )


def _resolve_path(summary: Mapping[str, Any], path: str) -> Any:
    value: Any = summary
    for segment in path.split("."):
        if isinstance(value, Mapping):
            if segment not in value:
                raise ValueError(f"evidence path {path!r} does not exist.")
            value = value[segment]
        elif isinstance(value, list) and segment.isdigit():
            index = int(segment)
            if index >= len(value):
                raise ValueError(f"evidence path {path!r} does not exist.")
            value = value[index]
        else:
            raise ValueError(f"evidence path {path!r} does not exist.")
    return value


def build_evidence_reference(
    summary: Mapping[str, Any], role: AgentRole | str, path: str
) -> EvidenceReference:
    """Resolve one role-owned evidence path against the authoritative summary."""
    normalized_role = coerce_enum(role, AgentRole, "role")
    normalized_path = str(path)
    if not _path_is_allowed(normalized_role, normalized_path):
        raise ValueError(
            f"evidence path {normalized_path!r} is not owned by "
            f"{normalized_role.value}."
        )
    value = _resolve_path(summary, normalized_path)
    if normalized_path.startswith("supervisor_audit.handoffs."):
        parts = normalized_path.split(".")
        if len(parts) < 4 or not parts[2].isdigit():
            raise ValueError("handoff evidence must identify one handoff index.")
        handoff = _resolve_path(summary, ".".join(parts[:3]))
        if handoff.get("role") != normalized_role.value:
            raise ValueError(
                f"handoff evidence at {normalized_path!r} belongs to another role."
            )
    return EvidenceReference(path=normalized_path, value=copy.deepcopy(value))


def _statement(
    summary: Mapping[str, Any],
    role: AgentRole,
    kind: StatementKind,
    name: str,
    message: str,
    paths: list[str],
) -> ReportStatement:
    return ReportStatement(
        kind=kind,
        name=name,
        message=message,
        evidence=[build_evidence_reference(summary, role, path) for path in paths],
    )


def _validate_summary(summary: Mapping[str, Any]) -> str:
    if not isinstance(summary, Mapping):
        raise TypeError("summary must be a mapping.")
    run_id = str(summary.get("run_id", ""))
    if not run_id.strip():
        raise ValueError("summary run_id must not be empty.")
    audit = summary.get("supervisor_audit")
    if not isinstance(audit, Mapping):
        raise ValueError("summary must contain supervisor_audit evidence.")
    if str(audit.get("run_id", "")) != run_id:
        raise ValueError("supervisor_audit run_id must match summary run_id.")
    handoffs = audit.get("handoffs")
    if not isinstance(handoffs, list):
        raise ValueError("supervisor_audit.handoffs must be a list.")
    for handoff in handoffs:
        if not isinstance(handoff, Mapping):
            raise ValueError("every supervisor handoff must be a mapping.")
        if str(handoff.get("run_id", "")) != run_id:
            raise ValueError("every handoff run_id must match summary run_id.")
        coerce_enum(handoff.get("role"), AgentRole, "handoff role")
    return run_id


def _build_invocations(
    summary: Mapping[str, Any], role: AgentRole
) -> list[AgentInvocationReport]:
    handoffs = summary["supervisor_audit"]["handoffs"]
    invocations: list[AgentInvocationReport] = []
    for index, handoff in enumerate(handoffs):
        if handoff["role"] != role.value:
            continue
        base = f"supervisor_audit.handoffs.{index}"
        invocations.append(
            AgentInvocationReport(
                attempt=handoff["attempt"],
                status=handoff["status"],
                input_stage=handoff["input_stage"],
                output_stage=handoff["output_stage"],
                evidence_keys=handoff.get("evidence_keys", []),
                error_keys=handoff.get("error_keys", []),
                decision=handoff.get("decision"),
                handoff_evidence=[
                    build_evidence_reference(summary, role, f"{base}.role"),
                    build_evidence_reference(summary, role, f"{base}.attempt"),
                    build_evidence_reference(summary, role, f"{base}.status"),
                    build_evidence_reference(summary, role, f"{base}.input_stage"),
                    build_evidence_reference(summary, role, f"{base}.output_stage"),
                ],
            )
        )
    return invocations


def _base_statements(
    summary: Mapping[str, Any], role: AgentRole
) -> list[ReportStatement]:
    if role is AgentRole.DATA:
        return [
            _statement(
                summary,
                role,
                StatementKind.VERIFIED_FACT,
                "dataset_dimensions",
                "The Data Agent received the recorded synthetic train and validation dimensions.",
                ["dataset.train_dimensions", "dataset.validation_dimensions"],
            ),
            _statement(
                summary,
                role,
                StatementKind.VERIFIED_FACT,
                "target_column",
                "The recorded target column is preserved as run evidence.",
                ["dataset.target_column"],
            ),
        ]
    if role is AgentRole.FEATURE:
        return [
            _statement(
                summary,
                role,
                StatementKind.VERIFIED_FACT,
                "feature_boundaries",
                "The original, engineered, and final model feature boundaries are preserved.",
                [
                    "dataset.train_feature_columns",
                    "dataset.validation_feature_columns",
                    "dataset.post_feature_engineering_columns",
                    "dataset.post_feature_engineering_validation_columns",
                    "dataset.final_model_feature_columns",
                ],
            )
        ]
    if role is AgentRole.TRAINING:
        paths = ["policy", "search_configuration"]
        if summary.get("search_result") is not None:
            paths.append("search_result")
        return [
            _statement(
                summary,
                role,
                StatementKind.VERIFIED_FACT,
                "bounded_search",
                "The bounded search policy and final available training result are preserved.",
                paths,
            )
        ]
    paths = []
    for path in (
        "candidate_evaluation",
        "baseline_result",
        "decision_result",
        "final_decision",
    ):
        if summary.get(path) is not None:
            paths.append(path)
    if not paths:
        return []
    return [
        _statement(
            summary,
            role,
            StatementKind.VERIFIED_FACT,
            "verified_evaluation_and_decision",
            "The independently verified evaluation evidence and deterministic decision are preserved without reinterpretation.",
            paths,
        )
    ]


def _diagnostic_statements(
    summary: Mapping[str, Any], role: AgentRole
) -> tuple[list[ReportStatement], list[ReportStatement]]:
    statements: list[ReportStatement] = []
    recommendations: list[ReportStatement] = []
    errors = summary.get("error_state", {})
    warnings = summary.get("warnings", {})

    for stage in _ERROR_STAGES[role]:
        path = f"error_state.{stage}"
        if errors.get(stage):
            statements.append(
                _statement(
                    summary,
                    role,
                    StatementKind.ERROR,
                    f"{stage}_errors",
                    f"The {stage} stage recorded errors.",
                    [path],
                )
            )
            recommendations.append(
                _statement(
                    summary,
                    role,
                    StatementKind.ADVISORY_RECOMMENDATION,
                    "resolve_recorded_role_error",
                    f"Resolve the recorded {stage} errors before starting another run.",
                    [path],
                )
            )

    for stage in _WARNING_STAGES[role]:
        path = f"warnings.{stage}"
        if warnings.get(stage):
            statements.append(
                _statement(
                    summary,
                    role,
                    StatementKind.WARNING,
                    f"{stage}_warnings",
                    f"The {stage} stage recorded warnings.",
                    [path],
                )
            )
            recommendations.append(
                _statement(
                    summary,
                    role,
                    StatementKind.ADVISORY_RECOMMENDATION,
                    "review_recorded_role_warning",
                    f"Review the recorded {stage} warnings before the next run.",
                    [path],
                )
            )
    return statements, recommendations


def _artifact_statements(
    summary: Mapping[str, Any], role: AgentRole
) -> tuple[list[ReportStatement], list[ReportStatement]]:
    artifact_key = {
        AgentRole.TRAINING: "search",
        AgentRole.EVALUATION: "baseline_evaluation",
    }.get(role)
    if artifact_key is None:
        return [], []

    registry = summary.get("artifact_paths", {}).get(artifact_key, {})
    statements: list[ReportStatement] = []
    missing_paths: list[str] = []
    for attempt_key, fields in registry.items():
        for field_name, artifact_value in fields.items():
            evidence_path = (
                f"artifact_paths.{artifact_key}.{attempt_key}.{field_name}"
            )
            if Path(artifact_value).exists():
                statements.append(
                    _statement(
                        summary,
                        role,
                        StatementKind.VERIFIED_FACT,
                        "registered_artifact",
                        f"The registered {artifact_key} artifact exists.",
                        [evidence_path],
                    )
                )
            else:
                missing_paths.append(evidence_path)
                statements.append(
                    _statement(
                        summary,
                        role,
                        StatementKind.WARNING,
                        "missing_registered_artifact",
                        f"A registered {artifact_key} artifact is missing.",
                        [evidence_path],
                    )
                )
    recommendations = []
    if missing_paths:
        recommendations.append(
            _statement(
                summary,
                role,
                StatementKind.ADVISORY_RECOMMENDATION,
                "restore_missing_run_evidence",
                "Restore or regenerate the missing run evidence before using this report for audit.",
                missing_paths,
            )
        )
    return statements, recommendations


def _role_report(summary: Mapping[str, Any], role: AgentRole) -> AgentReport:
    invocations = _build_invocations(summary, role)
    if not invocations:
        return AgentReport(
            role=role,
            status=ReportStatus.NOT_EXECUTED,
            invocations=[],
        )
    status = (
        ReportStatus.FAILED
        if any(item.status is HandoffStatus.FAILED for item in invocations)
        else ReportStatus.COMPLETED
    )
    statements = _base_statements(summary, role)
    diagnostic_statements, recommendations = _diagnostic_statements(summary, role)
    artifact_statements, artifact_recommendations = _artifact_statements(summary, role)
    statements.extend(diagnostic_statements)
    statements.extend(artifact_statements)
    recommendations.extend(artifact_recommendations)

    if role is AgentRole.TRAINING and len(invocations) > 1:
        recommendations.append(
            _statement(
                summary,
                role,
                StatementKind.ADVISORY_RECOMMENDATION,
                "compare_retry_attempts",
                "Compare the search configuration and artifacts across attempts before changing the search policy for a future run.",
                [
                    "attempt_count",
                    "search_configuration",
                    "artifact_paths.search",
                ],
            )
        )
    if (
        role is AgentRole.TRAINING
        and summary.get("retry_budget", 0) > 0
        and summary.get("retries_used") == summary.get("retry_budget")
        and summary.get("retries_remaining") == 0
    ):
        recommendations.append(
            _statement(
                summary,
                role,
                StatementKind.ADVISORY_RECOMMENDATION,
                "choose_future_budgets_explicitly",
                "If another run is approved, choose its bounded search and retry budgets explicitly before execution.",
                ["retry_budget", "retries_used", "retries_remaining"],
            )
        )
    if role is AgentRole.EVALUATION:
        candidate = summary.get("candidate_evaluation")
        baseline = summary.get("baseline_result")
        invalid_paths: list[str] = []
        if isinstance(candidate, Mapping) and candidate.get("valid") is False:
            invalid_paths.extend(
                ["candidate_evaluation.valid", "candidate_evaluation.errors"]
            )
        verified = baseline.get("verified_metrics") if isinstance(baseline, Mapping) else None
        if isinstance(verified, Mapping) and verified.get("valid") is False:
            invalid_paths.extend(
                [
                    "baseline_result.verified_metrics.valid",
                    "baseline_result.verified_metrics.errors",
                ]
            )
        if invalid_paths:
            recommendations.append(
                _statement(
                    summary,
                    role,
                    StatementKind.ADVISORY_RECOMMENDATION,
                    "resolve_invalid_evaluation_evidence",
                    "Resolve the recorded evaluation evidence errors before starting another run.",
                    invalid_paths,
                )
            )
    return AgentReport(
        role=role,
        status=status,
        invocations=invocations,
        statements=statements,
        recommendations=recommendations,
    )


def build_agent_reports(summary: Mapping[str, Any]) -> SupervisorRunReport:
    """Build exactly four role reports from one authoritative Day 18B summary."""
    run_id = _validate_summary(summary)
    role_reports = [_role_report(summary, role) for role in AgentRole]
    runtime_warnings = [str(item) for item in summary.get("runtime_warnings", [])]
    overall_recommendations: list[ReportStatement] = []
    if runtime_warnings:
        # Runtime warnings are run-level evidence and are not assigned to a role.
        overall_recommendations.append(
            ReportStatement(
                kind=StatementKind.ADVISORY_RECOMMENDATION,
                name="review_runtime_warnings",
                message="Review the recorded runtime warnings before the next run.",
                evidence=[
                    EvidenceReference(path="runtime_warnings", value=runtime_warnings)
                ],
            )
        )
    return SupervisorRunReport(
        run_id=run_id,
        supervisor_status=summary["supervisor_status"],
        final_decision=summary.get("final_decision"),
        retries_used=summary.get("retries_used", 0),
        role_reports=role_reports,
        attempt_count=summary.get("attempt_count", 1),
        retry_budget=summary.get("retry_budget", 0),
        retries_remaining=summary.get("retries_remaining", 0),
        agent_calls=summary.get("agent_calls", []),
        node_calls=summary.get("node_calls", []),
        errors=summary.get("error_state", {}),
        warnings=summary.get("warnings", {}),
        runtime_warnings=runtime_warnings,
        recommendations=overall_recommendations,
        source_summary_path=summary.get("summary_artifact_path"),
    )
