"""Contract and evidence tests for Day 19A four-role reports."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agents.contracts import AgentRole
from src.agents.reports import (
    AgentReport,
    EvidenceReference,
    ReportStatement,
    ReportStatus,
    StatementKind,
    SupervisorRunReport,
    build_agent_reports,
    build_evidence_reference,
)


def _handoff(
    role: str,
    run_id: str,
    attempt: int,
    input_stage: str,
    output_stage: str,
    *,
    status: str = "completed",
    decision: str | None = None,
    error_keys: list[str] | None = None,
) -> dict:
    return {
        "role": role,
        "run_id": run_id,
        "input_stage": input_stage,
        "output_stage": output_stage,
        "status": status,
        "attempt": attempt,
        "evidence_keys": [],
        "error_keys": error_keys or [],
        "decision": decision,
    }


def _make_summary(
    tmp_path: Path,
    *,
    run_id: str = "day19a-contract-run",
    retry: bool = False,
    failed: bool = False,
    final_decision: str = "ACCEPT",
    create_artifacts: bool = True,
) -> dict:
    search_attempts = [1, 2] if retry else [1]
    artifact_paths = {"search": {}, "baseline_evaluation": {}}
    for attempt in search_attempts:
        attempt_key = f"attempt_{attempt}"
        search_path = tmp_path / attempt_key / run_id / "predictions.npy"
        baseline_path = tmp_path / attempt_key / run_id / "baseline.npy"
        if create_artifacts:
            search_path.parent.mkdir(parents=True, exist_ok=True)
            search_path.write_bytes(b"search")
            baseline_path.write_bytes(b"baseline")
        artifact_paths["search"][attempt_key] = {
            "prediction_artifact_path": str(search_path)
        }
        artifact_paths["baseline_evaluation"][attempt_key] = {
            "probabilities_path": str(baseline_path)
        }

    if failed:
        handoffs = [
            _handoff(
                "data_agent",
                run_id,
                1,
                "profile",
                "profile",
                status="failed",
                error_keys=["profile"],
            )
        ]
        artifact_paths = {}
        supervisor_status = "failed"
        errors = {"profile": ["profile stage raised RuntimeError: forced failure"]}
        decision = None
        search_result = None
        candidate = None
        baseline = None
        decision_result = None
    else:
        handoffs = [
            _handoff(
                "data_agent", run_id, 1, "profile", "feature_engineering"
            ),
            _handoff("feature_agent", run_id, 1, "feature_engineering", "search"),
            _handoff(
                "training_agent", run_id, 1, "search", "candidate_evaluation"
            ),
            _handoff(
                "evaluation_agent",
                run_id,
                1,
                "candidate_evaluation",
                "decision" if retry else "finalized",
                decision="RETRY" if retry else final_decision,
            ),
        ]
        if retry:
            handoffs.extend(
                [
                    _handoff(
                        "training_agent",
                        run_id,
                        2,
                        "search",
                        "candidate_evaluation",
                    ),
                    _handoff(
                        "evaluation_agent",
                        run_id,
                        2,
                        "candidate_evaluation",
                        "finalized",
                        decision=final_decision,
                    ),
                ]
            )
        supervisor_status = "completed"
        errors = {}
        decision = final_decision
        search_result = {
            "run_id": run_id,
            "status": "completed",
            "selected_estimator": "lrl1",
        }
        candidate = {"roc_auc": 0.87, "valid": True, "errors": []}
        baseline = {
            "baseline_type": "majority_class",
            "verified_metrics": {"roc_auc": 0.5, "valid": True, "errors": []},
        }
        decision_result = {
            "decision": final_decision,
            "reason": "deterministic gate result",
            "candidate_metric": 0.87,
            "baseline_metric": 0.5,
        }

    return {
        "run_id": run_id,
        "current_stage": "profile" if failed else "finalized",
        "final_decision": decision,
        "supervisor_status": supervisor_status,
        "agent_calls": [item["role"] for item in handoffs],
        "attempt_count": 2 if retry else 1,
        "retry_budget": 1 if retry else 0,
        "retries_used": 1 if retry else 0,
        "retries_remaining": 0,
        "node_calls": [],
        "supervisor_audit": {
            "run_id": run_id,
            "status": supervisor_status,
            "agent_calls": [item["role"] for item in handoffs],
            "handoffs": handoffs,
            "retries_used": 1 if retry else 0,
            "final_decision": decision,
            "errors": errors,
        },
        "dataset": {
            "source": "deterministic_synthetic",
            "target_column": "churned",
            "train_dimensions": [160, 5],
            "validation_dimensions": [40, 5],
            "train_feature_columns": ["tenure", "spend"],
            "validation_feature_columns": ["tenure", "spend"],
            "post_feature_engineering_columns": ["tenure", "spend"],
            "post_feature_engineering_validation_columns": ["tenure", "spend"],
            "final_model_feature_columns": ["numeric__tenure", "numeric__spend"],
        },
        "policy": {
            "primary_metric": "roc_auc",
            "threshold": 0.5,
            "minimum_improvement": 0.0,
            "random_seed": 42,
        },
        "search_configuration": {
            "primary_metric": "roc_auc",
            "time_budget_seconds": 1.0,
            "estimator_allowlist": ["lrl1"],
            "run_id": run_id,
        },
        "search_result": search_result,
        "candidate_evaluation": candidate,
        "baseline_result": baseline,
        "decision_result": decision_result,
        "error_state": errors,
        "warnings": {"retry_placeholder": ["retry consumed"]} if retry else {},
        "runtime_warnings": [],
        "artifact_paths": artifact_paths,
        "summary_artifact_path": str(tmp_path / run_id / "supervisor_summary.json"),
    }


def _report_for(report: SupervisorRunReport, role: AgentRole) -> AgentReport:
    return next(item for item in report.role_reports if item.role is role)


def test_contracts_require_grounded_statements_and_exact_role_order(tmp_path) -> None:
    evidence = EvidenceReference(path="dataset.target_column", value="churned")
    statement = ReportStatement(
        kind=StatementKind.VERIFIED_FACT,
        name="target",
        message="The target is recorded.",
        evidence=[evidence],
    )
    with pytest.raises(ValueError, match="include evidence"):
        ReportStatement(
            kind=StatementKind.VERIFIED_FACT,
            name="ungrounded",
            message="This has no evidence.",
            evidence=[],
        )
    with pytest.raises(ValueError, match="exactly Data"):
        SupervisorRunReport(
            run_id="invalid-order",
            supervisor_status="completed",
            final_decision="ACCEPT",
            retries_used=0,
            role_reports=[],
        )
    assert json.loads(statement.to_json())["evidence"][0]["value"] == "churned"


def test_builder_always_returns_four_ordered_role_reports(tmp_path) -> None:
    summary = _make_summary(tmp_path)
    report = build_agent_reports(summary)

    assert [item.role for item in report.role_reports] == list(AgentRole)
    assert all(item.status is ReportStatus.COMPLETED for item in report.role_reports)
    assert all(len(item.invocations) == 1 for item in report.role_reports)
    assert report.run_id == summary["run_id"]
    assert report.final_decision.value == summary["final_decision"]
    assert [item.value for item in report.agent_calls] == summary["agent_calls"]
    assert report.node_calls == summary["node_calls"]
    assert report.errors == summary["error_state"]
    assert report.warnings == summary["warnings"]
    assert json.loads(report.to_json()) == report.to_dict()


def test_retry_is_grouped_into_one_report_per_role(tmp_path) -> None:
    report = build_agent_reports(_make_summary(tmp_path, retry=True))

    assert len(report.role_reports) == 4
    assert report.attempt_count == 2
    assert report.retry_budget == report.retries_used == 1
    assert report.retries_remaining == 0
    assert len(_report_for(report, AgentRole.DATA).invocations) == 1
    assert len(_report_for(report, AgentRole.FEATURE).invocations) == 1
    training = _report_for(report, AgentRole.TRAINING)
    evaluation = _report_for(report, AgentRole.EVALUATION)
    assert [item.attempt for item in training.invocations] == [1, 2]
    assert [item.attempt for item in evaluation.invocations] == [1, 2]
    assert evaluation.invocations[0].decision.value == "RETRY"
    assert evaluation.invocations[1].decision.value == "ACCEPT"
    assert "compare_retry_attempts" in {
        item.name for item in training.recommendations
    }


def test_failed_run_marks_uninvoked_roles_without_fabricating_evidence(tmp_path) -> None:
    report = build_agent_reports(_make_summary(tmp_path, failed=True))

    data = _report_for(report, AgentRole.DATA)
    assert data.status is ReportStatus.FAILED
    assert len(data.invocations) == 1
    assert "resolve_recorded_role_error" in {
        item.name for item in data.recommendations
    }
    for role in (AgentRole.FEATURE, AgentRole.TRAINING, AgentRole.EVALUATION):
        role_report = _report_for(report, role)
        assert role_report.status is ReportStatus.NOT_EXECUTED
        assert role_report.invocations == []
        assert role_report.statements == []
        assert role_report.recommendations == []


def test_evidence_allowlist_rejects_cross_role_and_wrong_handoff_paths(
    tmp_path,
) -> None:
    summary = _make_summary(tmp_path)
    with pytest.raises(ValueError, match="not owned by data_agent"):
        build_evidence_reference(summary, AgentRole.DATA, "search_result.run_id")
    with pytest.raises(ValueError, match="belongs to another role"):
        build_evidence_reference(
            summary, AgentRole.DATA, "supervisor_audit.handoffs.2.attempt"
        )
    with pytest.raises(ValueError, match="does not exist"):
        build_evidence_reference(summary, AgentRole.TRAINING, "search_result.missing")


def test_missing_artifacts_surface_only_in_the_owning_role(tmp_path) -> None:
    summary = _make_summary(tmp_path, create_artifacts=False)
    report = build_agent_reports(summary)
    training = _report_for(report, AgentRole.TRAINING)
    evaluation = _report_for(report, AgentRole.EVALUATION)
    data = _report_for(report, AgentRole.DATA)
    feature = _report_for(report, AgentRole.FEATURE)

    assert "missing_registered_artifact" in {
        item.name for item in training.statements
    }
    assert "restore_missing_run_evidence" in {
        item.name for item in training.recommendations
    }
    assert "missing_registered_artifact" in {
        item.name for item in evaluation.statements
    }
    assert "restore_missing_run_evidence" in {
        item.name for item in evaluation.recommendations
    }
    assert not any("artifact" in item.name for item in data.statements)
    assert not any("artifact" in item.name for item in feature.statements)
    assert all(
        ref.path.startswith("artifact_paths.search")
        for item in training.recommendations
        if item.name == "restore_missing_run_evidence"
        for ref in item.evidence
    )
    assert all(
        ref.path.startswith("artifact_paths.baseline_evaluation")
        for item in evaluation.recommendations
        if item.name == "restore_missing_run_evidence"
        for ref in item.evidence
    )


def test_reports_preserve_features_metrics_stop_and_decision_authority(tmp_path) -> None:
    summary = _make_summary(tmp_path, final_decision="STOP")
    report = build_agent_reports(summary)
    feature = _report_for(report, AgentRole.FEATURE)
    evaluation = _report_for(report, AgentRole.EVALUATION)

    feature_values = {
        ref.path: ref.value
        for statement in feature.statements
        for ref in statement.evidence
    }
    evaluation_values = {
        ref.path: ref.value
        for statement in evaluation.statements
        for ref in statement.evidence
    }
    assert feature_values["dataset.final_model_feature_columns"] == [
        "numeric__tenure",
        "numeric__spend",
    ]
    assert evaluation_values["candidate_evaluation"]["roc_auc"] == 0.87
    assert evaluation_values["baseline_result"]["verified_metrics"]["roc_auc"] == 0.5
    assert report.final_decision.value == "STOP"
    assert all(
        ref.path != "final_decision"
        for role_report in report.role_reports
        for recommendation in role_report.recommendations
        for ref in recommendation.evidence
    )


def test_invalid_evaluation_uses_only_the_fixed_process_rule(tmp_path) -> None:
    summary = _make_summary(tmp_path)
    summary["candidate_evaluation"]["valid"] = False
    summary["candidate_evaluation"]["errors"] = ["invalid predictions"]
    evaluation = _report_for(build_agent_reports(summary), AgentRole.EVALUATION)

    recommendation = next(
        item
        for item in evaluation.recommendations
        if item.name == "resolve_invalid_evaluation_evidence"
    )
    assert "before starting another run" in recommendation.message
    assert "decision" not in recommendation.message.lower()


def test_report_builder_calls_no_modeling_or_orchestration_functions(tmp_path) -> None:
    summary = _make_summary(tmp_path)
    with patch(
        "src.modeling.search.run_model_search",
        side_effect=AssertionError("search must not run"),
    ), patch(
        "src.modeling.evaluation.evaluate_predictions",
        side_effect=AssertionError("evaluation must not run"),
    ), patch(
        "src.modeling.decision.decide_model_action",
        side_effect=AssertionError("decision must not run"),
    ), patch(
        "src.agents.supervisor.build_supervisor_graph",
        side_effect=AssertionError("supervisor must not run"),
    ):
        report = build_agent_reports(summary)

    assert report.run_id == summary["run_id"]


def test_run_id_mismatches_are_rejected(tmp_path) -> None:
    summary = _make_summary(tmp_path)
    summary["supervisor_audit"]["handoffs"][0]["run_id"] = "different-run"
    with pytest.raises(ValueError, match="handoff run_id"):
        build_agent_reports(summary)
