"""Runner and Anthropic-boundary tests for Day 19B."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.run_agent_explanations import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    EXPLANATION_FILENAME,
    main,
    run_agent_explanations,
)
from src.agents.anthropic_advisor import (
    AnthropicExplanationClient,
    load_anthropic_client_from_environment,
)
from src.agents.explanations import (
    ClaudeExplanationDraft,
    ExplanationAPIError,
    ExplanationRefusalError,
    ExplanationTimeoutError,
)
from src.agents.reports import build_agent_reports

from .test_agent_explanations import _valid_draft
from .test_agent_reports import _make_summary


def _report_payload(tmp_path: Path, run_id: str) -> dict:
    return build_agent_reports(
        _make_summary(tmp_path, run_id=run_id, create_artifacts=True)
    ).to_dict()


class CapturingClient:
    def __init__(self, response) -> None:
        self.response = response
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def test_successful_runner_persists_identical_grounded_result(tmp_path) -> None:
    run_id = "day19b-success"
    report = _report_payload(tmp_path, run_id)
    client = CapturingClient(_valid_draft(build_agent_reports(_make_summary(tmp_path / "draft", run_id=run_id))))
    artifact_root = tmp_path / "artifacts"

    with patch(
        "scripts.run_agent_explanations.run_agent_reports", return_value=report
    ) as reports:
        payload = run_agent_explanations(
            artifact_root=artifact_root,
            run_id=run_id,
            time_budget_seconds=1,
            enable_claude=True,
            explanation_client=client,
        )

    reports.assert_called_once_with(
        artifact_root=artifact_root,
        run_id=run_id,
        time_budget_seconds=1.0,
        retry_budget=0,
        minimum_improvement=0.0,
    )
    assert payload["explanation_status"] == "completed"
    assert payload["agent_report"] == report
    assert payload["run_id"] == report["run_id"]
    assert payload["final_decision"] == report["final_decision"]
    assert [item["role"] for item in payload["explanation"]["role_explanations"]] == [
        "data_agent",
        "feature_agent",
        "training_agent",
        "evaluation_agent",
    ]
    path = Path(payload["explanation_artifact_path"])
    assert path.name == EXPLANATION_FILENAME
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert json.loads(json.dumps(payload)) == payload
    assert client.calls[0]["output_format"] is ClaudeExplanationDraft
    assert client.calls[0]["model"] == DEFAULT_MODEL


def test_disabled_mode_preserves_report_without_calling_a_client(tmp_path) -> None:
    run_id = "day19b-disabled"
    report = _report_payload(tmp_path, run_id)
    client = CapturingClient(RuntimeError("must not run"))
    with patch(
        "scripts.run_agent_explanations.run_agent_reports", return_value=report
    ):
        payload = run_agent_explanations(
            artifact_root=tmp_path / "artifacts",
            run_id=run_id,
            time_budget_seconds=1,
            explanation_client=client,
        )

    assert payload["explanation_status"] == "disabled"
    assert payload["explanation"] is None
    assert payload["explanation_errors"] == []
    assert payload["agent_report"] == report
    assert client.calls == []


def test_missing_credentials_is_unavailable_not_a_workflow_failure(tmp_path) -> None:
    run_id = "day19b-no-key"
    report = _report_payload(tmp_path, run_id)
    with patch(
        "scripts.run_agent_explanations.run_agent_reports", return_value=report
    ), patch(
        "scripts.run_agent_explanations.load_anthropic_client_from_environment",
        return_value=None,
    ):
        payload = run_agent_explanations(
            artifact_root=tmp_path / "artifacts",
            run_id=run_id,
            time_budget_seconds=1,
            enable_claude=True,
        )

    assert payload["explanation_status"] == "unavailable"
    assert payload["explanation_errors"][0]["code"] == "missing_credentials"
    assert payload["supervisor_status"] == report["supervisor_status"]
    assert payload["final_decision"] == report["final_decision"]


@pytest.mark.parametrize(
    "error,code",
    [
        (ExplanationTimeoutError("slow"), "timeout"),
        (ExplanationAPIError("down"), "api_error"),
        (ExplanationRefusalError("refused"), "refusal"),
        (ValueError("not structured"), "malformed_response"),
    ],
)
def test_advisory_failures_are_structured_and_preserve_authority(
    tmp_path, error, code
) -> None:
    run_id = f"day19b-{code.replace('_', '-')}"
    report = _report_payload(tmp_path, run_id)
    with patch(
        "scripts.run_agent_explanations.run_agent_reports", return_value=report
    ):
        payload = run_agent_explanations(
            artifact_root=tmp_path / "artifacts",
            run_id=run_id,
            time_budget_seconds=1,
            enable_claude=True,
            explanation_client=CapturingClient(error),
        )

    assert payload["explanation_status"] == "failed"
    assert payload["explanation"] is None
    assert payload["explanation_errors"][0]["code"] == code
    assert payload["agent_report"] == report
    assert payload["final_decision"] == report["final_decision"]


def test_schema_citation_and_authority_failures_are_persisted(tmp_path) -> None:
    for suffix, mutation, expected_code in [
        ("schema", lambda draft: draft.pop("role_explanations"), "schema_validation"),
        (
            "citation",
            lambda draft: draft["overview"][0]["citations"][0].update(
                {"path": "dataset.invented"}
            ),
            "citation_validation",
        ),
        (
            "authority",
            lambda draft: draft.update({"final_decision": "STOP"}),
            "authority_violation",
        ),
        (
            "recommendation",
            lambda draft: draft["process_recommendations"].append(
                {
                    "owner": "supervisor",
                    "name": "invented_next_step",
                    "evidence_paths": ["runtime_warnings"],
                }
            ),
            "recommendation_violation",
        ),
    ]:
        run_id = f"day19b-{suffix}"
        report = _report_payload(tmp_path / suffix, run_id)
        typed_report = build_agent_reports(
            _make_summary(tmp_path / f"draft-{suffix}", run_id=run_id)
        )
        draft = _valid_draft(typed_report)
        mutation(draft)
        with patch(
            "scripts.run_agent_explanations.run_agent_reports", return_value=report
        ):
            payload = run_agent_explanations(
                artifact_root=tmp_path / "artifacts",
                run_id=run_id,
                time_budget_seconds=1,
                enable_claude=True,
                explanation_client=CapturingClient(draft),
            )
        assert payload["explanation_status"] == "failed"
        assert payload["explanation_errors"][0]["code"] == expected_code
        assert payload["agent_report"] == report


def test_existing_evidence_is_rejected_before_day19a_execution(tmp_path) -> None:
    artifact_root = tmp_path / "artifacts"
    run_id = "day19b-existing"
    target = artifact_root / "agentic_automl" / "agent_explanations" / run_id
    target.mkdir(parents=True)
    marker = target / "keep.txt"
    marker.write_text("untouched", encoding="utf-8")

    with patch("scripts.run_agent_explanations.run_agent_reports") as reports:
        with pytest.raises(FileExistsError, match="already has explanation evidence"):
            run_agent_explanations(
                artifact_root=artifact_root,
                run_id=run_id,
                time_budget_seconds=1,
            )
    reports.assert_not_called()
    assert marker.read_text(encoding="utf-8") == "untouched"


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"run_id": ""}, "run_id"),
        ({"time_budget_seconds": 0}, "at least 1 second"),
        ({"retry_budget": -1}, "retry_budget"),
        ({"minimum_improvement": -1}, "minimum_improvement"),
        ({"model": " "}, "model"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"timeout_seconds": float("inf")}, "timeout_seconds"),
    ],
)
def test_invalid_arguments_fail_before_day19a_execution(tmp_path, kwargs, error) -> None:
    with patch("scripts.run_agent_explanations.run_agent_reports") as reports:
        with pytest.raises(ValueError, match=error):
            run_agent_explanations(artifact_root=tmp_path / "artifacts", **kwargs)
    reports.assert_not_called()
    assert not (tmp_path / "artifacts").exists()


def test_generated_id_uses_day19b_namespace(tmp_path) -> None:
    captured: list[str] = []

    def fake_reports(**kwargs):
        captured.append(kwargs["run_id"])
        return _report_payload(tmp_path, kwargs["run_id"])

    with patch(
        "scripts.run_agent_explanations.run_agent_reports", side_effect=fake_reports
    ):
        payload = run_agent_explanations(
            artifact_root=tmp_path / "artifacts", time_budget_seconds=1
        )
    assert len(captured) == 1
    assert re.fullmatch(r"day19b-[0-9a-f]{12}", captured[0])
    assert payload["run_id"] == captured[0]


def test_cli_prints_identical_json(capsys, tmp_path) -> None:
    expected = {"run_id": "day19b-cli", "explanation_status": "disabled"}
    argv = [
        "run_agent_explanations.py",
        "--artifact-root",
        str(tmp_path / "artifacts"),
        "--run-id",
        "day19b-cli",
        "--time-budget-seconds",
        "2",
        "--retry-budget",
        "1",
        "--minimum-improvement",
        "0.1",
        "--enable-claude",
        "--model",
        "test-model",
        "--max-tokens",
        "512",
        "--timeout-seconds",
        "4",
    ]
    with patch.object(sys, "argv", argv), patch(
        "scripts.run_agent_explanations.run_agent_explanations",
        return_value=expected,
    ) as runner:
        main()

    assert json.loads(capsys.readouterr().out) == expected
    runner.assert_called_once_with(
        artifact_root=tmp_path / "artifacts",
        run_id="day19b-cli",
        time_budget_seconds=2.0,
        retry_budget=1,
        minimum_improvement=0.1,
        enable_claude=True,
        model="test-model",
        max_tokens=512,
        timeout_seconds=4.0,
    )


def test_real_adapter_uses_structured_parse_without_tools(monkeypatch) -> None:
    calls: list[dict] = []
    parsed = ClaudeExplanationDraft.model_construct()
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
    )

    class FakeMessages:
        def parse(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", parsed_output=parsed)],
                usage=usage,
            )

    class FakeAnthropic:
        def __init__(self, **kwargs):
            # Day 24: retries are explicit, never an implicit SDK default.
            assert kwargs == {"api_key": "secret", "max_retries": 2}
            self.messages = FakeMessages()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    fake_sdk = SimpleNamespace(
        Anthropic=FakeAnthropic,
        APITimeoutError=type("APITimeoutError", (Exception,), {}),
        APIError=type("APIError", (Exception,), {}),
    )
    monkeypatch.setitem(sys.modules, "anthropic", fake_sdk)
    client = AnthropicExplanationClient("secret")
    result = client.generate(
        system_prompt="system",
        user_prompt="user",
        output_format=ClaudeExplanationDraft,
        model="test-model",
        max_tokens=123,
        timeout_seconds=4.0,
    )

    assert result.parsed is parsed
    assert result.usage is usage
    assert calls == [
        {
            "model": "test-model",
            "max_tokens": 123,
            "timeout": 4.0,
            "system": "system",
            "messages": [{"role": "user", "content": "user"}],
            "output_format": ClaudeExplanationDraft,
        }
    ]
    assert "tools" not in calls[0]
    assert "temperature" not in calls[0]


@pytest.mark.parametrize(
    "response,expected",
    [
        (
            SimpleNamespace(content=[], stop_reason="end_turn"),
            "malformed_response",
        ),
        (
            SimpleNamespace(
                content=[],
                stop_reason="refusal",
                stop_details=SimpleNamespace(reason="policy refusal"),
            ),
            "refusal",
        ),
    ],
)
def test_real_adapter_distinguishes_empty_output_from_refusal(
    monkeypatch, response, expected
) -> None:
    class FakeMessages:
        def parse(self, **_kwargs):
            return response

    class FakeAnthropic:
        def __init__(self, **_kwargs):
            self.messages = FakeMessages()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    fake_sdk = SimpleNamespace(
        Anthropic=FakeAnthropic,
        APITimeoutError=type("APITimeoutError", (Exception,), {}),
        APIError=type("APIError", (Exception,), {}),
    )
    monkeypatch.setitem(sys.modules, "anthropic", fake_sdk)

    with pytest.raises(Exception) as caught:
        AnthropicExplanationClient("secret").generate(
            system_prompt="system",
            user_prompt="user",
            output_format=ClaudeExplanationDraft,
            model="test-model",
            max_tokens=123,
            timeout_seconds=4.0,
        )
    assert caught.value.code.value == expected


def test_environment_loader_does_not_require_credentials(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with patch("dotenv.load_dotenv"):
        assert load_anthropic_client_from_environment() is None
