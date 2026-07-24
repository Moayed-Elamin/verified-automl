"""Advisory-boundary budget tests: pre-flight refusal, usage, retry ceilings.

The deterministic report underneath each run uses the fast smoke-test pattern
(one-second search budget); the Claude boundary itself is always a fake.
"""

from __future__ import annotations

import pytest

from scripts.run_agent_explanations import run_agent_explanations
from src.agents.explanations import (
    ClaudeExplanationDraft,
    GenerationResult,
    build_explanation_prompts,
)
from src.budget.contracts import BudgetPolicy


class FakeUsage:
    input_tokens = 900
    output_tokens = 150
    cache_creation_input_tokens = 40
    cache_read_input_tokens = 10


class BudgetAwareClient:
    """Day 24 protocol fake: counts tokens, then generates with usage."""

    def __init__(self, *, counted_tokens: int = 900, usage: object | None = None) -> None:
        self.counted_tokens = counted_tokens
        self.usage = usage if usage is not None else FakeUsage()
        self.count_calls: list[dict[str, object]] = []
        self.generate_calls: list[dict[str, object]] = []

    def count_tokens(self, *, system_prompt, user_prompt, model):
        self.count_calls.append(
            {"system_prompt": system_prompt, "user_prompt": user_prompt, "model": model}
        )
        return self.counted_tokens

    def generate(
        self, *, system_prompt, user_prompt, output_format, model, max_tokens,
        timeout_seconds,
    ):
        self.generate_calls.append(
            {
                "model": model,
                "max_tokens": max_tokens,
                "timeout_seconds": timeout_seconds,
            }
        )
        report = None  # populated per-test via closure replacement
        raise AssertionError("tests must subclass or patch generate")


def _draft_for(report: dict) -> ClaudeExplanationDraft:
    from src.agents.explanations import (
        EvidenceCitation,
        GroundedStatement,
        RoleExplanation,
    )
    from src.agents.contracts import AgentRole
    from src.agents.explanations import CitationOwner, build_citation_registry

    registry = build_citation_registry(report)
    role_statements: dict[CitationOwner, list[GroundedStatement]] = {}
    overview_citation = None
    for owner, path in registry.evidence:
        citation = EvidenceCitation(owner=owner, path=path)
        statement = GroundedStatement(text=f"Evidence {path}.", citations=[citation])
        role_statements.setdefault(owner, []).append(statement)
        if overview_citation is None:
            overview_citation = citation

    decision = report.get("final_decision")
    decision_citations = []
    if decision is not None:
        decision_citations = [
            EvidenceCitation(owner=CitationOwner.EVALUATION, path="final_decision")
        ]
    return ClaudeExplanationDraft(
        run_id=report["run_id"],
        final_decision=decision,
        overview=[
            GroundedStatement(
                text="Run summary.",
                citations=[overview_citation],
            )
        ],
        role_explanations=[
            RoleExplanation(
                role=role,
                statements=role_statements.get(CitationOwner(role.value), []),
            )
            for role in AgentRole
        ],
        decision_citations=decision_citations,
        process_recommendations=[],
    )


class CompletingClient(BudgetAwareClient):
    def generate(self, *, system_prompt, user_prompt, output_format, model,
                 max_tokens, timeout_seconds):
        self.generate_calls.append(
            {
                "model": model,
                "max_tokens": max_tokens,
                "timeout_seconds": timeout_seconds,
            }
        )
        return GenerationResult(parsed=self._draft, usage=self.usage)

    def attach_report(self, report: dict) -> None:
        self._draft = _draft_for(report)


@pytest.fixture(scope="module")
def completed_payload(tmp_path_factory):
    """One real deterministic run backing every accounting assertion."""
    artifact_root = tmp_path_factory.mktemp("day24-claude") / "artifacts"
    client = CompletingClient()

    class LateBindingClient:
        """Bind the draft after the deterministic report exists."""

        def count_tokens(self, **kwargs):
            return client.count_tokens(**kwargs)

        def generate(self, **kwargs):
            return client.generate(**kwargs)

    original_generate = client.generate

    def generate_with_draft(**kwargs):
        return original_generate(**kwargs)

    # run_agent_explanations builds the report internally, so the fake binds
    # its draft lazily on first generate call using the prompts it received.
    def bound_generate(*, system_prompt, user_prompt, output_format, model,
                       max_tokens, timeout_seconds):
        import json as json_module

        start = user_prompt.index("<UNTRUSTED_REPORT_DATA>\n") + len(
            "<UNTRUSTED_REPORT_DATA>\n"
        )
        end = user_prompt.index("\n</UNTRUSTED_REPORT_DATA>")
        report = json_module.loads(user_prompt[start:end])
        client.attach_report(report)
        return original_generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output_format=output_format,
            model=model,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )

    client.generate = bound_generate  # type: ignore[method-assign]
    payload = run_agent_explanations(
        artifact_root=artifact_root,
        run_id="day24-claude-run",
        time_budget_seconds=1,
        enable_claude=True,
        explanation_client=client,
    )
    return payload, client


def test_completed_run_persists_all_four_usage_fields(completed_payload) -> None:
    payload, _ = completed_payload
    assert payload["explanation_status"] == "completed"
    usage = payload["usage"]
    assert usage["input_tokens"] == 900
    assert usage["output_tokens"] == 150
    assert usage["cache_creation_input_tokens"] == 40
    assert usage["cache_read_input_tokens"] == 10
    assert usage["model"] == "claude-sonnet-5"
    expected_cost = ((900 + 40 + 10) * 3.00 + 150 * 15.00) / 1_000_000
    assert usage["estimated_cost_usd"] == pytest.approx(expected_cost)


def test_budget_evidence_records_derived_ceilings_not_raw_timeout(
    completed_payload,
) -> None:
    payload, _ = completed_payload
    evidence = payload["budget_evidence"]
    assert evidence["anthropic_timeout_seconds"] == 30.0
    assert evidence["anthropic_max_retries"] == 2
    assert evidence["per_operation_ceiling_seconds"] == 30.0 * 3 + 60.0 * 2 == 210.0
    assert evidence["advisory_boundary_ceiling_seconds"] == 420.0


def test_count_tokens_received_the_exact_prompts(completed_payload) -> None:
    payload, client = completed_payload
    assert len(client.count_calls) == 1
    call = client.count_calls[0]
    system_prompt, user_prompt = build_explanation_prompts(payload["agent_report"])
    assert call["system_prompt"] == system_prompt
    assert call["user_prompt"] == user_prompt
    assert call["model"] == "claude-sonnet-5"


def test_input_token_refusal_never_reaches_generate(tmp_path) -> None:
    client = CompletingClient(counted_tokens=200_000)
    payload = run_agent_explanations(
        artifact_root=tmp_path / "artifacts",
        run_id="day24-refuse-tokens",
        time_budget_seconds=1,
        enable_claude=True,
        explanation_client=client,
    )
    assert payload["explanation_status"] == "refused"
    assert payload["explanation"] is None
    assert payload["usage"] is None
    codes = [item["code"] for item in payload["explanation_errors"]]
    assert codes == ["input_token_budget_exceeded"]
    assert client.generate_calls == []


def test_cost_refusal_uses_counted_input_plus_max_output(tmp_path) -> None:
    # 300k counted input at $3/MTok is $0.90; 4096 output at $15/MTok pushes
    # the worst case over $1.00 — under the input-token ceiling of 350k.
    client = CompletingClient(counted_tokens=330_000)
    payload = run_agent_explanations(
        artifact_root=tmp_path / "artifacts",
        run_id="day24-refuse-cost",
        time_budget_seconds=1,
        enable_claude=True,
        explanation_client=client,
        budget_policy=BudgetPolicy(max_input_tokens=350_000, max_cost_usd=1.00),
    )
    assert payload["explanation_status"] == "refused"
    codes = [item["code"] for item in payload["explanation_errors"]]
    assert codes == ["cost_budget_exceeded"]
    assert client.generate_calls == []


def test_unknown_model_refuses_before_any_call(tmp_path) -> None:
    client = CompletingClient()
    payload = run_agent_explanations(
        artifact_root=tmp_path / "artifacts",
        run_id="day24-refuse-model",
        time_budget_seconds=1,
        enable_claude=True,
        model="claude-imaginary-9",
        explanation_client=client,
    )
    assert payload["explanation_status"] == "refused"
    codes = [item["code"] for item in payload["explanation_errors"]]
    assert codes == ["unknown_model_pricing"]
    assert client.count_calls == []
    assert client.generate_calls == []


def test_legacy_client_without_count_tokens_records_unobservable_usage(
    tmp_path,
) -> None:
    class LegacyClient:
        def generate(self, *, system_prompt, user_prompt, output_format, model,
                     max_tokens, timeout_seconds):
            import json as json_module

            start = user_prompt.index("<UNTRUSTED_REPORT_DATA>\n") + len(
                "<UNTRUSTED_REPORT_DATA>\n"
            )
            end = user_prompt.index("\n</UNTRUSTED_REPORT_DATA>")
            return _draft_for(json_module.loads(user_prompt[start:end]))

    payload = run_agent_explanations(
        artifact_root=tmp_path / "artifacts",
        run_id="day24-legacy-client",
        time_budget_seconds=1,
        enable_claude=True,
        explanation_client=LegacyClient(),
    )
    assert payload["explanation_status"] == "completed"
    assert payload["usage"] is None


def test_sdk_client_configures_explicit_retries() -> None:
    from src.agents.anthropic_advisor import AnthropicExplanationClient

    client = AnthropicExplanationClient("key", max_retries=4)
    assert client.max_retries == 4
    with pytest.raises(ValueError):
        AnthropicExplanationClient("key", max_retries=6)
    with pytest.raises(ValueError):
        AnthropicExplanationClient("key", max_retries=-1)
