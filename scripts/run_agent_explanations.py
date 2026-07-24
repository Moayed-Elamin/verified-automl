"""Run Day 19A once and persist an optional grounded Claude explanation."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ValidationError

from scripts.run_agent_reports import run_agent_reports
from scripts.run_orchestration_graph import (
    DEFAULT_MINIMUM_IMPROVEMENT,
    DEFAULT_RETRY_BUDGET,
    DEFAULT_TIME_BUDGET_SECONDS,
    _validate_minimum_improvement,
    _validate_retry_budget,
    _validate_run_id,
    _validate_time_budget,
)
from src.agents.anthropic_advisor import load_anthropic_client_from_environment
from src.agents.explanations import (
    AdvisoryExplanationResult,
    ClaudeExplanationDraft,
    ExplanationBoundaryError,
    ExplanationBudgetRefusalError,
    ExplanationClient,
    ExplanationError,
    ExplanationErrorCode,
    ExplanationStatus,
    GenerationResult,
    build_explanation_prompts,
    validate_explanation_draft,
)
from src.budget.contracts import (
    BudgetPolicy,
    RunBudgetExceededError,
    UsageRecord,
    estimate_cost_usd,
    pricing_for_model,
)

EXPLANATION_FILENAME = "agent_explanation.json"
DEFAULT_MODEL = "claude-sonnet-5"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TIMEOUT_SECONDS = 30.0


def _generate_run_id() -> str:
    return f"day19b-{uuid4().hex[:12]}"


def _explanation_directory(artifact_root: Path, run_id: str) -> Path:
    return artifact_root / "agentic_automl" / "agent_explanations" / run_id


def _validate_model(model: str) -> str:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must not be empty.")
    return model.strip()


def _validate_max_tokens(max_tokens: int) -> int:
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer.")
    return max_tokens


def _validate_timeout(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError("timeout_seconds must be a positive finite number.")
    timeout = float(timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_seconds must be a positive finite number.")
    return timeout


def _failure(error: Exception) -> ExplanationError:
    if isinstance(error, ExplanationBoundaryError):
        code = error.code
    elif isinstance(error, ValidationError):
        code = ExplanationErrorCode.SCHEMA_VALIDATION
    else:
        code = ExplanationErrorCode.MALFORMED_RESPONSE
    return ExplanationError(code=code, message=str(error) or type(error).__name__)


def _budget_evidence(policy: BudgetPolicy, *, timeout_seconds: float) -> dict[str, Any]:
    """Derived retry/timeout ceilings persisted as evidence, not assumptions.

    The SDK retries timeouts too, so one operation's worst case is
    ``timeout x (max_retries + 1)`` plus up to the SDK's 60-second maximum
    accepted Retry-After before each retry — not the raw timeout.
    """
    attempts = policy.anthropic_max_retries + 1
    per_operation = timeout_seconds * attempts + 60.0 * policy.anthropic_max_retries
    return {
        "anthropic_timeout_seconds": timeout_seconds,
        "anthropic_max_retries": policy.anthropic_max_retries,
        "per_operation_ceiling_seconds": per_operation,
        "advisory_boundary_ceiling_seconds": 2 * per_operation,
        "max_input_tokens": policy.max_input_tokens,
        "max_output_tokens": policy.max_output_tokens,
        "max_cost_usd": policy.max_cost_usd,
    }


def _preflight(
    client: Any,
    *,
    system_prompt: str,
    user_prompt: str,
    model: str,
    max_output_tokens: int,
    policy: BudgetPolicy,
) -> None:
    """Refuse over-budget advisory work before any generation request.

    Raises :class:`ExplanationBudgetRefusalError`; the caller records it with
    ``ExplanationStatus.REFUSED`` and never calls ``generate``.
    """
    if pricing_for_model(model) is None:
        raise ExplanationBudgetRefusalError(
            ExplanationErrorCode.UNKNOWN_MODEL_PRICING,
            f"No local pricing entry for model {model!r}; refusing to send.",
        )
    input_tokens = int(
        client.count_tokens(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
        )
    )
    if input_tokens > policy.max_input_tokens:
        raise ExplanationBudgetRefusalError(
            ExplanationErrorCode.INPUT_TOKEN_BUDGET_EXCEEDED,
            f"Counted {input_tokens} input tokens exceeds the "
            f"{policy.max_input_tokens}-token budget.",
        )
    try:
        worst_case_cost = estimate_cost_usd(
            model,
            input_tokens=input_tokens,
            output_tokens=max_output_tokens,
        )
    except RunBudgetExceededError as exc:
        raise ExplanationBudgetRefusalError(
            ExplanationErrorCode.UNKNOWN_MODEL_PRICING, str(exc)
        ) from exc
    if worst_case_cost > policy.max_cost_usd:
        raise ExplanationBudgetRefusalError(
            ExplanationErrorCode.COST_BUDGET_EXCEEDED,
            f"Worst-case cost {worst_case_cost:.4f} USD ({input_tokens} counted "
            f"input tokens plus {max_output_tokens} maximum output tokens) "
            f"exceeds the {policy.max_cost_usd:.2f} USD budget.",
        )


def run_agent_explanations(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
    enable_claude: bool = False,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    explanation_client: ExplanationClient | None = None,
    budget_policy: BudgetPolicy | None = None,
) -> dict[str, Any]:
    """Persist the deterministic report plus an optional validated explanation."""
    candidate_run_id = _generate_run_id() if run_id is None else run_id
    resolved_run_id = _validate_run_id(candidate_run_id)
    budget = _validate_time_budget(time_budget_seconds)
    retries = _validate_retry_budget(retry_budget)
    improvement = _validate_minimum_improvement(minimum_improvement)
    resolved_model = _validate_model(model)
    resolved_max_tokens = _validate_max_tokens(max_tokens)
    resolved_timeout = _validate_timeout(timeout_seconds)
    policy = budget_policy if budget_policy is not None else BudgetPolicy()

    artifact_root_path = Path(artifact_root)
    explanation_dir = _explanation_directory(artifact_root_path, resolved_run_id)
    if explanation_dir.exists():
        raise FileExistsError(
            f"Run {resolved_run_id!r} already has explanation evidence at "
            f"{explanation_dir}."
        )

    report = run_agent_reports(
        artifact_root=artifact_root_path,
        run_id=resolved_run_id,
        time_budget_seconds=budget,
        retry_budget=retries,
        minimum_improvement=improvement,
    )
    explanation_path = explanation_dir / EXPLANATION_FILENAME
    status = ExplanationStatus.DISABLED
    explanation = None
    errors: list[ExplanationError] = []
    usage_payload: dict[str, Any] | None = None
    budget_evidence: dict[str, Any] | None = None

    if enable_claude:
        budget_evidence = _budget_evidence(policy, timeout_seconds=resolved_timeout)
        try:
            client = explanation_client or load_anthropic_client_from_environment(
                max_retries=policy.anthropic_max_retries
            )
            if client is None:
                status = ExplanationStatus.UNAVAILABLE
                errors.append(
                    ExplanationError(
                        code=ExplanationErrorCode.MISSING_CREDENTIALS,
                        message=(
                            "ANTHROPIC_API_KEY is not available; deterministic "
                            "report preserved."
                        ),
                    )
                )
            else:
                system_prompt, user_prompt = build_explanation_prompts(report)
                # Pre-flight refuses over-budget work before any message is
                # sent. Clients predating the Day 24 protocol (no
                # count_tokens) skip pre-flight; their usage is unobservable.
                if hasattr(client, "count_tokens"):
                    _preflight(
                        client,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        model=resolved_model,
                        max_output_tokens=resolved_max_tokens,
                        policy=policy,
                    )
                generated = client.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    output_format=ClaudeExplanationDraft,
                    model=resolved_model,
                    max_tokens=resolved_max_tokens,
                    timeout_seconds=resolved_timeout,
                )
                if isinstance(generated, GenerationResult):
                    draft = generated.parsed
                    if generated.usage is not None:
                        usage_payload = UsageRecord.from_usage(
                            resolved_model, generated.usage
                        ).to_dict()
                else:
                    draft = generated
                explanation = validate_explanation_draft(report, draft)
                status = ExplanationStatus.COMPLETED
        except ExplanationBudgetRefusalError as exc:
            status = ExplanationStatus.REFUSED
            errors.append(_failure(exc))
        except Exception as exc:
            status = ExplanationStatus.FAILED
            errors.append(_failure(exc))

    result = AdvisoryExplanationResult(
        run_id=report["run_id"],
        supervisor_status=report["supervisor_status"],
        final_decision=report.get("final_decision"),
        agent_report=report,
        explanation_status=status,
        explanation=explanation,
        explanation_errors=errors,
        model=resolved_model,
        explanation_artifact_path=str(explanation_path),
        usage=usage_payload,
        budget_evidence=budget_evidence,
    )
    payload = result.model_dump(mode="json")
    explanation_dir.mkdir(parents=True, exist_ok=False)
    explanation_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Day 19B optional grounded Claude explanations."
    )
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--time-budget-seconds", type=float, default=DEFAULT_TIME_BUDGET_SECONDS
    )
    parser.add_argument("--retry-budget", type=int, default=DEFAULT_RETRY_BUDGET)
    parser.add_argument(
        "--minimum-improvement", type=float, default=DEFAULT_MINIMUM_IMPROVEMENT
    )
    parser.add_argument("--enable-claude", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    payload = run_agent_explanations(
        artifact_root=args.artifact_root,
        run_id=args.run_id,
        time_budget_seconds=args.time_budget_seconds,
        retry_budget=args.retry_budget,
        minimum_improvement=args.minimum_improvement,
        enable_claude=args.enable_claude,
        model=args.model,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout_seconds,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
