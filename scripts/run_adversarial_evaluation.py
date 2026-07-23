"""Run the deterministic Day 21A adversarial dataset evaluation matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_orchestration_graph import (
    DEFAULT_MINIMUM_IMPROVEMENT,
    DEFAULT_RETRY_BUDGET,
    DEFAULT_TIME_BUDGET_SECONDS,
    _validate_minimum_improvement,
    _validate_retry_budget,
    _validate_run_id,
    _validate_time_budget,
)
from src.adversarial.contracts import (
    InvariantStatus,
    RobustnessReport,
    RobustnessStatus,
)
from src.adversarial.evaluation import execute_scenario, observed_weaknesses
from src.adversarial.scenarios import scenario_catalog

REPORT_FILENAME = "robustness_report.json"


def _generate_evaluation_id() -> str:
    return f"day21a-{uuid4().hex[:12]}"


def _evaluation_directory(artifact_root: Path, evaluation_id: str) -> Path:
    return artifact_root / "agentic_automl" / "adversarial_runs" / evaluation_id


def run_adversarial_evaluation(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    evaluation_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
) -> dict[str, object]:
    """Execute every canonical scenario and persist one authoritative report."""
    candidate_id = _generate_evaluation_id() if evaluation_id is None else evaluation_id
    resolved_id = _validate_run_id(candidate_id)
    budget = _validate_time_budget(time_budget_seconds)
    retries = _validate_retry_budget(retry_budget)
    improvement = _validate_minimum_improvement(minimum_improvement)
    artifact_root_path = Path(artifact_root)
    evaluation_dir = _evaluation_directory(artifact_root_path, resolved_id)
    if evaluation_dir.exists():
        raise FileExistsError(
            f"Evaluation {resolved_id!r} already has evidence at {evaluation_dir}."
        )

    scenarios = scenario_catalog()
    for scenario in scenarios:
        _validate_run_id(f"{resolved_id}--{scenario.scenario_id}")

    results = [
        execute_scenario(
            scenario,
            evaluation_id=resolved_id,
            artifact_root=evaluation_dir,
            time_budget_seconds=budget,
            retry_budget=retries,
            minimum_improvement=improvement,
        )
        for scenario in scenarios
    ]
    all_expectations_met = all(
        result.outcome_matches
        and all(
            invariant.status is not InvariantStatus.FAILED
            for invariant in result.invariants
        )
        for result in results
    )
    report_path = evaluation_dir / REPORT_FILENAME
    report = RobustnessReport(
        evaluation_id=resolved_id,
        status=(
            RobustnessStatus.COMPLETED
            if all_expectations_met
            else RobustnessStatus.FAILED
        ),
        all_expectations_met=all_expectations_met,
        policy={
            "dataset": "deterministic_synthetic_mutations",
            "time_budget_seconds": budget,
            "retry_budget": retries,
            "minimum_improvement": improvement,
            "approval_behavior": "typed_deterministic_approve",
            "scenario_count": len(scenarios),
        },
        scenario_results=results,
        observed_weaknesses=observed_weaknesses(results),
        report_path=str(report_path),
    )
    payload = report.to_dict()
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = evaluation_dir / f".{REPORT_FILENAME}.tmp"
    temporary_path.write_text(serialized, encoding="utf-8")
    temporary_path.replace(report_path)
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Day 21A deterministic adversarial evaluation matrix."
    )
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--evaluation-id", default=None)
    parser.add_argument(
        "--time-budget-seconds", type=float, default=DEFAULT_TIME_BUDGET_SECONDS
    )
    parser.add_argument("--retry-budget", type=int, default=DEFAULT_RETRY_BUDGET)
    parser.add_argument(
        "--minimum-improvement", type=float, default=DEFAULT_MINIMUM_IMPROVEMENT
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_adversarial_evaluation(
        artifact_root=args.artifact_root,
        evaluation_id=args.evaluation_id,
        time_budget_seconds=args.time_budget_seconds,
        retry_budget=args.retry_budget,
        minimum_improvement=args.minimum_improvement,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
