"""Run Day 18B once and persist the Day 19A evidence-grounded report."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_agent_supervisor import run_agent_supervisor
from scripts.run_orchestration_graph import (
    DEFAULT_MINIMUM_IMPROVEMENT,
    DEFAULT_RETRY_BUDGET,
    DEFAULT_TIME_BUDGET_SECONDS,
    _validate_minimum_improvement,
    _validate_retry_budget,
    _validate_run_id,
    _validate_time_budget,
)
from src.agents.reports import build_agent_reports

REPORT_FILENAME = "agent_report.json"


def _generate_run_id() -> str:
    """Return a collision-resistant Day 19A run identifier."""
    return f"day19a-{uuid4().hex[:12]}"


def _report_directory(artifact_root: Path, run_id: str) -> Path:
    return artifact_root / "agentic_automl" / "agent_reports" / run_id


def run_agent_reports(
    artifact_root: str | Path = PROJECT_ROOT / "artifacts",
    run_id: str | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    retry_budget: int = DEFAULT_RETRY_BUDGET,
    minimum_improvement: float = DEFAULT_MINIMUM_IMPROVEMENT,
) -> dict[str, Any]:
    """Execute Day 18B once and write its deterministic four-role report."""
    candidate_run_id = _generate_run_id() if run_id is None else run_id
    resolved_run_id = _validate_run_id(candidate_run_id)
    budget = _validate_time_budget(time_budget_seconds)
    retries = _validate_retry_budget(retry_budget)
    improvement = _validate_minimum_improvement(minimum_improvement)
    artifact_root_path = Path(artifact_root)
    report_dir = _report_directory(artifact_root_path, resolved_run_id)
    if report_dir.exists():
        raise FileExistsError(
            f"Run {resolved_run_id!r} already has report evidence at {report_dir}."
        )

    summary = run_agent_supervisor(
        artifact_root=artifact_root_path,
        run_id=resolved_run_id,
        time_budget_seconds=budget,
        retry_budget=retries,
        minimum_improvement=improvement,
    )
    report_path = report_dir / REPORT_FILENAME
    report = replace(
        build_agent_reports(summary),
        report_artifact_path=str(report_path),
    )
    payload = report.to_dict()

    report_dir.mkdir(parents=True, exist_ok=False)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the deterministic Day 19A evidence-grounded reports."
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
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = run_agent_reports(
        artifact_root=args.artifact_root,
        run_id=args.run_id,
        time_budget_seconds=args.time_budget_seconds,
        retry_budget=args.retry_budget,
        minimum_improvement=args.minimum_improvement,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
