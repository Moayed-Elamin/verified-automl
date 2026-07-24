"""CLI for Day 22 deterministic structured agent evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent_evaluation.runner import run_structured_agent_evaluation


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--evaluation-id")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--time-budget-seconds", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = run_structured_agent_evaluation(
        artifact_root=args.artifact_root,
        evaluation_id=args.evaluation_id,
        repetitions=args.repetitions,
        time_budget_seconds=args.time_budget_seconds,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
