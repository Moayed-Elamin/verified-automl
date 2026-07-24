"""Execute the Day 25 two-run OpenML Adult evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.unseen_evaluation.contracts import Day25Status
from src.unseen_evaluation.runner import run_day25_evaluation


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Day 25 unseen Adult evaluation twice."
    )
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--evaluation-id", default=None)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = run_day25_evaluation(
        artifact_root=args.artifact_root,
        evaluation_id=args.evaluation_id,
    )
    print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    return 0 if report.status is Day25Status.COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
