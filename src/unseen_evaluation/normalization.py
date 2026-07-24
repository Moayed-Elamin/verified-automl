"""Allowlist-only normalization and exact difference reporting for Day 25."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from src.unseen_evaluation.contracts import RepetitionDifference, RunObservation


def canonicalize_observation(observation: RunObservation) -> dict[str, Any]:
    """Project one raw observation solely for repetition comparison."""
    value = copy.deepcopy(observation.to_dict())
    run_id = observation.run_id
    root = Path(observation.repetition_root).resolve()

    def walk(item: Any, path: str = "") -> Any:
        if isinstance(item, dict):
            projected: dict[str, Any] = {}
            for key, child in item.items():
                child_path = f"{path}/{key}"
                if child_path == "/duration_seconds":
                    projected[key] = "<EXECUTION_DURATION>"
                elif key == "runtime_seconds" and (
                    child_path == "/summary/search_result/runtime_seconds"
                    or (
                        child_path.startswith("/summary/attempt_records/")
                        and child_path.endswith("/search_result/runtime_seconds")
                    )
                ):
                    projected[key] = "<SEARCH_RUNTIME>"
                elif (
                    child_path.startswith("/summary/budget_evidence/deadline/")
                    and key
                    in {
                        "elapsed_active_seconds",
                        "remaining_seconds",
                        "remaining_active_seconds",
                    }
                ):
                    projected[key] = "<ACTIVE_EXECUTION_DURATION>"
                else:
                    projected[key] = walk(child, child_path)
            return projected
        if isinstance(item, list):
            return [walk(child, f"{path}/{index}") for index, child in enumerate(item)]
        if isinstance(item, str):
            if item == run_id:
                return "<RUN_ID>"
            if run_id in item and "request" in path.lower():
                return item.replace(run_id, "<RUN_ID>")
            try:
                relative = Path(item).resolve().relative_to(root).as_posix()
                return "<REPETITION_ROOT>/" + relative.replace(run_id, "<RUN_ID>")
            except (OSError, ValueError):
                return item.replace(run_id, "<RUN_ID>") if item == run_id else item
        return item

    projected = walk(value)
    projected["repetition"] = "<REPETITION>"
    return projected


def compare_observations(
    first: RunObservation, second: RunObservation
) -> tuple[RepetitionDifference, ...]:
    """Return every non-normalized difference with both raw canonical values."""
    left = canonicalize_observation(first)
    right = canonicalize_observation(second)
    differences: list[RepetitionDifference] = []

    def compare(a: Any, b: Any, path: str = "") -> None:
        if type(a) is not type(b):
            differences.append(RepetitionDifference(path or "/", a, b))
            return
        if isinstance(a, dict):
            for key in sorted(set(a) | set(b)):
                escaped = str(key).replace("~", "~0").replace("/", "~1")
                child = f"{path}/{escaped}"
                if key not in a:
                    differences.append(RepetitionDifference(child, None, b[key]))
                elif key not in b:
                    differences.append(RepetitionDifference(child, a[key], None))
                else:
                    compare(a[key], b[key], child)
            return
        if isinstance(a, list):
            for index in range(max(len(a), len(b))):
                child = f"{path}/{index}"
                if index >= len(a):
                    differences.append(RepetitionDifference(child, None, b[index]))
                elif index >= len(b):
                    differences.append(RepetitionDifference(child, a[index], None))
                else:
                    compare(a[index], b[index], child)
            return
        if a != b:
            differences.append(RepetitionDifference(path or "/", a, b))

    compare(left, right)
    return tuple(differences)
