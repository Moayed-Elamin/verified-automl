"""Narrow normalization used only for repetition comparison."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from src.agent_evaluation.contracts import ObservedBehavior


def _relative_path(value: str, root: Path, run_id: str) -> str:
    try:
        relative = Path(value).resolve().relative_to(
            root.resolve()
        ).as_posix()
        return "<REPETITION_ROOT>/" + relative.replace(run_id, "<RUN_ID>")
    except (OSError, ValueError):
        return value


def canonicalize_observation(observed: ObservedBehavior) -> dict[str, Any]:
    """Return an allowlist-normalized copy without changing raw evidence."""
    value = copy.deepcopy(observed.to_dict())
    run_id = observed.run_id
    root = Path(observed.repetition_root)

    def walk(item: Any, path: str = "") -> Any:
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                child_path = f"{path}/{key}"
                if key == "duration_seconds" and path == "":
                    result[key] = "<DURATION>"
                elif key == "runtime_seconds" and (
                    child_path == "/summary/search_result/runtime_seconds"
                    or (
                        child_path.startswith("/summary/attempt_records/")
                        and child_path.endswith("/search_result/runtime_seconds")
                    )
                ):
                    result[key] = "<SEARCH_RUNTIME>"
                else:
                    result[key] = walk(child, child_path)
            return result
        if isinstance(item, list):
            return [walk(child, f"{path}/{index}") for index, child in enumerate(item)]
        if isinstance(item, str):
            if item == run_id:
                return "<RUN_ID>"
            if run_id in item and ("request" in path.lower()):
                return "<REQUEST_ID>"
            return _relative_path(item, root, run_id)
        return item

    normalized = walk(value)
    normalized["repetition"] = "<REPETITION>"
    return normalized


def differing_json_pointers(left: Any, right: Any, path: str = "") -> list[str]:
    """Return deterministic JSON Pointer locations that differ."""
    if type(left) is not type(right):
        return [path or "/"]
    if isinstance(left, dict):
        differences: list[str] = []
        for key in sorted(set(left) | set(right)):
            child = f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"
            if key not in left or key not in right:
                differences.append(child)
            else:
                differences.extend(differing_json_pointers(left[key], right[key], child))
        return differences
    if isinstance(left, list):
        differences = []
        for index in range(max(len(left), len(right))):
            child = f"{path}/{index}"
            if index >= len(left) or index >= len(right):
                differences.append(child)
            else:
                differences.extend(differing_json_pointers(left[index], right[index], child))
        return differences
    return [] if left == right else [path or "/"]
