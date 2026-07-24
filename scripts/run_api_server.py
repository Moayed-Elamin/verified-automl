"""Serve the Day 23 approval API from a single local process.

The registry holds sessions, locks, and a worker pool as in-process state, and
the LangGraph checkpointer is a process-local ``InMemorySaver``, so exactly one
worker process is required. Two enforcement points make that structural rather
than advisory:

* the application **object** is passed to ``uvicorn.run``, never an import
  string, which makes uvicorn refuse to start at all under ``--workers`` or
  ``--reload`` instead of forking;
* ``workers=1`` is pinned explicitly, so an ambient ``WEB_CONCURRENCY`` cannot
  turn that refusal into a bare startup failure.

There is deliberately no ``--workers`` flag: its only non-default value would
make the server exit instead of starting.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn

from src.api.app import create_app
from src.api.registry import DEFAULT_MAX_WORKERS

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    app = create_app(args.artifact_root, max_workers=args.max_workers)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=1,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
