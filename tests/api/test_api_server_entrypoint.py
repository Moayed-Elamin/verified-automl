"""The entrypoint must make multi-worker operation structurally impossible."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts.run_api_server import DEFAULT_HOST, DEFAULT_PORT, _parse_args, main


def _args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        artifact_root=tmp_path,
        host=DEFAULT_HOST,
        port=DEFAULT_PORT,
        max_workers=4,
    )


def test_main_passes_the_app_object_and_pins_one_worker(tmp_path: Path) -> None:
    """An import string would let uvicorn fork; the object makes it refuse."""
    sentinel = object()
    with (
        patch("scripts.run_api_server._parse_args", return_value=_args(tmp_path)),
        patch("scripts.run_api_server.create_app", return_value=sentinel) as create,
        patch("scripts.run_api_server.uvicorn") as uvicorn_module,
    ):
        assert main() == 0

    create.assert_called_once_with(tmp_path, max_workers=4)
    uvicorn_module.run.assert_called_once()
    call = uvicorn_module.run.call_args
    assert call.args[0] is sentinel
    assert not isinstance(call.args[0], str)
    assert call.kwargs["workers"] == 1
    assert call.kwargs["host"] == DEFAULT_HOST
    assert call.kwargs["port"] == DEFAULT_PORT


def test_defaults_bind_loopback_and_expose_no_worker_flag() -> None:
    with patch("sys.argv", ["run_api_server.py"]):
        args = _parse_args()
    assert args.host == "127.0.0.1"
    assert not hasattr(args, "workers")
