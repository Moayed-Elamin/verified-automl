"""FastAPI application exposing the tracked approval supervisor over HTTP.

The application is a transport layer. It starts sessions, relays one validated
approval decision, and reports status. It holds no decision logic: every
outcome it reports was produced by the existing Day 20A/20B session objects,
whose modules are unchanged.

Route handlers are deliberately synchronous. FastAPI runs a ``def`` handler in
a worker thread, so blocking on a record lock or on a file read never stalls
the event loop. An ``async def`` handler doing the same work would.

Handlers contain no exception handling. Every domain error is raised by the
registry and translated by one handler registered on ``RegistryError``, which
keeps the routes ignorant of how the underlying authorities signal each
condition and lets the whole mapping be tested without HTTP.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from src.api.contracts import (
    ApprovalRequestBody,
    HealthResponse,
    RunRequest,
    RunStatusResponse,
)
from src.api.registry import (
    DEFAULT_MAX_WORKERS,
    RegistryError,
    RunConflictError,
    RunNotFoundError,
    RunRegistry,
    RunRequestError,
    SummaryNotReadyError,
)

# Most specific first. Starlette resolves a handler by walking the exception's
# method resolution order, so registering the base class covers every subclass.
_STATUS_BY_ERROR: tuple[tuple[type[RegistryError], int], ...] = (
    (RunNotFoundError, 404),
    (SummaryNotReadyError, 409),
    (RunConflictError, 409),
    (RunRequestError, 400),
)


def _registry_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Translate one registry error, matching FastAPI's own error envelope."""
    status_code = next(
        (code for error_type, code in _STATUS_BY_ERROR if isinstance(exc, error_type)),
        500,
    )
    return JSONResponse(status_code=status_code, content={"detail": str(exc)})


def create_app(
    artifact_root: Path, *, max_workers: int = DEFAULT_MAX_WORKERS
) -> FastAPI:
    """Build one application owning its registry and worker pool.

    The artifact root is fixed here rather than accepted per request, so a
    client cannot direct the pipeline to write outside the operator's chosen
    root.
    """
    registry = RunRegistry(artifact_root=Path(artifact_root), max_workers=max_workers)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            # Joins in-flight workers, so shutdown can be delayed by up to one
            # search budget. That is preferable to abandoning a run midway
            # through writing its authoritative summary.
            registry.shutdown()

    app = FastAPI(
        title="Agentic AutoML approval API",
        description=__doc__,
        lifespan=lifespan,
    )
    app.state.registry = registry
    app.add_exception_handler(RegistryError, _registry_error_handler)

    @app.get("/health")
    def read_health() -> HealthResponse:
        """Report liveness and how many runs this process is holding."""
        return HealthResponse(status="ok", run_count=registry.run_count())

    @app.post("/runs", status_code=202)
    def create_run(request: RunRequest) -> RunStatusResponse:
        """Start one tracked approval run and return its initial status."""
        return registry.create_run(request)

    @app.get("/runs/{run_id}")
    def read_run(run_id: str) -> RunStatusResponse:
        """Report one run's status, pending approval request, and result."""
        return registry.get_run(run_id)

    @app.post("/runs/{run_id}/approval", status_code=202)
    def create_approval(run_id: str, body: ApprovalRequestBody) -> RunStatusResponse:
        """Authorize or reject the run's pending bounded model search."""
        return registry.submit_approval(run_id, body)

    @app.get("/runs/{run_id}/summary", response_class=Response)
    def read_summary(run_id: str) -> Response:
        """Serve the persisted approval summary byte for byte.

        The response body is the artifact itself. Only this route is
        byte-identical to the file: ``GET /runs/{run_id}`` embeds the same
        summary inside its result, re-encoded by the JSON response.
        """
        return Response(
            content=registry.read_summary_bytes(run_id),
            media_type="application/json",
        )

    return app
