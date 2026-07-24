# Day 23 API Endpoint

## Outcome

Day 23 puts a local HTTP API in front of the Day 20B tracked approval
supervisor, including the human-in-the-loop approval interrupt. Before this,
the pipeline was reachable only from a terminal: `scripts/run_tracked_approval_supervisor.py`
started a session, printed the pending request, and blocked on `input()` until
a human typed a decision.

The API is a transport layer. It starts sessions, relays one validated approval
decision, and reports status. It computes nothing.

Three new files, no existing file modified: `src/api/` (contracts, registry,
app), `scripts/run_api_server.py`, and `tests/api/`. No new dependency —
`fastapi`, `uvicorn`, `starlette`, `pydantic`, and `httpx` were already pinned
in `requirements.txt`.

## Authority Boundary

No decision logic moved into the API. `src.modeling.decision.decide_model_action`
remains the only decision authority, and every outcome the API reports was
produced by the existing session objects.

- Nothing under `src/orchestration/`, `src/modeling/`, `src/agents/`,
  `src/tracking/`, `src/adversarial/`, or `src/agent_evaluation/` was changed.
- `scripts/run_approval_supervisor.py` and
  `scripts/run_tracked_approval_supervisor.py` were not changed.
- The new layer imports from them; they never import from it.
- The `_validate_run_id`, `_validate_time_budget`, `_validate_retry_budget`, and
  `_validate_minimum_improvement` helpers in `scripts.run_orchestration_graph`
  remain the only value-policy authority. The API's request models declare no
  value constraints, so those helpers still decide what a legal budget is.
- `validate_approval_response` in `src.agents.approvals` remains the only
  authority on whether a response matches its pending request. The registry
  calls it; it does not reimplement it.
- The API never writes an artifact. Both persisted files are still written by
  the existing sessions.

`RunRequest` carries no `artifact_root`. The application factory fixes that path
at startup, so a client cannot direct the pipeline to write outside the root the
operator chose.

## Execution Model

The human-in-the-loop pause is a LangGraph `interrupt()`, and `start()` and
`resume()` block on bounded model search. So a request cannot hold the run open:

1. `POST /runs` creates the session synchronously, then dispatches `start()` to
   a worker thread and returns `202` with status `running`.
2. The client polls `GET /runs/{run_id}` until `awaiting_approval`.
3. `POST /runs/{run_id}/approval` validates the decision synchronously, then
   dispatches `resume()` and returns `202`.
4. The client polls to a terminal status, then reads `GET /runs/{run_id}/summary`.

A RETRY decision reopens the gate for the next attempt, so step 2 and step 3
can repeat within one run. The concurrency guard is the `awaiting_approval` to
`running` state transition, not a one-shot flag, precisely because of this.

Session construction stays on the request thread deliberately. It is cheap — a
small synthetic frame plus a graph compile, no training — and keeping it there
is what lets a rejected run parameter or a reused run identifier map to a status
code on this response instead of surfacing later as a failed run.

## Durability: Pending Runs Do Not Survive a Restart

The checkpointer is `InMemorySaver` (`src/agents/approvals.py`), which is
process-local and non-durable. The approval summary already records this as
`{"durable": false}`.

Consequences, stated plainly:

- A run that has not reached a terminal state exists only in this process. If
  the server restarts, that run is gone. There is no resume-after-restart path.
- No directory is created for a run until it terminates, so a lost run also
  leaves **no artifact behind** and its `run_id` becomes free for reuse.
- Terminal runs are unaffected: their evidence is on disk and
  `GET /runs/{run_id}/summary` reads it from there.

## Single-Worker Only

The registry holds sessions, locks, and a thread pool as in-process state, and
the checkpointer is process-local. A second worker process would have its own
registry, so an approval could arrive at a process that has never heard of the
run. Exactly one worker process is required.

This is enforced structurally rather than by convention. `scripts/run_api_server.py`
passes the application **object** to `uvicorn.run`, never an import string.
uvicorn's own guard then makes multi-worker unreachable:

```python
if config.reload or config.workers > 1:
    if not isinstance(app, str):
        logger.warning("You must pass the application as an import string ...")
        sys.exit(STARTUP_FAILURE)
```

uvicorn refuses to start rather than forking. `uvicorn --workers 4
scripts.run_api_server:app` is not a usable path either, because there is no
module-level `app` to import — it exists only inside `main()`.

`workers=1` is also pinned explicitly. `Config.__init__` reads `WEB_CONCURRENCY`
from the environment only when `workers is None`, so pinning it stops an ambient
`WEB_CONCURRENCY` from turning the guard above into a bare exit with only a
logged warning. There is no `--workers` flag, since its only non-default value
would stop the server from starting.

## Endpoint Contract

| Method and path | Body | Success | Returns |
| --- | --- | --- | --- |
| `GET /health` | — | 200 | `{status, run_count}` |
| `POST /runs` | `run_id?`, `time_budget_seconds`, `retry_budget`, `minimum_improvement`, `enable_mlflow` | 202 | run status, always `running` |
| `GET /runs/{run_id}` | — | 200 | run status, with `approval_request` while awaiting and `result` once terminal |
| `POST /runs/{run_id}/approval` | `request_id`, `run_id`, `attempt`, `decision` | 202 | run status, `running` |
| `GET /runs/{run_id}/summary` | — | 200 | the persisted `approval_summary.json`, byte for byte |

`RunStatus` reuses the four `ApprovalRunStatus` values — `awaiting_approval`,
`completed`, `rejected`, `failed` — and adds one API-only value, `running`,
covering the window where the graph has been dispatched but has not yet reached
an interrupt or a terminal event. The CLI has no representation for that window
because it blocks straight through it. A test asserts that the API enum is a
strict superset whose only extra member is `running`, which guards the cast in
the registry.

`GET /runs/{run_id}` returns the tracked result once terminal, including
`tracking_status`, `tracking_audit`, and `tracking_summary_path`, so the Day 20B
tracking outcome is visible over HTTP.

Only `GET /runs/{run_id}/summary` is byte-identical to the artifact. It reads
the file and returns the bytes unchanged. `GET /runs/{run_id}` embeds the same
summary inside its result, re-encoded by the JSON response with compact
separators, so the two are equal as values but not as bytes.

## Error Mapping

| Condition | Signalled by | Status |
| --- | --- | --- |
| Malformed body, unknown field, missing field, bad `decision`, `attempt < 1` | pydantic | 422 |
| Invalid run parameter value | `ValueError` from a `_validate_*` helper | 400 |
| Run identifier already has artifacts | `FileExistsError` from the session factory | 409 |
| Run identifier already registered in this process | registry | 409 |
| Unknown run identifier | registry | 404 |
| Approval when the run is not awaiting one | registry | 409 |
| Stale, mismatched, or already-answered request identifier | `ValueError` from `validate_approval_response` | 409 |
| Summary requested before the run is terminal | registry | 409 |
| Summary requested but the run terminated without one | registry | 409 |

Two aspects are deliberate and each is tested.

**The 400 and 422 split.** A malformed *type* is a shape error caught at the
boundary; an out-of-range *value* is a policy error that must reach the existing
authority. So `{"time_budget_seconds": "abc"}` is 422 while
`{"time_budget_seconds": 0}` is 400, with the detail text coming from
`_validate_time_budget` itself. Adding a pydantic constraint such as
`Field(ge=1.0)` would silently convert the second case into a 422 and make the
400 mapping unreachable.

**409 rather than 404 for a summary that is not ready.** The run resource exists;
only its artifact does not. A 404 would be indistinguishable from an unknown run
identifier. 202 would also be wrong, since a `GET` processes nothing.

Route handlers contain no exception handling at all. Every domain error is
raised by the registry and translated by a single handler registered on the
`RegistryError` base class, which Starlette resolves by walking the exception's
method resolution order. This keeps the routes ignorant of how each underlying
authority signals its condition, and it lets the whole mapping be tested without
HTTP.

## Concurrency

Two locks, always ordered registry lock then record lock. The registry lock
guards the record map and the shutdown flag; each record's lock guards its
mutable status fields.

The approval critical section runs entirely under one record lock: read the
status, validate the response, append to the approval history, clear the pending
request, set the status to `running`, snapshot, then dispatch. Setting the status
is the commit point — a concurrent approval fails the status check above it, so
exactly one caller ever reaches the dispatch.

Dispatch happens inside the lock on purpose. The worker's first action needs no
lock and it only takes the record lock at the very end to write the outcome, so
it blocks for microseconds. Dispatching after releasing would open a window
where a record reads as `running` with nothing scheduled.

The worker never holds the record lock across `start()` or `resume()`. Model
search takes seconds, and holding it would make every status poll block for the
duration.

The record lock is re-entrant because a completion callback can fire inline in
the dispatching thread when a worker finishes before `submit` returns.

Background work runs on a registry-owned `ThreadPoolExecutor` rather than
per-dispatch threads: it gives one `shutdown(wait=True)` that joins everything,
bounded concurrency, and a completion handle. It spawns no threads until the
first dispatch. Runs stay sequential per run identifier through the status
transition, and parallel across identifiers through the pool.

## Failure Polarity

A terminal failed run carries either a result or an error, never both, and the
distinction is meaningful:

- **The graph failed and the session caught it.** `ApprovalSupervisorSession`
  already catches graph exceptions, persists a summary with
  `supervisor_status: failed`, and returns an ordinary terminal event. The API
  reports `failed` **with a result and no error**, and the summary endpoint
  serves a real file.
- **An exception escaped the session entirely.** The API reports `failed`
  **with an error and no result**, and the summary endpoint returns 409.

Nothing ever calls `future.result()`, so a completion callback also catches any
exception escaping the worker wrapper itself. Without it, such a failure would
be swallowed into the future and the run would report `running` forever.

## Three Defects Corrected During Design

**Approval validation had to move off the worker.** `ApprovalSupervisorSession.resume`
validates internally, but a background `resume()` raises only after the 202 has
been sent. Under the containment rule above, a client sending a stale
`request_id` would then have destroyed a run that should still have been sitting
at `awaiting_approval`. The registry now validates synchronously, before
dispatch. A test asserts that a stale identifier returns 409, that the run is
still `awaiting_approval` afterwards, and that `resume` was never called.

**The duplicate-run guard had a window where it did nothing.** Neither
`_assert_run_is_new` nor the tracking-directory check can see a run that has not
terminated, because no directory exists before then, and the first approval gate
fires before any training writes one. Two live sessions could therefore race for
the same run identifier. An in-memory check now runs in the same lock hold as
insertion. A test asserts the conflict while a run is held at `start()` with
nothing on disk.

**Value constraints on the request model would have hidden the 400 mapping.**
Covered under Error Mapping above.

## Operational Notes

- With `enable_mlflow` set, the tracker is constructed on a worker thread at
  terminal time. Each run builds its own, and the tracking boundary already
  converts every exception into a failed `TrackingAudit`, so the blast radius
  stays inside that run's tracking evidence.
- Shutdown joins in-flight workers, so Ctrl-C during a run can be delayed by up
  to one search budget. That is intentional: abandoning a worker midway through
  writing its authoritative summary is worse than waiting.

## Verification

```
python -m pytest tests/api -q
58 passed
```

```
python -m pytest tests/orchestration tests/tracking -q
224 passed
```

The API suite runs in about six seconds. Only `test_api_end_to_end.py` drives
real sessions — one approved run and one rejected run, each at a one-second
search budget, shared across assertions by module-scoped fixtures. Everything
else uses a duck-typed fake session, following the existing
`FakeApprovalSession` pattern in `tests/tracking/`.

The concurrency tests are deterministic rather than timing-dependent. Because
the registry commits the status change before dispatching, a worker that has
entered `resume()` proves the commit already happened, so the second request
must observe `running`. The suite was run twelve consecutive times with no
flakes. A companion test races two threads at a barrier and asserts exactly one
acceptance, one conflict, and one `resume` call.

No poll or wait anywhere in the suite is unbounded; each has an explicit
deadline and fails with the last observed status rather than hanging.

`fastapi.testclient` emits one `StarletteDeprecationWarning` about `httpx`
versus `httpx2` on the pinned versions. It is not caused by this change.
