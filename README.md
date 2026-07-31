# verified-automl

LangGraph-orchestrated AutoML agent with a human approval gate. Metrics are never taken from the training run — they're re-derived from persisted prediction artifacts before any accept/retry/stop decision.

---

## The problem this addresses

The common failure mode in AutoML agents is that the agent grades its own homework. A training library reports a score, the orchestrator reads that number out of memory, and every downstream decision — accept, retry, stop — inherits whatever the training step chose to claim. A silent preprocessing bug, a leaked column, or a mis-set metric direction never surfaces, because nothing independent ever recomputes the number.

This project treats reported metrics as untrusted input.

The search stage does one thing: fit within a bounded budget and **persist** validation labels and positive-class probabilities to disk as `.npy` artifacts. A separate evaluation stage loads those files back, revalidates their shape, range, and class balance, and recomputes ROC AUC, PR AUC, log loss, precision, recall, F1, and the confusion matrix from scratch. Only then does a deterministic gate compare the candidate against a fitted baseline and choose the next action.

Search never reports a metric. Evaluation never trusts one.

## Architecture

The core graph is a LangGraph `StateGraph` over typed, immutable state:

```mermaid
flowchart LR
    START([start]) --> P[profile]
    P --> FE[feature_engineering]
    FE --> PP[preprocess]
    PP --> S[search]
    S --> CE[candidate_evaluation]
    CE --> BE[baseline_evaluation]
    BE --> D{decision}
    D -->|ACCEPT / STOP| END([end])
    D -->|RETRY| R[retry] --> S
```

The approval supervisor inserts a human checkpoint before any bounded search is allowed to spend its budget:

```mermaid
flowchart LR
    PP[preprocess] --> AR[approval_request]
    AR --> AG{approval_gate}
    AG -->|approve| S[search]
    AG -->|reject| END([end])
```

At `approval_gate` the run parks on a LangGraph interrupt. The active-execution deadline **pauses** while parked and resumes only when a validated decision is consumed, so human thinking time is never charged against the run budget.

Stage responsibilities:

| Stage | Owns |
|---|---|
| `profile` | Deterministic pandas-only profiling — dtypes, cardinality, missingness, ID/datetime detection, correlation pairs, outliers, sentinel values |
| `feature_engineering` | Derived-column construction, target-freeness assertion |
| `preprocess` | Builds a `ColumnTransformer` whose routing is decided from profile facts, never hardcoded column names |
| `search` | Bounded FLAML search; persists validation artifacts; reports no metrics |
| `candidate_evaluation` | Independent metric recomputation from the persisted artifacts |
| `baseline_evaluation` | Fits a `DummyClassifier(strategy="prior")` and evaluates it through the identical code path |
| `decision` | Deterministic ACCEPT / RETRY / STOP against a minimum-improvement threshold |

### Leakage handling

Every learned statistic — imputation medians, scaler means and standard deviations, one-hot categories, category frequencies — lives inside the returned estimator and is fitted on training data only. `run_model_search` accepts train and validation inputs and structurally refuses test-set inputs.

Before any fit, `validate_prepared_split` fails fast on eighteen typed error codes covering target leakage, schema mismatch between train and validation, duplicate or non-string column names, non-binary or single-class targets, non-finite features, and dataset size ceilings. Detected datetime columns are dropped from features on the stated principle that temporal handling belongs to the split, not the feature matrix.

## Project status

Honest accounting, because the distinction matters more than a green badge.

**Implemented and test-covered** — profiling, preprocessing, bounded search, independent evaluation, baseline comparison, decision gate, LangGraph orchestration with retry, multi-agent supervisor, evidence-grounded reporting, Claude advisory explanations, human approval gate, MLflow tracking, adversarial scenario evaluation, structured agent evaluation, HTTP API, and token/time/artifact budgets. 475 tests pass.

**Implemented but validated only on synthetic data** — nearly every end-to-end run in this repository uses a `deterministic_synthetic` dataset, labeled as such in code and in every persisted artifact. Real-data contact is limited to two mechanism tests (IBM Telco, Bank churn) and the Day 25 evaluation below.

**Known failure** — the one evaluation against a genuinely unseen dataset (OpenML Adult, 48,842 rows) **failed**. Both repetitions raised the same error before reaching candidate or baseline evaluation:

```
search stage raised TypeError: Encoders require their input argument
must be uniformly strings or numbers. Got ['int', 'str']
```

Reproducibility passed — the two runs were byte-identical after normalizing only run IDs, paths, and timing. The harness recorded the failure and did **not** invent the missing metrics. Full write-up: [`reports/agentic_automl/day25_unseen_adult_income_evaluation.md`](reports/agentic_automl/day25_unseen_adult_income_evaluation.md).

The pipeline has therefore never completed end-to-end on a dataset it had not seen. That bug is unrepaired and is the top open item.

**Not implemented** — regression and multiclass tasks, feature selection search, model serving, and hard (non-cooperative) timeout enforcement.

## Requirements

- **Python 3.11**
- FLAML's AutoML extra — `flaml[automl]`, not the base `flaml` package

## Setup

```bash
git clone https://github.com/Moayed-Elamin/verified-automl.git
```

```bash
cd verified-automl && python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install -r requirements.txt "flaml[automl]"
```

On macOS or Linux use `.venv/bin/python` in place of `.venv/Scripts/python`.

> `requirements.txt` is currently a full environment freeze and pins `FLAML` without its `[automl]` extra, which is why that extra is installed explicitly above. Migrating to a `pyproject.toml` is a known open item.

### Optional: Claude explanations

Only `run_agent_explanations.py --enable-claude` calls the Anthropic API. Everything else runs fully offline.

```bash
cp .env.example .env   # then set ANTHROPIC_API_KEY
```

Without a key the run still completes and records a deterministic report with the advisory section omitted — the explanation is additive and never gates a decision.

## Quick start

Run the deterministic orchestration graph end to end on synthetic data:

```bash
python scripts/run_orchestration_graph.py
```

Writes an `orchestration_summary.json` under `artifacts/` containing the route taken, the recomputed candidate and baseline metrics, the improvement, and the decision with its reason string.

Run the same pipeline behind a human approval gate — it will pause and prompt `Approval decision [approve/reject]:` before spending the search budget:

```bash
python scripts/run_approval_supervisor.py
```

## Entry points

All scripts accept `--artifact-root` (default `./artifacts`). Run them from the repository root.

| Script | Purpose | Notable flags |
|---|---|---|
| `run_day13_integration.py` | Modeling core: search → evaluate → baseline → decide | `--run-id`, `--time-budget-seconds` |
| `run_orchestration_graph.py` | Full LangGraph pipeline with retry routing | `--run-id`, `--time-budget-seconds`, `--retry-budget`, `--minimum-improvement` |
| `run_agent_supervisor.py` | Multi-agent supervisor over stage subgraphs | same as above |
| `run_agent_reports.py` | Supervisor plus an evidence-grounded structured report | same as above |
| `run_agent_explanations.py` | Adds an optional grounded Claude explanation | `--enable-claude`, `--model` (default `claude-sonnet-5`), `--max-tokens` (4096), `--timeout-seconds` (30) |
| `run_approval_supervisor.py` | Human approval gate before bounded search | `--run-id`, `--time-budget-seconds`, `--retry-budget`, `--minimum-improvement` |
| `run_tracked_approval_supervisor.py` | Approval run with MLflow tracking of terminal evidence | `--enable-mlflow` |
| `run_api_server.py` | Serves the approval workflow over HTTP | `--host` (default `127.0.0.1`), `--port` (8000), `--max-workers` (4) |
| `run_adversarial_evaluation.py` | Adversarial dataset matrix — malformed, leaking, degenerate inputs | `--evaluation-id`, budget flags |
| `run_agent_evaluation.py` | Structured evaluation of decision consistency across repetitions | `--evaluation-id`, `--repetitions` (default 2) |
| `run_unseen_adult_evaluation.py` | Two-run OpenML Adult evaluation (requires network) | `--evaluation-id` |

Shared defaults: search budget `3.0s`, retry budget `0`, minimum improvement `0.0`, seed `42`, decision threshold `0.5`.

Guard rails applied per run: active deadline `300s`, `100,000` rows, `500` feature columns, `512 MiB` dataset, `1 GiB` artifacts.

## HTTP API

```bash
python scripts/run_api_server.py
```

Single process by design — the registry holds sessions, locks, and a worker pool as in-process state, and the LangGraph checkpointer is a process-local `InMemorySaver`. The app object is passed to uvicorn rather than an import string, so the server refuses to start under `--workers` or `--reload` instead of silently forking into an inconsistent state.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and in-process run count |
| `POST` | `/runs` | Start a run — returns `202` |
| `GET` | `/runs/{run_id}` | Status, pending approval request, result, budget evidence |
| `POST` | `/runs/{run_id}/approval` | Submit one `approve` / `reject` decision |
| `GET` | `/runs/{run_id}/summary` | The persisted summary artifact, byte for byte |

`artifact_root` is owned by the application factory and is deliberately **not** a request field, so a client cannot direct the pipeline to write outside the operator's chosen root. Request models set `extra="forbid"`.

**The API has no authentication.** It binds `127.0.0.1` by default and is intended for local single-operator use. Do not expose it on `0.0.0.0` without putting authentication in front of it.

## Repository layout

```
src/
  eda/                  profiling + LLM-assisted interpretation
  preprocessing/        profile-driven ColumnTransformer
  modeling/             search, evaluation, baseline, decision, schemas
  orchestration/        LangGraph graph, typed state, input validation
  agents/               supervisor, subgraphs, reports, explanations, approvals
  api/                  FastAPI app, request registry, typed contracts
  budget/               token/time/artifact ledgers, pausable deadline
  tracking/             MLflow adapter
  adversarial/          adversarial scenarios and evaluation
  agent_evaluation/     structured agent-decision evaluation
  unseen_evaluation/    OpenML Adult adapter and runner
scripts/                11 runnable entry points
tests/                  475 tests mirroring the src layout
reports/agentic_automl/ chronological engineering log (18 documents)
experiments/            Telco and Bank mechanism tests (datasets not committed)
```

`reports/agentic_automl/` is an engineering log, not user documentation. Each document records what was built, what was measured, and what was still wrong at that point. They are the provenance behind the claims in this README.

## Testing

```bash
python -m pytest -q
```

475 tests, roughly 90 seconds.

Two constraints, both real:

- Run from the **repository root**. There is no `pyproject.toml` yet, so imports resolve through implicit namespace packages plus the current directory on `sys.path`.
- Use `python -m pytest`, not bare `pytest`. The bare invocation does not put the repository root on `sys.path` and collection fails with `ModuleNotFoundError`.

Both go away once packaging metadata is added — a known open item.

The suite covers typed contract immutability, deterministic splitting and fingerprinting, independent metric and decision verification, artifact path containment, allowlist-only normalization, adversarial input rejection, API status-code mapping and concurrency, budget enforcement, and MLflow adapter behavior. Tests patch OpenML or use local fixtures; no test requires network access.

## Limitations

- **Binary classification only.** Regression and multiclass are unimplemented, not merely untested.
- **Leakage detection is name-based.** `is_target_feature_name` catches exact and `target_`-prefixed column names. A statistically leaky feature under an unrelated name will pass.
- **Deadline enforcement is cooperative.** Checks run at stage boundaries, so a single blocking call can overrun. Python cannot interrupt a blocking call on a worker thread; subprocess isolation is the escalation path if hard enforcement is ever needed.
- **One validation split.** There is no untouched third test set, so nothing here establishes deployed-model generalization.
- **Demo runs use a narrow estimator allowlist** (`lrl1`) and a 3-second budget so the pipeline is fast to exercise. These are demonstration settings, not tuned ones.
- **No CI.** The test result above was verified locally.

## Open items

1. Fix the Day 25 mixed-type encoder failure and rerun under a new evaluation ID.
2. Add `pyproject.toml` — pins Python 3.11, declares `flaml[automl]`, and makes bare `pytest` work.
3. Split runtime and development dependencies out of the frozen `requirements.txt`.
4. Move shared helpers out of `scripts/` — several `src/` modules currently import from entry-point scripts, which blocks packaging.
5. Add CI.

## License

MIT — see [LICENSE](LICENSE).
