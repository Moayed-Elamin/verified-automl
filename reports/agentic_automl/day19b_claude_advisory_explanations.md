# Day 19B: Claude Advisory Explanations

## Checkpoint

Day 19B adds an optional Claude explanation over the deterministic Day 19A
`SupervisorRunReport`. The complete Day 19A report remains authoritative and is
persisted whether explanation generation is disabled, unavailable, successful,
or rejected.

The explanation layer does not execute profiling, feature engineering, model
search, evaluation, decision logic, retry routing, or artifact production.

## Public Interface

`scripts/run_agent_explanations.py` exposes:

```python
run_agent_explanations(
    artifact_root="artifacts",
    run_id=None,
    time_budget_seconds=3.0,
    retry_budget=0,
    minimum_improvement=0.0,
    enable_claude=False,
    model="claude-sonnet-5",
    max_tokens=4096,
    timeout_seconds=30.0,
    explanation_client=None,
)
```

The runner validates inputs and rejects existing explanation evidence before it
invokes `run_agent_reports()` exactly once. Generated IDs use
`day19b-<12 hex>`. The JSON result is written to:

```text
artifacts/agentic_automl/agent_explanations/<run_id>/agent_explanation.json
```

The command-line interface prints the identical JSON payload.

## Typed Contracts

`src/agents/explanations.py` defines strict Pydantic contracts for explanation
status and errors, citation ownership, grounded statements, role explanations,
decision explanations, recommendation selections, Claude's structured draft,
the validated advisory explanation, and the persisted result.

Exactly four role explanations are required in Data, Feature, Training, and
Evaluation order. Every Claude-authored factual statement requires at least one
valid citation.

## Evidence Boundary

The citation registry is built only by traversing `EvidenceReference` records
already embedded in the validated Day 19A report:

- Role statement evidence
- Invocation handoff evidence
- Role recommendation evidence
- Supervisor recommendation evidence

The registry does not import, duplicate, or rerun Day 19A's path allowlists or
path-validation functions. Claude citations resolve only by exact `(owner,
path)` membership in that canonical registry. Role statements can cite only
their own role's entries, and decision citations must belong to Evaluation.

Unknown, malformed, missing, and cross-role citations fail validation. This
layer receives no raw dataframes, predictions, fitted objects, or filesystem
content beyond the JSON-safe report.

## Decision Authority

`run_id`, `supervisor_status`, and `final_decision` are copied from Day 19A.
Claude output with a different run ID or decision is rejected. Claude does not
author the decision narrative: application code renders neutral text from the
authoritative decision and recorded deterministic reason. Claude supplies only
validated Evaluation citations for that text.

Claude can select a subset of Day 19A process recommendations. Each selection
must exactly match an existing owner, name, and evidence-path set. The persisted
wording is copied from Day 19A, so Claude cannot add recommendations or express
an opinion about the decision.

## Prompt And Provider Boundary

The system prompt defines the authority and citation rules. The compact Day 19A
JSON is enclosed by explicit untrusted-data delimiters. Report strings,
warnings, errors, artifact names, and embedded instructions are treated as
quoted data. No tools, shell access, files, graph controls, temperature, or
workflow functions are exposed.

`src/agents/anthropic_advisor.py` is the sole Anthropic SDK boundary. It lazily
loads `.env`, reads `ANTHROPIC_API_KEY`, imports the SDK, and constructs the
client only after explicit Claude activation. It uses `messages.parse()` with
the Pydantic output contract and closes the client after the request.

This deliberately differs from `src/eda/interpret.py`, which loads environment
configuration at import time and manually parses JSON. Day 19B reuses only the
repository's credential name, `.env` convention, and default model.

## Failure Behavior

Explanation statuses are:

- `disabled`: Claude was not explicitly enabled.
- `unavailable`: credentials were absent.
- `completed`: structured output passed all validation.
- `failed`: timeout, API error, refusal, malformed output, schema error,
  citation failure, authority violation, or prohibited recommendation.

Every failure is persisted as a typed explanation error. It never changes the
Day 19A report, supervisor status, or final decision and is not treated as a
deterministic workflow failure.

## Deferred Work

Human approval, CSV ingestion, real datasets, MLflow, API or MCP exposure,
deployment, adversarial dataset testing, and multi-provider routing remain
outside this checkpoint.
