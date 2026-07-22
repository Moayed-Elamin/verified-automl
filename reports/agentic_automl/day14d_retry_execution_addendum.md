# Day 14D Retry Execution Addendum

This note records the behavioral changes introduced when retry execution became
real. It amends `day14a_orchestration_contract.md` in the specific places named
below; everything not mentioned here remains as that contract describes.

## Feature engineering stage is now explicit

`feature_node` now runs between `profile` and `preprocess`, and
`OrchestrationStage.FEATURE_ENGINEERING` is part of the run-state enum. The
graph order is therefore:

```text
profile -> feature_engineering -> preprocess -> search
```

The node uses profile evidence to perform two deterministic transformations:

- prune one column from each profile-flagged high-correlation pair, preferring
  to drop the column with more missing values and using alphabetical order as a
  stable tie-breaker;
- derive `days_since_<column>` features from profile-flagged date/recency
  columns, using an explicit `GraphState.reference_date`, then drop the source
  date columns.

After transforming both train and validation feature frames, the node refreshes
the profile over the transformed training features. The preprocessing node then
consumes that refreshed profile. The feature-engineering node does not fit a
model, recompute metrics, make decisions, call an LLM, or inspect validation
labels.

## Retry execution is now real

`retry_placeholder_node` has been replaced by `retry_node`. Per loop iteration
it:

- increments `control.retries_used` by exactly one — this is the only place in
  the entire codebase that increments that field;
- increments the `GraphState.attempt` counter;
- escalates `search_config` (time budget `+1.0s`, `"rf"` appended to the
  estimator allowlist, deduplicated, carrying over `task`, `primary_metric`,
  `random_seed`, and `run_id`);
- records one warning naming the attempt it is starting.

It calls no Day 13 function itself. The graph edge from `retry` now routes back
to `search` rather than to `END`, so the escalated configuration is executed on
the next pass.

### Termination ownership

Termination is owned entirely by `decide_model_action` in
`src/modeling/decision.py`, which is unmodified. Its existing branch at
`decision.py:195` returns `RETRY` only while `retries_remaining_value > 0`, and
otherwise falls through to a `STOP` result whose reason contains
`no retries remaining`. Because `retries_remaining` is derived as
`retry_budget - retries_used`, consuming the budget is what ends the loop.

The compiled graph also carries `recursion_limit=25`
(`GRAPH_RECURSION_LIMIT` in `src/orchestration/graph.py`). This is an
independent circuit-breaker, **not** the primary termination mechanism: it
exists so that a future defect in decision logic cannot produce an unbounded
loop. Under normal bounded operation it never fires.

## The escalation policy is a placeholder

The specific escalation — one extra second of budget and the addition of `"rf"`
— is a placeholder that proves the loop mechanism works. It is not a considered
modeling policy. It carries exactly the same status as the deliberately narrow
search configuration already documented for the integration script, which
`reports/agentic_automl/02_day13_modeling_core.md` describes as allowing "only
`lrl1`" with "an intentionally small three-second budget" under a
`integration_validation_only` policy scope.

Future work: a real escalation policy should decide which estimators to add and
how much budget to grant based on evidence from the failed attempt, rather than
applying a fixed increment blindly.

## `artifact_paths` nesting for two stages

For the `search` and `baseline_evaluation` stages only, `artifact_paths` is now
three levels deep:

```text
artifact_paths[stage][f"attempt_{n}"][field_name]
```

Concretely:

```text
artifact_paths["search"]["attempt_1"]["prediction_artifact_path"]
artifact_paths["search"]["attempt_1"]["label_artifact_path"]
artifact_paths["baseline_evaluation"]["attempt_1"]["labels_path"]
artifact_paths["baseline_evaluation"]["attempt_1"]["probabilities_path"]
```

This supersedes the two-level description in
`day14a_orchestration_contract.md` for these two stages specifically. All exact
field-name keys from that contract are preserved unchanged, one level deeper.
Other stages are unaffected and may continue to use the flatter two-level shape.

Accordingly, `OrchestrationState.artifact_paths` is annotated
`dict[str, dict[str, Any]]`: the value shape varies per stage. Serialization is
unaffected, because `_jsonable` in `src/modeling/schemas.py` already recurses to
any depth.

### Non-colliding artifact directories

Each attempt's artifacts are written beneath a distinct directory:

```text
<artifact_root>/attempt_<n>/agentic_automl/runs/<run_id>/...
```

The orchestration layer inserts the `attempt_<n>` segment into the
`artifact_root` it passes to `run_model_search` and `evaluate_dummy_baseline`.
Day 13's own path-writing logic is untouched — it simply receives a different
root. The result is that no attempt's evidence is overwritten by a later one,
and every attempt's artifacts remain on disk simultaneously for inspection.

## Retained `retry_placeholder` warnings key

Retry-related messages continue to be recorded under
`control.warnings["retry_placeholder"]`. This is a deliberate choice, not an
oversight: any existing code or person reading `warnings` keeps finding retry
history under the same key, even though the node is now named `retry_node` and
executes a real retry rather than a stub. Renaming the key would be a breaking
change to the warnings contract for no functional gain.

## `current_stage` during an in-progress loop

While a retry is in flight, `control.current_stage` remains `DECISION` until
`search_node` completes on the next pass and advances it to
`CANDIDATE_EVALUATION`. `retry_node` deliberately does not touch `current_stage`,
because deciding what stage follows a retry is routing knowledge, which nodes do
not carry.

This is a cosmetic characteristic of the current design, not a defect: the stage
field briefly lags the true position of the run. Any future stage-reset behavior
should be introduced as a routing change rather than by giving a node knowledge
of its own successor.

## Findings for a future escalation policy

These are findings for future policy design, **not** a change being made now.
`retry_node`'s current escalation logic is unchanged by this section: it still
adds `"rf"` once and grants `+1.0s` of time budget per retry.

### xgboost and xgb_limitdepth are already safe to add

Both are members of FLAML's default classification estimator set, hard-coded in
`flaml/automl/task/generic_task.py` (FLAML 2.6.0):

```python
            estimator_list = [
                "lgbm",
                "rf",
                "xgboost",
                "extra_tree",
                "xgb_limitdepth",
                "lgbm_spark",
                "rf_spark",
                "sgd",
            ]
```

Resolving that list at runtime in this environment yields
`['lgbm', 'rf', 'xgboost', 'extra_tree', 'xgb_limitdepth', 'sgd', 'lrl1']`, and
`xgboost==2.1.4` is pinned in `requirements.txt` (installed transitively, since
FLAML declares `xgboost<3.0.0,>=0.90; extra == "automl"`).

A future escalation ladder could therefore progress `rf` -> `xgboost` /
`xgb_limitdepth` across successive retries, instead of plateauing after adding
`rf` once as it does today.

### catboost is not safe to add without further work

`catboost` is not installed in this environment, and it appears in
`requirements.txt` nowhere. FLAML declares it only under optional extras
(`extra == "catboost"`, `"test"`, `"benchmark"`), never under `"automl"`.

FLAML's own auto-detection skips it safely:

```python
            try:
                import catboost

                estimator_list += ["catboost"]
            except ImportError:
                pass
```

That protection applies **only on the default `"auto"` path**. An explicit
allowlist bypasses it entirely — `default_estimator_list` returns early via
`if "auto" != estimator_list`, and `src/modeling/search.py` passes
`estimator_list=config.estimator_allowlist or None`. So adding `"catboost"` to
an explicit allowlist today would reach FLAML's estimator registry with the
package missing and fail at runtime.

Using catboost would first require adding it to `requirements.txt` as a new
pinned dependency.
