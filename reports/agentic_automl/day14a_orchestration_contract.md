# Day 14A Orchestration Contract

## Purpose

This note defines the control-state and deterministic stage boundaries for a
future orchestration layer around the validated Day 13 modeling core. It is a
design contract only: the stages below describe how existing Python functions
connect, without adding an orchestrator or executing a workflow.

The referenced files and symbols all exist. The signatures and schema fields in
this note are taken directly from:

- `src/eda/profile.py`
- `src/preprocessing/pipeline.py`
- `src/modeling/search.py`
- `src/modeling/evaluation.py`
- `src/modeling/baseline.py`
- `src/modeling/decision.py`
- `src/modeling/schemas.py`

## Run-state fields

The orchestration control record has exactly the following top-level fields.
Typed results such as `SearchResult` and `EvaluationResult` remain the source of
truth at stage boundaries; their evidence fields are not flattened into a second
set of state fields.

| Field | Contract |
| --- | --- |
| `run_id` | Required immutable `str` for one run. `SearchConfig.run_id`, `SearchResult.run_id`, the artifact directory, and the `run_id` passed to `evaluate_dummy_baseline` must agree. |
| `current_stage` | Required `OrchestrationStage` enum. Allowed members are `PROFILE`, `FEATURE_ENGINEERING`, `PREPROCESS`, `SEARCH`, `CANDIDATE_EVALUATION`, `BASELINE_EVALUATION`, `DECISION`, `AWAITING_APPROVAL` (reserved), and `FINALIZED`. It names the stage currently eligible to execute and advances only after that stage returns successfully. |
| `error_state` | `dict[str, list[str]]` keyed by the lowercased `OrchestrationStage` member name (for example `"search"`, `"candidate_evaluation"`). Each value is the `list[str]` of errors produced at that stage; entries persist once written, including across retries, and are not cleared when a later stage subsequently succeeds. `SearchResult.errors` feeds `error_state["search"]` directly, and candidate or baseline `EvaluationResult.errors` feed `error_state["candidate_evaluation"]` / `error_state["baseline_evaluation"]` directly, only when non-empty. An exception raised before a result exists is represented by one orchestration-owned message under that stage's key. Advancement out of a given stage is blocked specifically when that stage's own entry in `error_state` is non-empty, not by checking the whole `error_state` dict for `None` versus not-`None`. |
| `warnings` | `dict[str, list[str]]` keyed by the lowercased `OrchestrationStage` member name (for example `"profile"`, `"search"`). Each value is the `list[str]` of non-fatal warnings produced at that stage, preserved exactly as reported. `SearchResult.warnings` feeds `warnings["search"]` directly; no separate `search_warnings` field is introduced. Warning strings do not change the decision policy. |
| `retry_budget` | Non-negative `int` fixed when the run starts. This is orchestration policy, not a field on an existing modeling result. |
| `retries_used` | Non-negative `int` satisfying `0 <= retries_used <= retry_budget`. The value starts at zero. This note does not execute or increment a retry loop. |
| `artifact_paths` | `dict[str, dict[str, str]]` keyed by the lowercased `OrchestrationStage` member name (for example `"search"`, `"baseline_evaluation"`), where each value is a dict of that stage's exact artifact field names to path values. Search paths are registered as `artifact_paths["search"]["prediction_artifact_path"]` and `artifact_paths["search"]["label_artifact_path"]`. Baseline paths are registered as `artifact_paths["baseline_evaluation"]["labels_path"]` and `artifact_paths["baseline_evaluation"]["probabilities_path"]`, matching the files already written under the run's `baseline` directory. No artifact is recomputed merely to populate this dictionary. |
| `final_decision` | `Decision | None`. It is `None` before the decision boundary and is set directly from `DecisionResult.decision`. `ACCEPT` and `STOP` can advance the state to `FINALIZED`; `RETRY` is recorded but no retry execution is part of Day 14A. |

The remaining retry count supplied to the decision function is derived, not
stored as another run-state field:

```text
retries_remaining = retry_budget - retries_used
```

This avoids two independently mutable representations of the same retry budget.

`AWAITING_APPROVAL` is a reserved `OrchestrationStage` member positioned between
`DECISION` and `FINALIZED`. It documents a naming reservation only:

- This stage is unused by any Day 14A or Day 14B behavior.
- `ACCEPT` and `STOP` continue to advance directly to `FINALIZED`, exactly as
  already specified in the `final_decision` row above; nothing currently routes
  through `AWAITING_APPROVAL`.
- The stage is reserved so that a future human-approval gate (Section 14's known
  gap, planned for Day 14E or later) can be inserted as a routing change rather
  than requiring the stage enum itself to be redefined after code depends on it.
- This addition introduces no checkpointer, no interrupt mechanism, and no
  persistence code.

## Stage-boundary table

In the table, "boundary payload" means the typed value handed from one existing
deterministic function to the next. It is not a renamed or flattened copy in the
control record.

| Stage / boundary | Existing function signature | Required input state and boundary payload | Produced output state and boundary payload |
| --- | --- | --- | --- |
| Profile -> feature engineering | `profile_dataframe(df: pd.DataFrame, target_col: str | None = None) -> dict[str, Any]` | `current_stage == PROFILE`; a training-only `df: pd.DataFrame`; optional `target_col: str | None`. | The returned profile evidence `dict[str, Any]` is the input evidence for profile-flagged feature engineering; advance `current_stage` to `FEATURE_ENGINEERING`. |
| Feature engineering -> preprocessing plan | `feature_node(state: GraphState) -> dict[str, Any]` | `current_stage == FEATURE_ENGINEERING`; the profile evidence returned above; explicit train and validation feature frames; optional `reference_date` when recency candidates are present. | A transformed train/validation feature pair plus a refreshed profile over the transformed training features; advance `current_stage` to `PREPROCESS`. It may derive recency features from profile-flagged date columns and prune one column from each profile-flagged high-correlation pair. |
| Preprocessing plan -> search result | `build_preprocessing_pipeline(profile: dict[str, Any], target_col: str) -> tuple[ColumnTransformer, dict[str, Any]]` | `current_stage == PREPROCESS`; the exact post-feature-engineering profile dictionary returned above; required `target_col: str`. | An unfitted `ColumnTransformer` and the preprocessing `decisions: dict[str, Any]`; pass the transformer as search's `preprocessor`; advance `current_stage` to `SEARCH`. The `decisions` dictionary is the concrete preprocessing-plan evidence. |
| Search result -> candidate evaluation | `run_model_search(X_train: pd.DataFrame, y_train: Any, X_val: pd.DataFrame, y_val: Any, preprocessor: Any, config: SearchConfig, artifact_root: str | Path) -> SearchResult` | `current_stage == SEARCH`; explicit training and validation inputs; the returned preprocessing transformer; a `SearchConfig` whose `run_id` equals state `run_id`; `artifact_root`. | A `SearchResult`. Its exact `prediction_artifact_path` and `label_artifact_path` values are registered in `artifact_paths["search"]`; its `warnings` feed `warnings["search"]` and any `errors` feed `error_state["search"]`; advance to `CANDIDATE_EVALUATION` only when the search result permits it. Search itself fits the supplied preprocessor on training data before transforming training and validation data. |
| Candidate evaluation -> baseline evaluation | `evaluate_predictions(labels_path: str | Path, probabilities_path: str | Path, threshold: float = 0.5) -> EvaluationResult` | `current_stage == CANDIDATE_EVALUATION`; `SearchResult.label_artifact_path` as `labels_path`; `SearchResult.prediction_artifact_path` as `probabilities_path`; configured `threshold`. | The candidate `EvaluationResult`; its exact fields remain on that object for the decision boundary; any non-empty `errors` feeds `error_state["candidate_evaluation"]`; advance to `BASELINE_EVALUATION` when valid. |
| Baseline evaluation -> decision | `evaluate_dummy_baseline(y_train: Any, y_val: Any, artifact_root: str | Path, run_id: str, threshold: float = 0.5, random_seed: int = 42) -> BaselineResult` | `current_stage == BASELINE_EVALUATION`; training and validation labels; `artifact_root`; state `run_id`; configured threshold and seed. | A `BaselineResult` whose `verified_metrics` is an `EvaluationResult`. The function also writes baseline label and probability artifacts beneath `artifact_root/agentic_automl/runs/<run_id>/baseline`; register those existing paths under `artifact_paths["baseline_evaluation"]` without recomputation. Advance to `DECISION` when verified metrics are valid. |
| Decision -> finalized decision | `decide_model_action(candidate: EvaluationResult, baseline: BaselineResult, primary_metric: MetricName | str, minimum_improvement: float, retries_remaining: int) -> DecisionResult` | `current_stage == DECISION`; the candidate `EvaluationResult`; the complete `BaselineResult`; configured `primary_metric` and `minimum_improvement`; derived `retry_budget - retries_used` as `retries_remaining`. | A `DecisionResult`. Set `final_decision` directly from its `decision`; advance to `FINALIZED` for `ACCEPT` or `STOP`. A `RETRY` result is represented but not executed in this design note. |

Three signature details constrain later orchestration code:

- `build_preprocessing_pipeline` returns a tuple, not a named preprocessing-plan
  schema. Its second item, `decisions`, is the current plan evidence.
- Contrary to the shorthand "search consumes the fitted preprocessor",
  `run_model_search` receives the supplied preprocessor and fits it internally on
  `X_train` and `y_train`. An orchestrator must not pre-fit it.
- `BaselineResult` contains no artifact-path fields. The baseline function writes
  `baseline_validation_labels.npy` and
  `baseline_validation_probabilities.npy` as side effects, and the existing Day 13
  integration runner records those paths. The orchestration contract must not
  invent fields on `BaselineResult`.

## Dataclass-to-run-state mapping

The table below enumerates every declared field of `SearchResult`,
`EvaluationResult`, `BaselineResult`, and `DecisionResult` exactly as it appears in
`src/modeling/schemas.py`. "Boundary object only" is an intentional mapping: the
field stays on the named dataclass and is not duplicated or renamed as a top-level
run-state field. Where a control projection is necessary, the table identifies
the single existing run-state field that owns it.

| Dataclass field (exact name) | Declared type | Direct run-state mapping |
| --- | --- | --- |
| `SearchResult.run_id` | `str` | Must be the same value as `run_id`; do not add `search_run_id`. |
| `SearchResult.selected_estimator` | `str | None` | Boundary object only; do not flatten or rename it in run state. |
| `SearchResult.best_config` | `dict[str, Any]` | Boundary object only; do not flatten or rename it in run state. |
| `SearchResult.runtime_seconds` | `float` | Boundary object only; do not flatten or rename it in run state. |
| `SearchResult.prediction_artifact_path` | `str | None` | `artifact_paths["search"]["prediction_artifact_path"]` uses the exact field name and value when non-`None`. |
| `SearchResult.label_artifact_path` | `str | None` | `artifact_paths["search"]["label_artifact_path"]` uses the exact field name and value when non-`None`. |
| `SearchResult.warnings` | `list[str]` | Directly feeds `warnings["search"]`; do not add `search_warnings`. |
| `SearchResult.errors` | `list[str]` | Directly feeds `error_state["search"]` when non-empty; do not add `search_errors`. |
| `SearchResult.status` | `SearchStatus | str` | Boundary object only. It gates advancement out of `SEARCH`; do not duplicate it as an orchestration status field. |
| `EvaluationResult.sample_count` | `int` | Boundary object only on the candidate or on `BaselineResult.verified_metrics`. |
| `EvaluationResult.positive_class_rate` | `float | None` | Boundary object only on the candidate or on `BaselineResult.verified_metrics`. |
| `EvaluationResult.roc_auc` | `float | None` | Boundary object only; `decide_model_action` reads it when `primary_metric` is `ROC_AUC`. |
| `EvaluationResult.pr_auc` | `float | None` | Boundary object only; `decide_model_action` reads it when `primary_metric` is `PR_AUC`. |
| `EvaluationResult.log_loss` | `float | None` | Boundary object only; do not create a top-level metric field. |
| `EvaluationResult.precision` | `float | None` | Boundary object only; `decide_model_action` reads it when `primary_metric` is `PRECISION`. |
| `EvaluationResult.recall` | `float | None` | Boundary object only; `decide_model_action` reads it when `primary_metric` is `RECALL`. |
| `EvaluationResult.f1` | `float | None` | Boundary object only; `decide_model_action` reads it when `primary_metric` is `F1`. |
| `EvaluationResult.confusion_matrix` | `list[list[int]]` | Boundary object only; do not create a top-level confusion-matrix field. |
| `EvaluationResult.threshold` | `float` | Boundary object only. Candidate and baseline thresholds must agree before decision. |
| `EvaluationResult.valid` | `bool` | Boundary object only. It gates advancement and is checked again by `decide_model_action`. |
| `EvaluationResult.errors` | `list[str]` | Directly feeds `error_state["candidate_evaluation"]` or `error_state["baseline_evaluation"]` when non-empty, keyed by the stage that produced it; do not add candidate/baseline error aliases. |
| `BaselineResult.baseline_type` | `BaselineType | str` | Boundary object only; do not flatten or rename it in run state. |
| `BaselineResult.verified_metrics` | `EvaluationResult` | Boundary object only and passed intact inside `BaselineResult` to `decide_model_action`; do not duplicate its nested fields. |
| `DecisionResult.decision` | `Decision | str` | Directly becomes `final_decision`; do not add a second `decision` field. |
| `DecisionResult.reason` | `str` | Boundary object only; do not duplicate it as `decision_reason`. |
| `DecisionResult.candidate_metric` | `float | None` | Boundary object only; do not duplicate the selected candidate metric. |
| `DecisionResult.baseline_metric` | `float | None` | Boundary object only; do not duplicate the selected baseline metric. |
| `DecisionResult.minimum_improvement` | `float` | Boundary object only; do not duplicate the policy input. |
| `DecisionResult.retries_remaining` | `int` | Must equal `retry_budget - retries_used`. Treat it as a derived consistency check, not another mutable state field. |

This mapping deliberately does not create `search_result`,
`candidate_evaluation`, `baseline_evaluation`, or `decision_result` dictionaries
by flattening dataclasses. A future graph implementation must either pass the
typed boundary values intact or persist them once and reference the resulting
artifact; that representation choice is deferred to Day 14B. In either case, the
exact schema field names above remain authoritative.

## Non-goals

- LangGraph, graph nodes, retry-loop execution, and feature-engineering stage
  behavior now exist in later Day 14 work. See
  `day14d_retry_execution_addendum.md` and the current `src/orchestration/`
  package for amendments to this original design note.
- No LLM calls.
- No real dataset.
- No human-approval logic.

## Open questions for Moayed

- Should `current_stage` remain the readable string enum defined here, or become
  an integer step index before Day 14B?

  **Resolved:** `current_stage` remains the readable string `OrchestrationStage`
  enum as already defined in this document. No integer step index is
  introduced. Rationale: named enum members are insertion-safe (demonstrated by
  the `AWAITING_APPROVAL` addition, which required no renumbering) and
  self-documenting in artifacts and logs, whereas integer positions carry no
  meaning without an external lookup and are brittle whenever a stage is
  inserted or reordered.
- Should `artifact_paths` be a flat dictionary, or be nested per stage (for
  example, search, baseline, and summary)?

  **Resolved:** `artifact_paths` is nested per stage, not flat. Structure: a
  top-level dict keyed by the lowercased `OrchestrationStage` member name (for
  example `"search"`, `"baseline_evaluation"`), where each value is a dict of
  that stage's exact artifact field names to their path values (for example
  `artifact_paths["search"]["prediction_artifact_path"]`,
  `artifact_paths["baseline_evaluation"]["labels_path"]`). Rationale: this mirrors the
  actual verified filesystem layout, where search and baseline artifacts
  already live under separate directories, and it avoids future field-name
  collisions (for example if a later held-out-test stage also produces a
  "label path") without inventing disambiguating renamed keys, which the
  dataclass-mapping section already establishes as something to avoid.
- Should `warnings` remain one flat list, or be grouped by stage while preserving
  each warning string?

  **Resolved:** `warnings` is grouped by stage, not a single flat list.
  Structure: a dict keyed by stage name (for example `"profile"`, `"search"`),
  where each value is a `list[str]` of the warning strings produced at that
  stage, preserving each warning exactly as reported by the underlying
  component (for example `SearchResult.warnings` feeds `warnings["search"]`
  directly; no warning text is altered). Rationale: warnings from different
  stages carry different meaning and require different human triage — for
  example a profiling-stage warning about potential data-quality risk is a
  different category from a search-stage library-deprecation warning — and
  grouping preserves that provenance for any future review or explanation
  layer, consistent with the same rationale already applied to
  `artifact_paths`.
- Should `error_state` describe only the terminal failure, or retain
  partial/recoverable stage errors before a terminal outcome?

  **Resolved:** `error_state` retains per-stage errors, not just the terminal
  failure. Structure: a dict keyed by stage name, where each value is the
  `list[str]` of errors produced at that stage (for example a
  `SearchResult.errors` or `EvaluationResult.errors` list feeds
  `error_state["search"]` or `error_state["candidate_evaluation"]` directly,
  preserved even if a later retry attempt or later stage subsequently
  succeeds).
- Should a future graph pass the existing dataclass instances as typed transient
  boundary values, or persist each result once and keep only its path in state?

  **Resolved for Day 14B:** `SearchResult`, `EvaluationResult`, `BaselineResult`,
  and `DecisionResult` remain live Python objects passed directly between stages
  in memory. No persistence-by-path mechanism is implemented now.

  However, Day 14B node design must not assume these objects can only ever exist
  in memory: every boundary value must remain representable through the existing
  `to_dict()`/`to_json()` methods already defined on `SerializableContract` in
  `src/modeling/schemas.py`, so that persistence-by-path can be added later (for
  example, when a human-approval pause/resume capability is introduced) without
  requiring every node that touches these objects to be rewritten.

  This resolution introduces no persistence code, no checkpointer, and no
  LangGraph dependency.
