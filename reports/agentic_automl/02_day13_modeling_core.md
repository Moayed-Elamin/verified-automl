# Day 13 Modeling Core Checkpoint

## Objective

Day 13 established and validated a deterministic binary-classification modeling
core. Python owns preprocessing, bounded search, artifact persistence, metric
verification, baseline construction, and the accept/retry/stop decision. This
checkpoint validates those components with synthetic data only; it is not
production model approval.

## Implemented Architecture

The validated workflow is:

```text
training-data profiling
-> profile-driven preprocessing construction
-> train-only preprocessing fit
-> explicit train/validation FLAML search
-> independent candidate evaluation
-> evaluator-verified dummy baseline
-> deterministic decision gate
-> structured integration summary
```

Component responsibilities:

- `src/modeling/schemas.py` defines serializable dataclass contracts and enums for
  search, evaluation, baseline, and decision results.
- `src/modeling/search.py` validates train/validation inputs, fits the supplied
  preprocessing estimator on training data only, transforms training and validation
  separately, invokes bounded FLAML search, and saves validation artifacts.
- `src/modeling/evaluation.py` loads saved NumPy arrays and recomputes ROC AUC,
  average-precision PR AUC, log loss, precision, recall, F1, and the confusion
  matrix without trusting search metadata.
- `src/modeling/baseline.py` fits a deterministic prior-based `DummyClassifier`
  using training labels only, predicts on the validation population, saves its
  artifacts, and delegates all metric calculations to the independent evaluator.
- `src/modeling/decision.py` compares verified candidate and baseline evidence.
  It supports higher-is-better decision metrics, rejects `LOG_LOSS` as a primary
  metric, returns `STOP` for invalid evaluation evidence, and raises clear errors
  for malformed objects or invalid configuration.
- `scripts/run_day13_integration.py` coordinates the existing profiler,
  preprocessing builder, search, evaluator, baseline, and decision APIs. It does
  not implement replacements for those components.

Day 13 source and validation files consist of `src/modeling/`, `tests/modeling/`,
and `scripts/run_day13_integration.py`. This checkpoint adds this report and the
minimal Day 13 exclusions in `.gitignore`. Existing profiling and preprocessing
logic was reused unchanged.

## Data Boundaries And Leakage Controls

- The synthetic dataset is split into an explicit stratified training set and
  validation set. No final test set is created or used.
- The profiler receives the training frame. The target is then separated into
  `y_train` and `y_val` before preprocessing or search.
- Search calls the preprocessor's `fit` method only with `X_train` and `y_train`.
  Validation data is passed only to `transform` and to FLAML's explicit `X_val`
  and `y_val` inputs.
- Unit-test spies verify one training fit and separate train/validation transforms.
- The integration runner rejects the target in either raw feature frame, in fitted
  preprocessor column selections, or in transformed feature names.
- The fresh run saved 10 target-free input columns and 14 target-free transformed
  columns.
- Candidate and baseline validation label artifacts were independently loaded and
  confirmed identical. Both evaluations used 40 rows and threshold `0.5`.

No Day 13 workflow uses KKBox, external customer data, a final test set, generated
Python, unrestricted estimator loading, a retry loop, LangGraph, or an LLM agent.

## Validation Evidence

Standard unittest discovery executed 70 tests:

```text
Ran 70 tests in 4.588s
OK
```

Result: 70 passed, 0 failed, 0 errors, 0 skipped. Discovery included schema,
mocked and real-FLAML search, evaluator, baseline, decision hardening, and real
synthetic integration coverage. The count matched the expected inventory without
filtering or manipulation.

No standalone preprocessing test file currently exists. Preprocessing boundaries
are covered by search spy tests and by the real integration test. This is not a
validation blocker, but dedicated preprocessing regression tests remain a useful
future hardening item.

Compilation succeeded for all six `src/modeling/*.py` files, both
`src/preprocessing/*.py` files, and `scripts/run_day13_integration.py`: nine files
in total.

Schema dictionary and JSON serialization passed unit tests. The fresh summary's
candidate, baseline, and decision objects were also independently confirmed to be
JSON serializable.

## Fresh Integration Run

Configuration:

- Run ID: `day13e1-877d54b2c6d5`
- Dataset: deterministic synthetic binary classification, 160 rows
- Split: 120 training rows and 40 validation rows, stratified and balanced
- Numeric treatment: rounded to one decimal to avoid synthetic near-unique columns
  being classified as identifiers
- Added categorical features: two deterministic low-cardinality columns
- Primary metric: ROC AUC
- FLAML estimator allowlist: `lrl1` only
- FLAML time budget: 3 seconds
- Random seed: 42
- Candidate and baseline threshold: 0.5
- Minimum improvement: 0.0
- Retries remaining: 0
- Policy scope: `integration_validation_only`

Selected estimator: `lrl1`. Search runtime: 2.9805 seconds.

Verified candidate metrics:

| Metric | Value |
| --- | ---: |
| ROC AUC | 0.870000 |
| PR AUC | 0.892672 |
| Log loss | 0.480033 |
| Precision | 0.850000 |
| Recall | 0.850000 |
| F1 | 0.850000 |

Candidate confusion matrix: `[[17, 3], [3, 17]]`.

Verified baseline metrics:

| Metric | Value |
| --- | ---: |
| ROC AUC | 0.500000 |
| PR AUC | 0.500000 |
| Log loss | 0.693147 |
| Precision | 0.500000 |
| Recall | 1.000000 |
| F1 | 0.666667 |

Baseline confusion matrix: `[[0, 20], [0, 20]]`.

The verified ROC-AUC improvement was `0.37`, exactly matching the candidate metric
minus the baseline metric in `DecisionResult`. The final integration-only decision
was `ACCEPT`. This decision demonstrates wiring and policy execution only; it is
not approval of a production model.

## Artifacts And Environment

Fresh-run artifacts:

- `artifacts/agentic_automl/runs/day13e1-877d54b2c6d5/validation_labels.npy`
- `artifacts/agentic_automl/runs/day13e1-877d54b2c6d5/validation_probabilities.npy`
- `artifacts/agentic_automl/runs/day13e1-877d54b2c6d5/search_metadata.json`
- `artifacts/agentic_automl/runs/day13e1-877d54b2c6d5/baseline/baseline_validation_labels.npy`
- `artifacts/agentic_automl/runs/day13e1-877d54b2c6d5/baseline/baseline_validation_probabilities.npy`
- `artifacts/agentic_automl/runs/day13e1-877d54b2c6d5/day13_summary.json`

All files exist locally, use the same run ID, and are excluded from commits. The
summary is valid JSON, records package versions and warnings, and reports the same
sample counts, thresholds, and improvement as the independently loaded artifacts.

Validated versions:

- Python 3.11.9
- NumPy 2.4.6
- pandas 3.0.3
- scikit-learn 1.9.0
- FLAML 2.6.0

FLAML was installed in the project virtual environment with:

```text
pip install "flaml[automl]"
```

The repository currently has no formal dependency packaging or pinned environment
configuration. This is a known reproducibility gap. No packaging files were added
as part of this checkpoint.

Captured warnings were:

- pandas could not infer a date format while the generic profiler examined string
  columns and fell back to per-element parsing.
- scikit-learn reported that the logistic-regression `penalty` argument used by the
  current FLAML integration is deprecated.
- scikit-learn reported an inconsistent deprecated `penalty=l1` and `l1_ratio=0.0`
  combination.
- scikit-learn reported that logistic-regression `n_jobs=-1` has no effect in the
  validated version.

These warnings did not invalidate predictions or metrics, but the FLAML and
scikit-learn compatibility warnings should be revisited during dependency pinning.

## Limitations And Remaining Work

- Integration used a synthetic dataset only.
- Search allowed only `lrl1` and used an intentionally small three-second budget.
- The decision policy was explicitly for integration validation only.
- No retry execution loop exists.
- No LangGraph or LLM orchestration exists.
- No final test set was used.
- The checkpoint is not production model approval.

The next stage may add bounded agent orchestration around these deterministic tools:
structured run-state management, retry-budget execution, stop conditions, tool-call
error propagation, and final structured reporting. The orchestration layer must not
move validation, preprocessing, training, metrics, or artifact creation out of
Python.

DAY_13_MODELING_CORE_VALIDATED = PASS
