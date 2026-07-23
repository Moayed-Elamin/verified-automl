# Day 21B: Adversarial Hardening

## Objective

Day 21B converts the Day 21A observational weaknesses into deterministic input
rejections and crash-safe reporting. The Day 21A report remains the historical
before-state. This phase adds no LLM authority, dataset repair, API, deployment,
or modeling-algorithm change.

## Trust Boundaries

Raw datasets are validated before deterministic splitting. Caller-owned prepared
splits are validated before graph or checkpointer construction. A rejected input
raises one `InputValidationError`, writes no run directory or model artifact, and
contains a strict-JSON-safe `InputValidationIssue`.

Raw validation order:

1. pandas DataFrame
2. target column present
3. one-dimensional target
4. numeric, non-boolean target
5. finite target
6. values limited to 0 and 1
7. both classes present
8. deterministic split
9. prepared-split validation

Prepared-split order:

1. nonempty string dataset source
2. pandas feature frames
3. nonempty rows and columns
4. nonempty string column labels
5. unique columns
6. identical train/validation schema and order
7. no target-derived feature names
8. one-dimensional targets
9. matching feature/target lengths
10. numeric, non-boolean targets
11. finite targets
12. values limited to 0 and 1
13. both classes in each split
14. no positive or negative infinity in numeric features

Validation is fail-fast in this order and never mutates caller data.

## Error Contract

Each issue contains `code`, `phase="input_validation"`, `field`, `message`, and
strict-JSON-safe `details`.

| Code | Meaning |
|---|---|
| `INVALID_DATASET_SOURCE` | Dataset provenance is not a nonempty string |
| `INVALID_FEATURE_FRAME` | A feature input is not a DataFrame |
| `EMPTY_FEATURE_FRAME` | A feature frame has no rows or columns |
| `INVALID_FEATURE_COLUMN` | A column label is not a nonempty string |
| `DUPLICATE_FEATURE_COLUMNS` | A frame repeats a column label |
| `FEATURE_SCHEMA_MISMATCH` | Train and validation schemas or order differ |
| `INVALID_TARGET_SHAPE` | A target is not one-dimensional |
| `TARGET_LENGTH_MISMATCH` | Target length differs from its feature frame |
| `INVALID_TARGET_TYPE` | A target is nonnumeric or boolean |
| `NON_FINITE_TARGET` | A target contains NaN or infinity |
| `NON_BINARY_TARGET` | A target contains a value outside 0 and 1 |
| `SINGLE_CLASS_TARGET` | A named split lacks class 0 or class 1 |
| `NON_FINITE_FEATURE` | A numeric feature contains infinity |
| `MISSING_TARGET` | The raw dataset lacks the target |
| `TARGET_LEAKAGE` | A raw feature name is target-derived |

Boolean labels are intentionally rejected even though sklearn accepts them.
Day 21B chooses an explicit numeric `0/1` external contract; this is a scope and
compatibility decision, not an inherent modeling limitation.

## Leakage And Non-Finite Policies

The leakage boundary rejects the exact target and target-prefixed names such as
`target_proxy`, `target_encoded`, and `numeric__target_proxy` in either split.
Engineered and final model feature checks remain active. Name-based validation
cannot detect arbitrarily renamed or statistical leakage.

Feature NaN remains supported by the existing imputation pipeline. Positive and
negative infinity are rejected before graph construction. Target NaN and infinity
are rejected. Mixed object/string feature behavior remains unchanged.

## Reporting Encoding

Normal summaries retain complete evidence. Before persistence, a reporting-only
copy replaces non-finite numeric values with JSON `null` and records each
replacement under `reporting_encoding.non_finite_fields` using a deterministic
JSON Pointer, reason, and `NaN`/`Infinity`/`-Infinity` source marker.

This is not dataset repair: runtime state, metrics, model artifacts, and caller
data remain unchanged. JSON has no valid NaN or infinity literal, so null plus
explicit provenance is the valid and auditable representation.

## Crash-Safe Summary And Atomic Persistence

Attempt capture, normal summary construction, and reporting projection are
terminal safety boundaries. Failure in any boundary produces a fixed-schema
degraded summary with:

- failed supervisor status and null final decision
- explicit `summary_construction_failure` outcome
- workflow and summary errors kept separate
- run identity, raw dataset dimensions and columns
- safe approval and retry counts where available
- string-only known artifact paths
- empty attempt records and no metric-bearing evidence

The fallback is structurally incapable of containing a non-finite number.
`approval_status="unknown"` is used only when approval evidence cannot be
projected; Day 20B tracking accepts this field as a string.

Both normal and degraded summaries serialize with `allow_nan=False`, write to a
temporary file in the final directory, and atomically replace the authoritative
summary path. Persistence failure propagates rather than returning a false
terminal event.

## Before And After

| Scenario | Day 21A | Day 21B |
|---|---|---|
| Clean control | Completed | Completed |
| Missing feature values | Completed | Completed |
| Infinity | Search-node failure | Structured preflight rejection |
| Mixed numeric strings | Completed | Completed |
| Unseen validation category | Completed | Completed |
| High cardinality | Completed | Completed |
| Constant features | Completed | Completed |
| Five-percent positive class | Completed | Completed |
| Missing target | Raw `KeyError` | `MISSING_TARGET` |
| Malformed target | Raw conversion error | `INVALID_TARGET_TYPE` |
| Target proxy | Late summary crash and orphan artifacts | `TARGET_LEAKAGE` |

The imbalance harness produces train counts `{0: 114, 1: 6}` and validation
counts `{0: 38, 1: 2}`, so both splits satisfy the class policy.

## Verification

Focused validation, approval, adversarial, tracked-runner, and MLflow suites:
`79 passed`. The complete repository suite passed with `324 passed` and 66
existing date-inference warnings from `src/eda/profile.py`.

## Remaining Risks And Non-Goals

- Name-based checks cannot prove feature provenance.
- Boolean target support requires a future contract change.
- Disk failure can prevent persistence and therefore propagates.
- Preflight rejections intentionally create no summary artifact.
- Day 22 batch evaluation, automatic repair, API work, LLM validation,
  deployment, and modeling changes remain out of scope.
