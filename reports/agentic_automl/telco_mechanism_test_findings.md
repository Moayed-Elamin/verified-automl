# Telco Mechanism Test — Findings

## 1. Context

This was a deliberate mechanism test of the Day 14 LangGraph orchestration
against real, external, messy data: the **IBM Telco Customer Churn** dataset
(7,043 rows, 21 columns), downloaded from a GitHub-hosted mirror. This is **not**
the project's actual churn dataset (KKBox) — it was chosen precisely because it
is a genuinely different dataset, to test whether the orchestration and the Day
11–13 profiling/preprocessing/modeling core generalize beyond KKBox-specific
assumptions.

The run was driven by `experiments/telco_mechanism_test/run_telco.py`. Every
feature column was passed **completely raw** — no pre-cleaning of any kind. Only
the target was touched: `Churn` was encoded `Yes -> 1 / No -> 0`, because the Day
13 modeling core requires labels to be exactly `{0, 1}`. The `customerID` and
`TotalCharges` columns, both known to be problematic, were deliberately left
untouched so the profiler and preprocessing pipeline had to handle them with no
help.

Configuration: an 80/20 stratified split (train 5,634 / validation 1,409, both at
the 0.2654 churn rate), a genuine 45-second FLAML search over `["lrl1", "rf"]`
(not the 1–3 second smoke-test budgets used elsewhere), `retry_budget=1`, and
`minimum_improvement=0.0`.

## 2. Headline result

The graph **completed cleanly end to end**, reaching **`ACCEPT`** and
`FINALIZED` on the **first attempt** (no retry triggered):

- candidate ROC-AUC ≈ **0.84** against a **0.50** majority-class baseline
  (observed improvement ≈ 0.34)
- **zero** entries in `error_state`
- **zero** entries in `warnings`
- `node_calls`: `profile -> preprocess -> search -> candidate_evaluation ->
  baseline_evaluation -> decision` (clean linear path, no loop)

Reproduced across three runs at 0.8400 ± 0.00001 (0.840002, 0.839989, 0.839999);
the tiny differences are FLAML's time-budgeted search finding marginally
different configurations, and are immaterial.

This is real evidence that the **column-name-agnostic design goal holds**: the
system generalized to a dataset it was never tuned for, with no code changes,
and produced a credible churn model.

## 3. `customerID` was correctly dropped

The `customerID` column has 100% cardinality (7,043 / 7,043 unique values). It
was **correctly identified and dropped** by `profile_dataframe`'s ID-detection
heuristic. This is confirmed **directly**, via the printed
`columns_by_treatment` output — not inferred from the score:

```text
[drop]
  - customerID
  - Churn
```

Had the ID column not been detected, the pipeline would have attempted to
one-hot-encode thousands of distinct training values, which would very likely
have broken or degraded the search. The clean 0.84 result is consistent with the
column having been dropped, and the decision record proves it explicitly.

## 4. Significant finding: `TotalCharges` silently mishandled

`TotalCharges` is a genuinely **numeric** feature — the total dollar amount
billed to a customer — and is normally one of the stronger churn predictors. In
the raw file it has **text dtype**, because 11 rows hold blank strings. Those 11
rows are a meaningful structural case: they are brand-new customers with
`tenure = 0` who have not yet been billed a full cycle (all 11 also have
`Churn = No`).

The pipeline classified this column into **`high_cardinality_categorical`**
rather than numeric:

```text
[high_cardinality_categorical]
  - TotalCharges
```

The consequence: the column's actual numeric magnitude was **discarded** and the
value treated as opaque categorical text. A normally strong predictor was
effectively reduced to a high-cardinality string feature.

Critically, this produced **no error and no warning anywhere in the run's
evidence trail** — `error_state` and `warnings` were both empty. It is a
**silent quality loss**.

Because the model still reached 0.84 AUC *without* this signal, the current
result is best read as a **floor, not a ceiling**, on what the pipeline could
achieve on this dataset if `TotalCharges` were classified correctly.

## 5. Root cause (inference, not confirmed at code level)

The observed behavior is consistent with `profile_dataframe`'s
column-classification logic routing to categorical / high-cardinality treatment
based on **dtype and cardinality alone**, without checking whether a text-dtype
column is in fact numeric-coercible except for a small number of non-numeric
entries (such as blank strings).

**This is stated as an inference from the observed behavior, not as a confirmed
code-level fact.** The exact classification logic inside `profile_dataframe` was
not read as part of this test.

## 6. Suggested general-purpose fix (not implemented)

*Framed as a suggestion for future, deliberate, reviewed work — not implemented
here.*

Before classifying a text-dtype column as categorical, check what fraction of its
non-null values successfully coerce to numeric (for example via
`pd.to_numeric(..., errors="coerce")`). If that fraction is very high (above some
chosen threshold), treat the column as **numeric-with-missing-values** instead of
categorical: convert the non-coercible entries to `NaN` and let standard numeric
imputation handle them.

This is a **general rule, not a `TotalCharges`-specific special case**. It would
apply to any future dataset exhibiting the same pattern — a numeric column
corrupted by a small number of blank or placeholder strings — and is therefore
consistent with the column-name-agnostic design goal.

## 7. This finding was NOT acted on

No change was made to `src/eda/profile.py` or any other source file as part of
this test. The only artifact of this work is the experiment harness
(`experiments/telco_mechanism_test/run_telco.py`) and this findings document.

This document exists to preserve the evidence and reasoning for a future,
deliberate decision about whether and how to address the `TotalCharges`
mishandling.
