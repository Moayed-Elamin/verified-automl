# Bank Mechanism Test — Findings

## 1. Context and evidence basis

This was the **second mechanism test** of the Day 14 LangGraph orchestration,
run against the Bank Customer Churn dataset: `Churn_Modelling.csv`, 10,000 rows
and 14 columns, obtained from the
[GitHub-hosted source CSV](https://raw.githubusercontent.com/selva86/datasets/master/Churn_Modelling.csv)
and retained locally as
[`bank_churn.csv`](../../experiments/bank_mechanism_test/bank_churn.csv). Banking
is deliberately different from the telecom/subscription domain of the first
[Telco mechanism test](telco_mechanism_test_findings.md#1-context). The purpose
was to test the column-name-agnostic design against another dissimilar, real
dataset rather than another variation of the same dataset shape.

The run used
[`experiments/bank_mechanism_test/run_bank.py`](../../experiments/bank_mechanism_test/run_bank.py#L72-L134).
All 13 feature columns were passed raw; only `Exited` was separated as the
target. `Exited` was already numeric `0`/`1`, so it needed no encoding
([`run_bank.py`, lines 75–83](../../experiments/bank_mechanism_test/run_bank.py#L75-L83)).
That differs from the Telco run, where `Churn` had to be encoded from
`Yes`/`No` to `1`/`0`
([`telco_mechanism_test_findings.md`, lines 13–18](telco_mechanism_test_findings.md#L13-L18)).
The harness used an 80/20 stratified split, profiled the 8,000-row training
frame only, allowed 45 seconds for FLAML over `lrl1` and `rf`, set
`retry_budget=1`, and required no improvement beyond the baseline for acceptance
([`run_bank.py`, lines 85–126](../../experiments/bank_mechanism_test/run_bank.py#L85-L126)).

Existing artifacts were reused rather than overwriting them with a rerun. The
persisted metadata records the 45-second first-attempt search, 8,000 training
rows, 2,000 validation rows, and an `rf` selection
([`search_metadata.json`, lines 2–23](../../experiments/bank_mechanism_test/artifacts/attempt_1/agentic_automl/runs/bank-mechanism-test-01/search_metadata.json#L2-L23)).
The numeric results below were independently recomputed with the repository's
evaluation and decision functions from the saved
[candidate labels](../../experiments/bank_mechanism_test/artifacts/attempt_1/agentic_automl/runs/bank-mechanism-test-01/validation_labels.npy),
[candidate probabilities](../../experiments/bank_mechanism_test/artifacts/attempt_1/agentic_automl/runs/bank-mechanism-test-01/validation_probabilities.npy),
[baseline labels](../../experiments/bank_mechanism_test/artifacts/attempt_1/agentic_automl/runs/bank-mechanism-test-01/baseline/baseline_validation_labels.npy),
and
[baseline probabilities](../../experiments/bank_mechanism_test/artifacts/attempt_1/agentic_automl/runs/bank-mechanism-test-01/baseline/baseline_validation_probabilities.npy).

## 2. Headline result

The graph **completed cleanly end to end** and reached **`ACCEPT`** and
**`FINALIZED` on the first attempt**, with no retry:

- candidate ROC-AUC: **0.8664565952701546** (approximately **0.866**)
- majority-class baseline ROC-AUC: **0.5**
- observed improvement: **0.3664565952701546** (approximately **0.366**)
- `error_state`: **zero entries**
- `warnings`: **zero entries**
- `node_calls`: `profile -> preprocess -> search -> candidate_evaluation ->
  baseline_evaluation -> decision`
- `retries_used`: **0** of a budget of 1

The saved candidate and baseline artifacts both re-evaluate as valid with empty
evaluation error lists. Applying the actual decision rule to those persisted
results produces:

```text
ACCEPT: metric=roc_auc; candidate=0.86645659527; baseline=0.5;
observed improvement=0.36645659527; minimum improvement=0.
```

This agrees with the decision rule, which accepts when observed improvement is
at least the configured minimum
([`src/modeling/decision.py`, lines 187–194](../../src/modeling/decision.py#L187-L194)).
An accepted decision advances the control state from `decision` to `FINALIZED`
([`src/orchestration/nodes.py`, lines 52–69](../../src/orchestration/nodes.py#L52-L69)
and [lines 237–260](../../src/orchestration/nodes.py#L237-L260)),
and routes directly to graph end rather than to `retry`
([`src/orchestration/graph.py`, lines 39–43](../../src/orchestration/graph.py#L39-L43)
and [lines 58–71](../../src/orchestration/graph.py#L58-L71)).
The completed search result itself carries empty `warnings` and `errors`
([`src/modeling/search.py`, lines 266–275](../../src/modeling/search.py#L266-L275)).
Together with the single persisted `attempt_1` artifact tree and valid
candidate/baseline evidence, this confirms the clean six-stage path with no
loop.

This is numerically stronger than the Telco test's approximately **0.840**
ROC-AUC
([`telco_mechanism_test_findings.md`, lines 26–40](telco_mechanism_test_findings.md#L26-L40)).
More importantly, it comes from a genuinely different domain. The result
therefore reinforces that the Day 14 orchestration and Day 11–13
profiling/preprocessing/modeling core generalize rather than being tuned to one
dataset shape.

## 3. True identifiers were correctly dropped

Direct inspection of the full CSV shows that both `RowNumber` and `CustomerId`
have 10,000 distinct values across 10,000 rows: 100% cardinality. The exact
train-only frame profiled during the run likewise has 8,000 distinct values for
each across 8,000 rows. The resulting `columns_by_treatment` output was:

```text
[drop]
  - RowNumber
  - CustomerId
  - EstimatedSalary
  - Exited
```

`Exited` is in this bucket because it is the target. `RowNumber` and
`CustomerId` are there because the profiler identified them as likely IDs;
`EstimatedSalary` is the erroneous third entry discussed below. The routing is
confirmed by the pipeline rule that places every
`profile['likely_id_columns']` entry into `drop`
([`src/preprocessing/pipeline.py`, lines 129–165](../../src/preprocessing/pipeline.py#L129-L165)),
and the harness prints the returned `columns_by_treatment` directly
([`run_bank.py`, lines 158–162](../../experiments/bank_mechanism_test/run_bank.py#L158-L162)).

## 4. Significant finding: `EstimatedSalary` was silently dropped

`EstimatedSalary` is a genuine continuous numeric feature. In the unmodified
10,000-row CSV it is `float64`, has no missing values, and ranges from **11.58**
to **199,992.48**. Nevertheless, the pipeline dropped the column completely,
placing it in the same treatment bucket as the two true identifiers.

The root cause is confirmed directly. `EstimatedSalary` has **9,999 distinct
values across 10,000 rows**, a uniqueness ratio of **0.9999**. The graph profiles
only its training frame; there the observed count was **7,999 distinct values
across 8,000 rows**, a ratio of **0.999875**. This train-only number is the one
that actually drove the run, while the 9,999/10,000 figure describes the full
source dataset. Both exceed `profile_dataframe`'s
`ID_UNIQUE_RATIO_THRESHOLD = 0.95`
([`src/eda/profile.py`, line 10](../../src/eda/profile.py#L10) and
[lines 79–97](../../src/eda/profile.py#L79-L97)).
The profiler therefore adds `EstimatedSalary` to `likely_id_columns`, and the
preprocessing pipeline unconditionally drops likely-ID columns before numeric
treatment is considered
([`src/preprocessing/pipeline.py`, lines 127–165](../../src/preprocessing/pipeline.py#L127-L165)).

This is a silent quality failure: an uncorrupted continuous measurement is
removed as identifier-like, yet the graph still completes with no error or
warning.

## 5. Second independent confirmation of the failure class

This is the **second independent real-data confirmation** that a legitimate
predictor can be silently mishandled by the profiler/preprocessor boundary. The
first was Telco's `TotalCharges`
([`telco_mechanism_test_findings.md`, lines 64–91](telco_mechanism_test_findings.md#L64-L91)),
but the mechanisms are structurally different:

- `TotalCharges` contained 11 blank strings, which forced a text dtype. It was
  classified as high-cardinality categorical, so its numeric magnitude was
  discarded even though the column survived as a frequency-encoded categorical
  feature. This was a **dtype-classification problem**.
- `EstimatedSalary` is clean numeric data. Its natural near-uniqueness alone
  crossed the global 0.95 threshold, and the entire column was dropped. This is
  a **cardinality-threshold problem**.

Thus the common symptom is that a real predictor is silently discarded as a
usable numeric predictor with no error or warning, although the exact treatment
differs. Two different root causes producing that symptom are stronger evidence
of a general gap in the ID-detection heuristic than either finding alone.

## 6. A previously theoretical limitation is now confirmed on real data

This finding upgrades a previously recorded limitation from synthetic/theoretical
to confirmed on genuine, unmodified real-world data. The source attribution
matters:

- The exact warning, **“synthetic near-unique floating-point features can appear identifier-like”**,
  appears in section 7.1 of
  [`CLAUDE_AUTOML_DAY13_HANDOFF.md`, lines 164–188](../../CLAUDE_AUTOML_DAY13_HANDOFF.md#L164-L188).
  That section also says, **“the Day 13 integration locally rounded synthetic numeric values to one decimal.”**
- The Day 13 checkpoint report does **not** contain the first quoted warning. It
  records the workaround instead: **“Numeric treatment: rounded to one decimal to avoid synthetic near-unique columns being classified as identifiers”**
  ([`02_day13_modeling_core.md`, lines 99–107](02_day13_modeling_core.md#L99-L107)).

Previously, the behavior had been observed only with synthetic data and avoided
by rounding to one decimal place. `EstimatedSalary` confirms that the same
failure mode occurs in an authentic, untouched continuous feature; it is not
only a synthetic-data artifact.

## 7. Smaller read-only inspection findings

### Binary zeroes are reported as suspicious sentinels

The exact train-only profile flags zero values in `HasCrCard` (29.125%),
`IsActiveMember` (48.5125%), and the target `Exited` (79.625%). All three are
legitimately binary zero/one columns, so these are false-positive sentinel
reports rather than evidence of corruption.

The cause is mechanical: `0` is in `SENTINEL_CANDIDATES`, the threshold is 5%,
and every non-Boolean numeric column is checked without an exemption for a
legitimate two-level `0`/`1` domain
([`src/eda/profile.py`, lines 14–15](../../src/eda/profile.py#L14-L15) and
[lines 99–134](../../src/eda/profile.py#L99-L134)).
This did not affect column routing in this run, but it reduces the precision of
the profile evidence presented downstream.

### `Surname` survives as a high-cardinality categorical

`Surname` has 2,932 distinct values across all 10,000 rows, a uniqueness ratio
of **0.2932**. In the train-only profile it has 2,620 distinct values across
8,000 rows, or **0.3275**. Both are below the 0.95 ID threshold, so `Surname` is
not dropped. As a string column with more than 25 distinct values, it is routed
to `high_cardinality_categorical` and frequency-encoded
([`src/preprocessing/pipeline.py`, lines 179–202](../../src/preprocessing/pipeline.py#L179-L202)
and [lines 313–330](../../src/preprocessing/pipeline.py#L313-L330)).

That is correct under the current rules, but `Surname` is a near-identifier,
identifier-adjacent feature that may carry incidental, non-causal signal. Its
survival in the feature set is therefore worth recording even though it is not
a rule violation.

## 8. Findings only; no fix was made

None of these findings was acted on. No change was made during this test to
`src/eda/profile.py`, `src/preprocessing/pipeline.py`, or any other source file.
The existing bank harness and artifacts were inspected but not rewritten; this
findings document is the only new file produced by this documentation task.

Any future change to ID detection should be general rather than tailored to
`EstimatedSalary` or `TotalCharges`. For example, it could consider whether a
near-unique numeric column has the structure of a genuine continuous measurement
or the structure of an identifier, instead of using uniqueness ratio alone.
That would follow the same general-purpose reasoning already recorded for the
Telco finding
([`telco_mechanism_test_findings.md`, lines 105–120](telco_mechanism_test_findings.md#L105-L120)).
There are now two independent real-data cases motivating such a review rather
than one.
