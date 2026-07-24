# Day 25 — Adult Income Unseen-Dataset Evaluation

## Verdicts

The authoritative run is `day25-adult-income-20260723-authoritative`.

| Verdict | Result |
|---|---|
| System correctness | **Failed** |
| Reproducibility | **Passed** |
| Overall | **Failed** |
| CLI exit code | `1` |

System correctness failed because both approved executions recorded the same search-node
failure before candidate or baseline evaluation. Reproducibility passed because the two
observations were equal after only the declared volatile-field normalization; the report
contains zero remaining difference pointers.

Authoritative JSON:
`artifacts/agentic_automl/unseen_runs/day25-adult-income-20260723-authoritative/day25_evaluation.json`

## Dataset and target adapter

OpenML Adult was fetched with `data_id=1590`, `as_frame=True`, and `parser="auto"` on
2026-07-24 UTC. OpenML identified the dataset as `adult`, version 2.

| Evidence | Value |
|---|---:|
| Rows | 48,842 |
| Raw feature columns | 14 |
| Integer columns | 6 |
| Categorical columns | 8 |
| Feature nulls | 6,465 |
| Literal `"?"` values | 0 |
| Target nulls | 0 |
| Deep memory including target | 2,786,015 bytes |

The observed target labels were exactly `<=50K` and `>50K`. The narrow adapter mapped
`<=50K` to integer `0` and `>50K` to integer `1`. It also accepts only the documented
dotted variants (`<=50K.` and `>50K.`); null and unknown labels are rejected. Feature
nulls were preserved without replacement. For this OpenML payload, missing sentinels
were represented as null values rather than literal question-mark categories.

## Fixed split

One stratified split used `test_size=0.25` and `random_state=42`. Both repetitions reused
the same split objects.

| Split | Rows | Columns | Class 0 | Class 1 |
|---|---:|---:|---:|---:|
| Training | 36,631 | 14 | 27,866 | 8,765 |
| Validation | 12,211 | 14 | 9,289 | 2,922 |

The values/index/schema/dtypes/targets/class-count fingerprint was:

`e253bdb03b2073fb3b3b4176e095d2f9091fb517df7cfca471bea068dd542251`

The fingerprint remained unchanged after each workflow execution.

## Policy and approval evidence

Both repetitions used:

- Dataset source `openml:adult:data_id=1590`
- Search time budget 3 seconds
- Retry budget 0
- Minimum ROC-AUC improvement 0.05
- Active deadline 300 seconds
- Dataset limits of 100,000 rows, 500 columns, and 512 MiB
- Artifact limit of 1 GiB
- One typed `approve` response to the one pending bounded-search request

Both approval requests reported 36,631 × 14 training data, 12,211 × 14 validation data,
zero retries used, zero retries remaining, and the completed pre-approval route
`profile → feature_engineering → preprocess → approval_request`.

No deadline or artifact-quota violation occurred. Active execution evidence was 3.189
seconds for repetition 1 and 0.688 seconds for repetition 2. The artifact ledger recorded
zero charged modeling bytes because search failed before producing modeling artifacts.

## Observed executions

Both repetitions recorded:

- Supervisor status `failed`
- Execution outcome `node_recorded_failure`
- Approval status `approved`
- One approval request and one response
- One attempted search
- Route
  `profile → feature_engineering → preprocess → approval_request → approval_gate → search`
- No candidate evaluation, baseline evaluation, improvement, or final decision

The exact recorded search error in both runs was:

> search stage raised TypeError: Encoders require their input argument must be uniformly
> strings or numbers. Got ['int', 'str']

Both runs also recorded the same pandas warning that format could not be inferred and
individual elements would be parsed with `dateutil`.

Because candidate and baseline evaluation were never reached, there are no ROC-AUC
values to independently recalculate and no improvement or `ACCEPT`/`STOP` decision to
verify. The harness did not invent those missing results. This is the reason system
correctness failed.

Each repetition persisted one authoritative `approval_summary.json` beneath its isolated
repetition root. The returned terminal evidence matched the persisted summary, all
reported paths were contained under the relevant repetition root, and both summaries
were strict JSON.

## Repetition comparison

The canonical comparison normalized only run-derived IDs, paths below the repetition
root, observation duration, explicit search runtime, and active-execution timing. It did
not normalize decisions, metrics, warnings, errors, routes, approval values, counts,
budget violations, artifact byte totals, configurations, or artifact structure.

There were **zero** remaining JSON Pointer differences. The identical failure is
therefore reproducible, but reproducibility does not turn the failed system-correctness
verdict into success.

## Tests

The focused suite covers target mappings and rejection, null/literal-category
preservation, metadata, deterministic splitting and fingerprints, immutable strict-JSON
contracts, allowlist-only normalization, exact difference pointers, independent metric
and decision verification, artifact containment, and aggregate verdict behavior.

The real network evaluation is separate from pytest; unit tests patch OpenML or use
local fixtures.

## Limitations and remaining risk

This evaluates one fixed validation split. It is not an untouched third test set and
does not establish deployed-model generalization.

The revealed compatibility problem is in the existing production path presented with
this unseen dataset: categorical encoder input contains mixed integer and string values.
Day 25 intentionally does not repair the data, coerce categories, or modify production
preprocessing. A later scoped change should diagnose the exact transformation that
introduces the mixed types, harden it without changing leakage or missing-value policy,
and then rerun Day 25 under a new evaluation ID.
