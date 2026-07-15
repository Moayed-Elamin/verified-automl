"""Pandas-only structured DataFrame profiling for downstream LLM interpretation."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ID_UNIQUE_RATIO_THRESHOLD = 0.95
HIGH_CORRELATION_THRESHOLD = 0.95
OUTLIER_IQR_MULTIPLIER = 1.5
OUTLIER_PCT_THRESHOLD = 1.0
SENTINEL_CANDIDATES = [-999, -1, 0, 999, 9999, -9999]
SENTINEL_PCT_THRESHOLD = 5.0
NONNEGATIVE_NAME_HINTS = [
    "count",
    "days",
    "seconds",
    "payment",
    "price",
    "num_",
    "plays",
    "songs",
    "tenure",
    "history",
]
PARSEABLE_DATE_PCT_THRESHOLD = 80.0
RECENCY_NAME_PATTERNS = [
    "days_since",
    "days_ago",
    "days_to",
    "last_",
    "_date",
    "recency",
    "time_since",
]


def _to_native(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return None if np.isnan(value) else value
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _datetime_series_facts(series: pd.Series) -> dict[str, Any] | None:
    non_null = series.dropna()
    if non_null.empty:
        return None
    min_ts = non_null.min()
    max_ts = non_null.max()
    return {
        "min": min_ts.isoformat() if hasattr(min_ts, "isoformat") else str(min_ts),
        "max": max_ts.isoformat() if hasattr(max_ts, "isoformat") else str(max_ts),
        "span_days": int((max_ts - min_ts).days),
    }


def profile_dataframe(df: pd.DataFrame, target_col: str | None = None) -> dict[str, Any]:
    n_rows, n_columns = df.shape

    columns: dict[str, Any] = {}
    datetime_columns: list[str] = []
    likely_id_columns: list[str] = []
    numeric_stats: dict[str, Any] = {}
    outlier_summary: dict[str, Any] = {}
    suspicious_sentinel_values: list[dict[str, Any]] = []
    negative_values_in_nonnegative_columns: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = (missing_count / n_rows * 100) if n_rows else 0.0
        n_unique = int(series.nunique(dropna=True))
        dtype_str = str(series.dtype)

        columns[col] = {
            "dtype": dtype_str,
            "missing_count": missing_count,
            "missing_pct": round(missing_pct, 4),
            "n_unique": n_unique,
        }

        if pd.api.types.is_datetime64_any_dtype(series):
            datetime_columns.append(col)

        if n_rows > 0 and (n_unique / n_rows) >= ID_UNIQUE_RATIO_THRESHOLD:
            likely_id_columns.append(col)

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_stats[col] = {
                "min": _to_native(series.min()),
                "max": _to_native(series.max()),
                "mean": _to_native(series.mean()),
            }

            non_null_count = int(series.notna().sum())

            if non_null_count > 0:
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - OUTLIER_IQR_MULTIPLIER * iqr
                upper_bound = q3 + OUTLIER_IQR_MULTIPLIER * iqr
                outlier_count = int(((series < lower_bound) | (series > upper_bound)).sum())
                outlier_pct = round(outlier_count / non_null_count * 100, 4)
                if outlier_pct > OUTLIER_PCT_THRESHOLD:
                    outlier_summary[col] = {
                        "outlier_count": outlier_count,
                        "outlier_pct": outlier_pct,
                    }

                for sentinel in SENTINEL_CANDIDATES:
                    sentinel_count = int((series == sentinel).sum())
                    if sentinel_count == 0:
                        continue
                    sentinel_pct = round(sentinel_count / non_null_count * 100, 4)
                    if sentinel_pct > SENTINEL_PCT_THRESHOLD:
                        suspicious_sentinel_values.append(
                            {
                                "column": col,
                                "value": sentinel,
                                "pct_of_column": sentinel_pct,
                            }
                        )

            col_name_lower = col.lower()
            if any(hint in col_name_lower for hint in NONNEGATIVE_NAME_HINTS):
                negative_count = int((series < 0).sum())
                if negative_count > 0:
                    negative_values_in_nonnegative_columns.append(
                        {
                            "column": col,
                            "negative_count": negative_count,
                        }
                    )

    high_correlation_pairs: list[dict[str, Any]] = []
    numeric_cols = list(numeric_stats.keys())
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(method="spearman")
        for i, col_a in enumerate(numeric_cols):
            for col_b in numeric_cols[i + 1 :]:
                corr_value = corr_matrix.loc[col_a, col_b]
                if pd.isna(corr_value):
                    continue
                if abs(corr_value) > HIGH_CORRELATION_THRESHOLD:
                    high_correlation_pairs.append(
                        {
                            "column_a": col_a,
                            "column_b": col_b,
                            "spearman_corr": round(float(corr_value), 4),
                        }
                    )

    temporal_datetime_facts: dict[str, Any] = {}
    for col in datetime_columns:
        facts = _datetime_series_facts(df[col])
        if facts is not None:
            temporal_datetime_facts[col] = facts

    parseable_date_columns: dict[str, Any] = {}
    for col in df.columns:
        if col in datetime_columns:
            continue
        series = df[col]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        non_null_count = int(series.notna().sum())
        if non_null_count == 0:
            continue
        parsed = pd.to_datetime(series, errors="coerce")
        parsed_count = int(parsed.notna().sum())
        parsed_pct = parsed_count / non_null_count * 100
        if parsed_pct > PARSEABLE_DATE_PCT_THRESHOLD:
            facts = _datetime_series_facts(parsed)
            if facts is not None:
                parseable_date_columns[col] = facts

    recency_feature_candidates: list[dict[str, Any]] = []
    for col in df.columns:
        col_lower = col.lower()
        matched_pattern = next((p for p in RECENCY_NAME_PATTERNS if p in col_lower), None)
        if matched_pattern is None:
            continue
        candidate: dict[str, Any] = {"column": col, "pattern_matched": matched_pattern}
        if col in numeric_stats:
            candidate["min"] = numeric_stats[col]["min"]
            candidate["max"] = numeric_stats[col]["max"]
        recency_feature_candidates.append(candidate)

    temporal_facts = {
        "datetime_columns": temporal_datetime_facts,
        "parseable_date_columns": parseable_date_columns,
        "recency_feature_candidates": recency_feature_candidates,
    }

    target_summary: dict[str, Any] | None = None
    if target_col is not None:
        target_summary = {"name": target_col}
        if target_col in df.columns:
            value_counts = df[target_col].value_counts(dropna=False)
            total = int(value_counts.sum())
            target_summary["value_counts"] = {
                str(idx): int(count) for idx, count in value_counts.items()
            }
            target_summary["class_balance_pct"] = {
                str(idx): round(int(count) / total * 100, 4) if total else 0.0
                for idx, count in value_counts.items()
            }
        else:
            target_summary["error"] = "target_col not found in DataFrame"

    return {
        "n_rows": n_rows,
        "n_columns": n_columns,
        "target": target_summary,
        "columns": columns,
        "datetime_columns": datetime_columns,
        "likely_id_columns": likely_id_columns,
        "high_correlation_pairs": high_correlation_pairs,
        "numeric_stats": numeric_stats,
        "n_duplicate_rows": int(df.duplicated().sum()),
        "outlier_summary": outlier_summary,
        "suspicious_sentinel_values": suspicious_sentinel_values,
        "negative_values_in_nonnegative_columns": negative_values_in_nonnegative_columns,
        "temporal_facts": temporal_facts,
    }


if __name__ == "__main__":
    df = pd.read_parquet(
        r"D:\SAIT\ML projects\Enterprise Customer Churn Prediction (KKBox)\data\processed\processed_data_hist_v1.parquet"
    )
    profile = profile_dataframe(df, target_col="is_churn")
    print(json.dumps(profile, indent=2))

    output_path = Path(__file__).resolve().parents[2] / "profile_churn_sample.json"
    with open(output_path, "w") as f:
        json.dump(profile, f, indent=2)
