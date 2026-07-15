"""Pandas-only structured DataFrame profiling for downstream LLM interpretation."""

import json
from typing import Any

import numpy as np
import pandas as pd

ID_UNIQUE_RATIO_THRESHOLD = 0.95
HIGH_CORRELATION_THRESHOLD = 0.95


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


def profile_dataframe(df: pd.DataFrame, target_col: str | None = None) -> dict[str, Any]:
    n_rows, n_columns = df.shape

    columns: dict[str, Any] = {}
    datetime_columns: list[str] = []
    likely_id_columns: list[str] = []
    numeric_stats: dict[str, Any] = {}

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
    }


if __name__ == "__main__":
    df = pd.read_parquet(
        r"D:\SAIT\ML projects\Enterprise Customer Churn Prediction (KKBox)\data\processed\processed_data_hist_v1.parquet"
    )
    profile = profile_dataframe(df, target_col="is_churn")
    print(json.dumps(profile, indent=2))
