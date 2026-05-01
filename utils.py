"""
utils.py — Shared utilities for the discontinuation risk pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

# Columns that are identifiers, labels, or timestamps — not model features.
NON_FEATURE_COLUMNS = {
    "patient_id",
    "label",
    "label_eligible",
    "discontinued_within_60d",
    "event_timestamp",
    "expected_refill_due_date",
}


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as fh:
        return yaml.safe_load(fh)


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return the ordered list of model feature column names."""
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS]


def compute_baseline_statistics(
    X: pd.DataFrame,
    feat_cols: List[str],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute per-feature reference distributions for drift detection.

    For numeric features: mean, std, percentiles, and a histogram.
    For binary features: proportion of 1s.
    """
    stats: Dict[str, Any] = {}

    for col in feat_cols:
        s = X[col].dropna()
        entry: Dict[str, Any] = {
            "dtype": str(s.dtype),
            "count": int(len(s)),
            "null_rate": float(X[col].isna().mean()),
        }

        if s.dtype == bool:
            s = s.astype(int)

        if pd.api.types.is_numeric_dtype(s):
            entry.update(
                {
                    "mean": float(s.mean()),
                    "std": float(s.std()),
                    "min": float(s.min()),
                    "max": float(s.max()),
                    "median": float(s.median()),
                    "q25": float(s.quantile(0.25)),
                    "q75": float(s.quantile(0.75)),
                }
            )
            if s.nunique() <= 2:
                entry["type"] = "binary"
                entry["proportion_1"] = float(s.mean())
            else:
                entry["type"] = "numeric"
                counts, bin_edges = np.histogram(s, bins=n_bins)
                proportions = counts / max(counts.sum(), 1)
                entry["hist_bin_edges"] = [float(b) for b in bin_edges]
                entry["hist_proportions"] = [float(p) for p in proportions]
        else:
            entry["type"] = "categorical"
            vc = s.value_counts(normalize=True)
            entry["value_proportions"] = {str(k): float(v) for k, v in vc.items()}

        stats[col] = entry

    return stats


def generate_schema(
    X: pd.DataFrame,
    feat_cols: List[str],
) -> Dict[str, Any]:
    """Generate a column-level schema with dtypes, roles, and nullability."""
    schema: Dict[str, Any] = {"columns": {}}

    for col in X.columns:
        if col == "patient_id":
            role = "identifier"
        elif col in ("label", "discontinued_within_60d"):
            role = "target"
        elif col == "label_eligible":
            role = "filter"
        elif col == "event_timestamp":
            role = "timestamp"
        elif col in feat_cols:
            role = "feature"
        else:
            role = "metadata"

        schema["columns"][col] = {
            "dtype": str(X[col].dtype),
            "role": role,
            "nullable": bool(X[col].isna().any()),
        }

    schema["n_features"] = len(feat_cols)
    schema["feature_names"] = feat_cols
    return schema
