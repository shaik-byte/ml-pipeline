"""
predict.py — Batch inference for the discontinuation risk model.

Reads a pre-processed scoring feature table (artifacts/score_data_batch{n}.csv) and runs:
    1. Load serialized model + baseline statistics
    2. Align columns (handle unseen / missing dummies gracefully)
    3. Detect covariate drift (PSI per feature)
    4. Score every patient → produce ranked worklist with risk buckets
    5. Save predictions + drift report

Usage:
    python predict.py --batch batch1
    python predict.py --batch batch2
    python predict.py --batch batch1 --config my_config.yaml
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from utils import NON_FEATURE_COLUMNS, load_config

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────
# Drift detection
# ────────────────────────────────────────────────────────────


def _psi_numeric(
    expected_proportions: list,
    actual: np.ndarray,
    bin_edges: list,
    eps: float = 1e-4,
) -> float:
    """Population Stability Index for a single numeric feature."""
    counts, _ = np.histogram(actual, bins=bin_edges)
    act_prop = counts / max(counts.sum(), 1)
    psi = 0.0
    for e, a in zip(expected_proportions, act_prop):
        e = max(e, eps)
        a = max(a, eps)
        psi += (a - e) * np.log(a / e)
    return float(psi)


def detect_drift(
    X_score: pd.DataFrame,
    feat_cols: list,
    baseline_stats: Dict,
    psi_threshold: float = 0.20,
    binary_shift_threshold: float = 0.10,
) -> pd.DataFrame:
    """Compare scoring distributions against training baseline.

    Returns a DataFrame with one row per feature, flagging drift.
    """
    rows = []
    for col in feat_cols:
        if col not in baseline_stats or col not in X_score.columns:
            continue

        ref = baseline_stats[col]
        s = X_score[col].dropna()
        if len(s) == 0:
            continue

        row: Dict = {
            "feature": col,
            "type": ref.get("type", "unknown"),
            "ref_mean": ref.get("mean"),
            "score_mean": float(s.mean()) if pd.api.types.is_numeric_dtype(s) else None,
            "psi": None,
            "abs_shift": None,
            "drift_flag": False,
        }

        ftype = ref.get("type")

        if ftype == "numeric" and "hist_bin_edges" in ref:
            psi_val = _psi_numeric(
                ref["hist_proportions"],
                s.values,
                ref["hist_bin_edges"],
            )
            row["psi"] = round(psi_val, 4)
            row["drift_flag"] = psi_val > psi_threshold

        elif ftype == "binary":
            ref_p = ref.get("proportion_1", 0.5)
            act_p = float(s.mean())
            shift = abs(act_p - ref_p)
            row.update(
                {
                    "ref_p1": round(ref_p, 4),
                    "score_p1": round(act_p, 4),
                    "abs_shift": round(shift, 4),
                    "drift_flag": shift > binary_shift_threshold,
                }
            )

        rows.append(row)

    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────
# Column alignment
# ────────────────────────────────────────────────────────────


def align_columns(
    X_score: pd.DataFrame,
    train_feat_cols: list,
) -> pd.DataFrame:
    """Ensure scoring frame contains all training feature columns.

    Missing columns (e.g. an unseen dummy level at score time) are added and
    filled with 0. Extra columns are logged but left in the DataFrame; the model
    ignores them because scoring uses X_score[train_feat_cols] explicitly.
    """
    missing = [c for c in train_feat_cols if c not in X_score.columns]
    extra = [
        c for c in X_score.columns if c not in train_feat_cols and c not in NON_FEATURE_COLUMNS
    ]

    if missing:
        logger.warning("Adding %d missing columns (zero-filled): %s", len(missing), missing[:10])
        for c in missing:
            X_score[c] = 0

    if extra:
        logger.info("Ignoring %d extra columns not in training schema: %s", len(extra), extra[:10])

    return X_score


# ────────────────────────────────────────────────────────────
# Main scoring entry-point
# ────────────────────────────────────────────────────────────


def predict(
    config_path: str = "config.yaml",
    batch: str = "batch1",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config(config_path)

    # ── 1. Resolve pre-processed score feature path ─────────
    score_features = cfg["data"].get("score_features", {})
    feat_path = score_features.get(batch)
    if feat_path is None:
        raise ValueError(
            f"No score_features entry for batch='{batch}' in config. "
            f"Available: {list(score_features.keys())}"
        )
    if not Path(feat_path).exists():
        raise FileNotFoundError(
            f"Score feature table not found: {feat_path}\n"
            "Expected at artifacts/score_data_batch{n}.csv — verify your config.yaml paths."
        )

    # ── 2. Load features ────────────────────────────────────
    X_score = pd.read_csv(feat_path)
    logger.info("Loaded score features: %d rows ← %s", len(X_score), feat_path)

    # ── 3. Load model artifact ──────────────────────────────
    model_path = cfg.get("model", {}).get("artifact_path", "artifacts/model.pkl")
    with open(model_path, "rb") as fh:
        artifact = pickle.load(fh)

    model = artifact["model"]
    train_feat_cols = artifact["feature_columns"]
    top_k = artifact.get("top_k_pct", 0.20)

    # ── 4. Align columns ───────────────────────────────────
    X_score = align_columns(X_score, train_feat_cols)

    # ── 5. Drift detection ──────────────────────────────────
    stats_path = cfg.get("drift", {}).get(
        "baseline_stats_path",
        "artifacts/baseline_statistics.json",
    )
    psi_thr = cfg.get("drift", {}).get("psi_threshold", 0.20)
    bin_thr = cfg.get("drift", {}).get("binary_shift_threshold", 0.10)

    drift_df = pd.DataFrame()
    if Path(stats_path).exists():
        with open(stats_path, "r") as fh:
            baseline_stats = json.load(fh)

        drift_df = detect_drift(
            X_score,
            train_feat_cols,
            baseline_stats,
            psi_thr,
            bin_thr,
        )
        n_drifted = int(drift_df["drift_flag"].sum())
        if n_drifted:
            logger.warning("DRIFT detected in %d / %d features", n_drifted, len(drift_df))
            print(f"\n [CAUTION] DRIFT DETECTED — {n_drifted} feature(s):")
            print(drift_df[drift_df["drift_flag"]].to_string(index=False))
        else:
            print("\n [INFO] No significant drift detected.")
    else:
        logger.warning(
            "Baseline statistics file not found at %s — skipping drift check", stats_path
        )

    # ── 6. Score ────────────────────────────────────────────
    scores = model.predict_proba(X_score[train_feat_cols])[:, 1]

    # ── 7. Worklist ─────────────────────────────────────────
    threshold = float(np.sort(scores)[int((1 - top_k) * len(scores))])
    buckets = np.where(scores >= threshold, "High", "Medium/Low")

    worklist = X_score[["patient_id"]].copy()
    worklist["discontinuation_risk_score"] = np.round(scores, 4)
    worklist["risk_bucket"] = buckets
    worklist["rank"] = (-scores).argsort().argsort() + 1
    worklist.sort_values("rank", inplace=True)

    # ── 8. Save outputs ────────────────────────────────────
    pred_dir = Path(cfg.get("output", {}).get("predictions_dir", "artifacts/"))
    pred_dir.mkdir(parents=True, exist_ok=True)

    pred_path = pred_dir / f"predictions_{batch}.csv"
    worklist.to_csv(pred_path, index=False)
    logger.info("Saved predictions → %s", pred_path)

    if not drift_df.empty:
        drift_path = pred_dir / f"drift_report_{batch}.csv"
        drift_df.to_csv(drift_path, index=False)
        logger.info("Saved drift report → %s", drift_path)

    # ── 9. Summary ──────────────────────────────────────────
    print()
    print("=" * 64)
    print(f"  BATCH SCORING COMPLETE — {batch}")
    print("=" * 64)
    print(f"  Patients scored         : {len(worklist):,}")
    print(f"  High-risk (top {top_k:.0%})     : {int((buckets == 'High').sum()):,}")
    print(
        f"  Score distribution      : "
        f"min={scores.min():.3f}  median={np.median(scores):.3f}  max={scores.max():.3f}"
    )
    print(
        f"  Drift flags             : {int(drift_df['drift_flag'].sum()) if len(drift_df) else 'n/a'}"
    )
    print(f"  Predictions             : {pred_path}")
    print("=" * 64)

    return worklist, drift_df


# ────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
    )

    ap = argparse.ArgumentParser(description="Batch scoring for discontinuation risk.")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--batch", default="batch1", choices=["batch1", "batch2"])
    args = ap.parse_args()

    predict(config_path=args.config, batch=args.batch)
