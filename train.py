"""
train.py — Training workflow for the discontinuation risk model.

Reads the pre-processed training feature table (artifacts/train_data.csv) and runs:
    1. Group-aware train / validation split
    2. Train baseline (L1 Logistic Regression) + advanced (HistGradientBoosting)
    3. Evaluate Recall@Top-K, Precision@Top-K, Lift, AUROC
    4. Persist: model.pkl, baseline_statistics.json, schema.json,
       metrics_summary.csv, top_drivers.csv

Usage:
    python train.py
    python train.py --config my_config.yaml
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import (
    compute_baseline_statistics,
    generate_schema,
    get_feature_columns,
    load_config,
)

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────
# Evaluation helpers
# ────────────────────────────────────────────────────────────


def metrics_at_top_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k_pct: float = 0.20,
) -> dict:
    """Recall, precision, and lift when the field team works top-K% of the worklist."""
    n = len(y_true)
    k = max(1, int(np.floor(k_pct * n)))
    top = np.argsort(-y_score)[:k]
    tp = y_true[top].sum()
    total_pos = y_true.sum()
    recall = tp / total_pos if total_pos else 0.0
    precision = tp / k
    lift = (tp / k) / (total_pos / n) if total_pos else 0.0
    return {
        "recall_at_top_k": float(recall),
        "precision_at_top_k": float(precision),
        "lift_at_top_k": float(lift),
    }


# ────────────────────────────────────────────────────────────
# Main training entry-point
# ────────────────────────────────────────────────────────────


def train(config_path: str = "config.yaml") -> dict:
    cfg = load_config(config_path)
    out_dir = Path(cfg.get("output", {}).get("predictions_dir", "artifacts/"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load pre-processed feature table ─────────────────
    train_features_path = cfg["data"]["train_features_path"]
    if not Path(train_features_path).exists():
        raise FileNotFoundError(
            f"Training feature table not found: {train_features_path}\n"
            "Expected at artifacts/train_data.csv — verify your config.yaml paths."
        )
    X = pd.read_csv(train_features_path)
    feat_cols = get_feature_columns(X)
    logger.info(
        "Loaded training features: %d rows, %d features ← %s",
        len(X),
        len(feat_cols),
        train_features_path,
    )

    # ── 2. Train / validation split ─────────────────────────
    eval_cfg = cfg.get("evaluation", {})
    test_size = eval_cfg.get("test_size", 0.25)
    seed = eval_cfg.get("random_seed", 42)
    top_k = eval_cfg.get("top_k_pct", 0.20)

    groups = X["patient_id"].values
    idx_tr, idx_va = next(
        GroupShuffleSplit(test_size=test_size, random_state=seed).split(X, groups=groups)
    )
    mask_tr = np.zeros(len(X), dtype=bool)
    mask_tr[idx_tr] = True

    X_train = X[mask_tr].query("label_eligible == 1").copy()
    X_valid = X[~mask_tr].query("label_eligible == 1").copy()
    y_train = X_train["label"].astype(int).values
    y_valid = X_valid["label"].astype(int).values

    logger.info(
        "Split → train=%d  valid=%d  train_prev=%.3f  valid_prev=%.3f",
        len(X_train),
        len(X_valid),
        y_train.mean(),
        y_valid.mean(),
    )

    # ── 3. Baseline: L1 Logistic Regression ─────────────────
    pipe_lr = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=False)),
            (
                "clf",
                LogisticRegression(
                    penalty="l1",
                    solver="liblinear",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe_lr.fit(X_train[feat_cols], y_train)
    y_score_lr = pipe_lr.predict_proba(X_valid[feat_cols])[:, 1]

    base = metrics_at_top_k(y_valid, y_score_lr, k_pct=top_k)
    base["auroc"] = float(roc_auc_score(y_valid, y_score_lr))
    base["model"] = "baseline_logit"

    coefs = pd.Series(
        pipe_lr.named_steps["clf"].coef_[0],
        index=feat_cols,
    ).sort_values(ascending=False)

    # ── 4. Advanced: Histogram-based Gradient Boosting ──────
    m_cfg = cfg.get("model", {}).get("params", {})
    hgb = HistGradientBoostingClassifier(
        max_iter=m_cfg.get("max_iter", 300),
        learning_rate=m_cfg.get("learning_rate", 0.10),
        min_samples_leaf=m_cfg.get("min_samples_leaf", 20),
        random_state=m_cfg.get("random_state", seed),
    )
    hgb.fit(X_train[feat_cols], y_train)
    y_score_hgb = hgb.predict_proba(X_valid[feat_cols])[:, 1]

    adv = metrics_at_top_k(y_valid, y_score_hgb, k_pct=top_k)
    adv["auroc"] = float(roc_auc_score(y_valid, y_score_hgb))
    adv["model"] = "advanced_hgb"

    # ── 5. Persist metrics & drivers ────────────────────────
    metrics_df = pd.DataFrame([base, adv]).set_index("model")
    metrics_path = cfg.get("output", {}).get("metrics_path", "artifacts/metrics_summary.csv")
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path)

    drivers_path = cfg.get("output", {}).get("drivers_path", "artifacts/top_drivers.csv")
    (coefs.abs().sort_values(ascending=False).head(20).to_frame("abs_coef").to_csv(drivers_path))

    # ── 6. Serialize model artifact ─────────────────────────
    model_path = cfg.get("model", {}).get("artifact_path", "artifacts/model.pkl")
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": hgb,
        "feature_columns": feat_cols,
        "top_k_pct": top_k,
        "training_prevalence": float(y_train.mean()),
        "validation_metrics": adv,
    }
    with open(model_path, "wb") as fh:
        pickle.dump(artifact, fh)
    logger.info("Saved model → %s", model_path)

    # ── 7. Baseline statistics for drift detection ──────────
    stats = compute_baseline_statistics(X_train, feat_cols)
    stats_path = cfg.get("drift", {}).get(
        "baseline_stats_path",
        "artifacts/baseline_statistics.json",
    )
    Path(stats_path).parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w") as fh:
        json.dump(stats, fh, indent=2)
    logger.info("Saved baseline statistics → %s", stats_path)

    # ── 8. Schema ───────────────────────────────────────────
    schema = generate_schema(X, feat_cols)
    schema_path = cfg.get("schema", {}).get("path", "artifacts/schema.json")
    Path(schema_path).parent.mkdir(parents=True, exist_ok=True)
    with open(schema_path, "w") as fh:
        json.dump(schema, fh, indent=2)
    logger.info("Saved schema → %s", schema_path)

    # ── 9. Summary ──────────────────────────────────────────
    print()
    print("=" * 64)
    print("  TRAINING COMPLETE")
    print("=" * 64)
    print(metrics_df.to_string())
    print("-" * 64)
    print(f"  Top-K capacity          : {top_k:.0%}")
    print(f"  Training prevalence     : {y_train.mean():.3f}")
    print(f"  Validation prevalence   : {y_valid.mean():.3f}")
    print(f"  Features used           : {len(feat_cols)}")
    print(f"  Model artifact          : {model_path}")
    print(f"  Baseline stats          : {stats_path}")
    print(f"  Schema                  : {schema_path}")
    print("=" * 64)

    return artifact


# ────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
    )

    ap = argparse.ArgumentParser(description="Train discontinuation risk model.")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    train(config_path=args.config)
