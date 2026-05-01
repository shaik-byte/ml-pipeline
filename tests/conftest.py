"""
Shared fixtures for the discontinuation-risk test suite.

Generates synthetic pre-processed feature tables (the kind that would be
produced by a data_preparation step) and writes them — along with a
matching config.yaml — into a temporary directory for each test function
that requests them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

# ────────────────────────────────────────────────────────────
# Categorical levels (must stay consistent between train/score)
# ────────────────────────────────────────────────────────────

_SITE_REGIONS = ["Northeast", "Southeast", "West", "Midwest"]
_PAYER_CHANNELS = ["Commercial", "Medicare", "Medicaid"]
_COST_SHARE_LEVELS = ["Low", "Medium", "High"]
_PLAN_TYPES = ["HMO", "PPO", "POS"]
_COVERAGE_SEGMENTS = ["Favorable", "Neutral", "Restrictive"]


def make_feature_table(
    n_patients: int = 200,
    seed: int = 42,
    include_labels: bool = True,
    discontinuation_rate: float = 0.25,
) -> pd.DataFrame:
    """Generate a synthetic pre-processed feature table.

    Produces one row per patient with the same schema that a real
    data_preparation step would emit: numeric features, binary flags,
    one-hot encoded categoricals, and metadata / label columns.

    Parameters
    ----------
    n_patients : int
        Number of unique patients.
    seed : int
        Random seed for reproducibility.
    include_labels : bool
        If True, include ``label`` and ``discontinued_within_60d`` columns
        (training mode).  If False, omit them (scoring mode).
    discontinuation_rate : float
        Probability of discontinuation assigned to eligible patients.
    """
    rng = np.random.RandomState(seed)
    rows: list[dict] = []

    for pid in range(1, n_patients + 1):
        patient_id = f"P{pid:04d}"
        ts = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(rng.randint(0, 90)))

        is_eligible = int(rng.random() < 0.90) if include_labels else 1
        disc_label = int(rng.random() < discontinuation_rate)

        # ── Numeric features ───────────────────────────────────────
        row: dict = {
            "patient_id": patient_id,
            "event_timestamp": ts,
            "expected_refill_due_date": ts + pd.Timedelta(days=30),
            "label_eligible": is_eligible,
            # Numeric
            "days_supply": float(rng.choice([30, 60, 90])),
            "gap_days_prev_ship": float(rng.randint(20, 50)),
            "cnt_pre_shipments": int(rng.randint(0, 6)),
            "cnt_pre_enrollments": int(rng.randint(0, 3)),
            "cnt_pre_status_changes": int(rng.randint(0, 4)),
            "days_since_prev_event": float(rng.randint(15, 45)),
            "historical_discontinuation_rate_12mo": round(rng.uniform(0.05, 0.40), 3),
            # Binary flags
            "refill_requested_flag": int(rng.random() < 0.30),
            "refill_rejected_flag": int(rng.random() < 0.10),
            "step_therapy_required_flag": int(rng.random() < 0.30),
            # One-hot: site_region
            "site_region_Midwest": 0,
            "site_region_Northeast": 0,
            "site_region_Southeast": 0,
            "site_region_West": 0,
            # One-hot: payer_channel
            "payer_channel_Commercial": 0,
            "payer_channel_Medicaid": 0,
            "payer_channel_Medicare": 0,
            # One-hot: patient_cost_share_level
            "patient_cost_share_level_High": 0,
            "patient_cost_share_level_Low": 0,
            "patient_cost_share_level_Medium": 0,
            # One-hot: plan_type_bucket
            "plan_type_bucket_HMO": 0,
            "plan_type_bucket_POS": 0,
            "plan_type_bucket_PPO": 0,
            # One-hot: coverage_posture_segment
            "coverage_posture_segment_Favorable": 0,
            "coverage_posture_segment_Neutral": 0,
            "coverage_posture_segment_Restrictive": 0,
        }

        # Set exactly one value per one-hot group
        row[f"site_region_{rng.choice(_SITE_REGIONS)}"] = 1
        row[f"payer_channel_{rng.choice(_PAYER_CHANNELS)}"] = 1
        row[f"patient_cost_share_level_{rng.choice(_COST_SHARE_LEVELS)}"] = 1
        row[f"plan_type_bucket_{rng.choice(_PLAN_TYPES)}"] = 1
        row[f"coverage_posture_segment_{rng.choice(_COVERAGE_SEGMENTS)}"] = 1

        if include_labels:
            label_val = disc_label if is_eligible else np.nan
            row["label"] = label_val
            row["discontinued_within_60d"] = label_val

        rows.append(row)

    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────


@pytest.fixture()
def synthetic_data(tmp_path):
    """Write synthetic pre-processed feature CSVs and a config.yaml into *tmp_path*.

    Returns a dict with paths and the loaded config.
    """
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()

    X_train = make_feature_table(n_patients=200, seed=42, include_labels=True)
    X_score = make_feature_table(n_patients=50, seed=99, include_labels=False)

    train_features_path = str(artifacts_dir / "train_data.csv")
    score_features_path = str(artifacts_dir / "score_data_batch1.csv")

    X_train.to_csv(train_features_path, index=False)
    X_score.to_csv(score_features_path, index=False)

    config = {
        "data": {
            "train_features_path": train_features_path,
            "score_features": {
                "batch1": score_features_path,
            },
        },
        "model": {
            "type": "HistGradientBoostingClassifier",
            "params": {
                "max_iter": 50,
                "learning_rate": 0.10,
                "min_samples_leaf": 5,
                "random_state": 42,
            },
            "artifact_path": str(artifacts_dir / "model.pkl"),
        },
        "evaluation": {
            "top_k_pct": 0.20,
            "test_size": 0.25,
            "random_seed": 42,
        },
        "drift": {
            "baseline_stats_path": str(artifacts_dir / "baseline_statistics.json"),
            "psi_threshold": 0.20,
            "binary_shift_threshold": 0.10,
        },
        "schema": {"path": str(artifacts_dir / "schema.json")},
        "output": {
            "metrics_path": str(artifacts_dir / "metrics_summary.csv"),
            "drivers_path": str(artifacts_dir / "top_drivers.csv"),
            "predictions_dir": str(artifacts_dir),
        },
    }

    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as fh:
        yaml.dump(config, fh)

    return {
        "tmp_path": tmp_path,
        "config_path": str(config_path),
        "config": config,
        "artifacts_dir": artifacts_dir,
    }


@pytest.fixture()
def trained_artifacts(synthetic_data):
    """Run ``train()`` on the synthetic data and return everything."""
    from train import train as run_train

    artifact = run_train(config_path=synthetic_data["config_path"])
    return {**synthetic_data, "artifact": artifact}
