"""
Tests for train.py

Covers: metrics helper, full training workflow, artifact integrity,
and serialized model structure.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train import metrics_at_top_k
from train import train as run_train

# ────────────────────────────────────────────────────────────
# 1. metrics_at_top_k unit tests
# ────────────────────────────────────────────────────────────


class TestMetricsAtTopK:
    def test_perfect_ranker_gets_full_precision(self):
        y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        y_score = np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        m = metrics_at_top_k(y_true, y_score, k_pct=0.20)
        assert m["precision_at_top_k"] == pytest.approx(1.0, abs=0.01)

    def test_recall_correct_when_k_smaller_than_pos(self):
        # 3 positives, top-20% = 2 slots → recall = 2/3
        y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        y_score = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        m = metrics_at_top_k(y_true, y_score, k_pct=0.20)
        assert m["recall_at_top_k"] == pytest.approx(2.0 / 3.0, abs=0.01)

    def test_all_positives_captured_when_k_large_enough(self):
        y_true = np.array([1, 1, 0, 0])
        y_score = np.array([0.9, 0.8, 0.2, 0.1])
        m = metrics_at_top_k(y_true, y_score, k_pct=0.50)
        assert m["recall_at_top_k"] == pytest.approx(1.0, abs=0.01)

    def test_lift_above_one_for_useful_model(self):
        y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        y_score = np.array([0.95, 0.90, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        m = metrics_at_top_k(y_true, y_score, k_pct=0.20)
        assert m["lift_at_top_k"] > 1.0

    def test_random_scores_give_lift_near_one(self):
        rng = np.random.RandomState(42)
        n = 10_000
        y_true = rng.binomial(1, 0.20, size=n)
        y_score = rng.uniform(0, 1, size=n)
        m = metrics_at_top_k(y_true, y_score, k_pct=0.50)
        assert 0.80 < m["lift_at_top_k"] < 1.20

    def test_returns_expected_keys(self):
        m = metrics_at_top_k(
            np.array([0, 1, 0, 1]),
            np.array([0.1, 0.9, 0.3, 0.8]),
            k_pct=0.50,
        )
        assert set(m.keys()) == {
            "recall_at_top_k",
            "precision_at_top_k",
            "lift_at_top_k",
        }


# ────────────────────────────────────────────────────────────
# 2. Full training workflow
# ────────────────────────────────────────────────────────────


class TestTrainWorkflow:
    def test_returns_artifact_dict(self, synthetic_data):
        artifact = run_train(config_path=synthetic_data["config_path"])
        assert isinstance(artifact, dict)

    def test_artifact_has_required_keys(self, synthetic_data):
        artifact = run_train(config_path=synthetic_data["config_path"])
        for key in (
            "model",
            "feature_columns",
            "top_k_pct",
            "training_prevalence",
            "validation_metrics",
        ):
            assert key in artifact, f"Missing key '{key}' in artifact"

    def test_feature_columns_nonempty(self, synthetic_data):
        artifact = run_train(config_path=synthetic_data["config_path"])
        assert len(artifact["feature_columns"]) >= 5

    def test_model_has_predict_proba(self, synthetic_data):
        artifact = run_train(config_path=synthetic_data["config_path"])
        assert hasattr(artifact["model"], "predict_proba")

    def test_validation_metrics_include_auroc(self, synthetic_data):
        artifact = run_train(config_path=synthetic_data["config_path"])
        vm = artifact["validation_metrics"]
        assert "auroc" in vm
        assert 0.0 <= vm["auroc"] <= 1.0

    def test_training_prevalence_in_reasonable_range(self, synthetic_data):
        artifact = run_train(config_path=synthetic_data["config_path"])
        p = artifact["training_prevalence"]
        # Synthetic data has ~25% discontinuation
        assert 0.05 < p < 0.50


# ────────────────────────────────────────────────────────────
# 3. Saved artifacts on disk
# ────────────────────────────────────────────────────────────


class TestSavedArtifacts:
    @pytest.fixture()
    def _train_once(self, synthetic_data):
        run_train(config_path=synthetic_data["config_path"])
        return synthetic_data

    def test_model_pkl_created(self, _train_once):
        p = Path(_train_once["config"]["model"]["artifact_path"])
        assert p.exists(), f"model.pkl not found at {p}"

    def test_model_pkl_loadable(self, _train_once):
        p = Path(_train_once["config"]["model"]["artifact_path"])
        with open(p, "rb") as fh:
            obj = pickle.load(fh)
        assert "model" in obj
        assert "feature_columns" in obj

    def test_train_data_csv_created(self, _train_once):
        p = Path(_train_once["config"]["data"]["train_features_path"])
        assert p.exists()
        df = pd.read_csv(p)
        assert len(df) > 0

    def test_metrics_csv_created_with_both_models(self, _train_once):
        p = Path(_train_once["config"]["output"]["metrics_path"])
        assert p.exists()
        df = pd.read_csv(p, index_col=0)
        assert "baseline_logit" in df.index
        assert "advanced_hgb" in df.index
        for col in ("recall_at_top_k", "precision_at_top_k", "lift_at_top_k", "auroc"):
            assert col in df.columns

    def test_drivers_csv_created(self, _train_once):
        p = Path(_train_once["config"]["output"]["drivers_path"])
        assert p.exists()
        df = pd.read_csv(p, index_col=0)
        assert len(df) > 0
        assert "abs_coef" in df.columns

    def test_schema_json_created_and_valid(self, _train_once):
        p = Path(_train_once["config"]["schema"]["path"])
        assert p.exists()
        with open(p) as fh:
            schema = json.load(fh)
        assert "columns" in schema
        assert "feature_names" in schema

    def test_baseline_statistics_json_created_and_valid(self, _train_once):
        p = Path(_train_once["config"]["drift"]["baseline_stats_path"])
        assert p.exists()
        with open(p) as fh:
            stats = json.load(fh)
        assert len(stats) > 0

    def test_schema_features_match_model_features(self, _train_once):
        schema_path = Path(_train_once["config"]["schema"]["path"])
        model_path = Path(_train_once["config"]["model"]["artifact_path"])

        with open(schema_path) as fh:
            schema = json.load(fh)
        with open(model_path, "rb") as fh:
            artifact = pickle.load(fh)

        assert set(schema["feature_names"]) == set(artifact["feature_columns"])

    def test_baseline_stats_cover_all_model_features(self, _train_once):
        stats_path = Path(_train_once["config"]["drift"]["baseline_stats_path"])
        model_path = Path(_train_once["config"]["model"]["artifact_path"])

        with open(stats_path) as fh:
            stats = json.load(fh)
        with open(model_path, "rb") as fh:
            artifact = pickle.load(fh)

        assert set(stats.keys()) == set(artifact["feature_columns"])
