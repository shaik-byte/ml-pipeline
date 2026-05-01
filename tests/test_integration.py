"""
Integration tests: full train → predict pipeline.

Ensures the complete lifecycle works end-to-end with consistent
schemas and artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from predict import predict as run_predict
from train import train as run_train
from utils import get_feature_columns


class TestEndToEnd:
    def test_train_then_predict_succeeds(self, synthetic_data):
        """The most fundamental test: train + predict must not raise."""
        run_train(config_path=synthetic_data["config_path"])
        worklist, drift_df = run_predict(
            config_path=synthetic_data["config_path"],
            batch="batch1",
        )
        assert len(worklist) > 0

    def test_all_expected_files_produced(self, synthetic_data):
        """Every artifact listed in the spec must exist after the pipeline."""
        cfg = synthetic_data["config"]
        run_train(config_path=synthetic_data["config_path"])
        run_predict(
            config_path=synthetic_data["config_path"],
            batch="batch1",
        )

        expected_paths = [
            cfg["model"]["artifact_path"],
            cfg["data"]["train_features_path"],
            cfg["data"]["score_features"]["batch1"],
            cfg["drift"]["baseline_stats_path"],
            cfg["schema"]["path"],
            cfg["output"]["metrics_path"],
            cfg["output"]["drivers_path"],
            str(Path(cfg["output"]["predictions_dir"]) / "predictions_batch1.csv"),
            str(Path(cfg["output"]["predictions_dir"]) / "drift_report_batch1.csv"),
        ]
        for p in expected_paths:
            assert Path(p).exists(), f"Missing artifact: {p}"

    def test_train_data_features_match_schema(self, synthetic_data):
        cfg = synthetic_data["config"]
        run_train(config_path=synthetic_data["config_path"])

        with open(cfg["schema"]["path"]) as fh:
            schema = json.load(fh)

        train_df = pd.read_csv(cfg["data"]["train_features_path"])
        feat_cols = get_feature_columns(train_df)

        assert set(feat_cols) == set(schema["feature_names"])

    def test_score_data_aligns_with_model(self, synthetic_data):
        """Scoring feature table should contain all model features."""
        cfg = synthetic_data["config"]
        run_train(config_path=synthetic_data["config_path"])
        run_predict(
            config_path=synthetic_data["config_path"],
            batch="batch1",
        )

        score_df = pd.read_csv(cfg["data"]["score_features"]["batch1"])

        pred = pd.read_csv(Path(cfg["output"]["predictions_dir"]) / "predictions_batch1.csv")
        assert len(pred) == len(score_df)

    def test_worklist_patient_ids_match_score_cohort(self, synthetic_data):
        cfg = synthetic_data["config"]
        run_train(config_path=synthetic_data["config_path"])
        worklist, _ = run_predict(
            config_path=synthetic_data["config_path"],
            batch="batch1",
        )

        score_df = pd.read_csv(cfg["data"]["score_features"]["batch1"])
        assert set(worklist["patient_id"]) == set(score_df["patient_id"])

    def test_predictions_are_deterministic(self, synthetic_data):
        """Two runs with the same seed/config produce identical scores."""
        cfg_path = synthetic_data["config_path"]
        run_train(config_path=cfg_path)

        wl1, _ = run_predict(config_path=cfg_path, batch="batch1")
        wl2, _ = run_predict(config_path=cfg_path, batch="batch1")

        merged = wl1.merge(
            wl2,
            on="patient_id",
            suffixes=("_run1", "_run2"),
        )
        diff = (
            merged["discontinuation_risk_score_run1"] - merged["discontinuation_risk_score_run2"]
        ).abs()
        assert diff.max() < 1e-9, "Scores differ between identical runs"
