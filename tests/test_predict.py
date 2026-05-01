"""
Tests for predict.py

Covers: PSI helper, column alignment, drift detection logic,
full predict workflow, and failure handling.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predict import _psi_numeric, align_columns, detect_drift
from predict import predict as run_predict

# ────────────────────────────────────────────────────────────
# 1. _psi_numeric
# ────────────────────────────────────────────────────────────


class TestPsiNumeric:
    def test_returns_float(self):
        result = _psi_numeric([0.5, 0.5], np.array([0.2, 0.8]), [0.0, 0.5, 1.0])
        assert isinstance(result, float)

    def test_nonnegative(self):
        result = _psi_numeric(
            [0.25, 0.25, 0.25, 0.25], np.linspace(0, 1, 100), [0.0, 0.25, 0.5, 0.75, 1.0]
        )
        assert result >= 0.0

    def test_identical_distribution_gives_near_zero(self):
        # Uniform reference; uniform actual → PSI should be small
        bin_edges = list(np.linspace(0, 1, 11))
        proportions = [0.1] * 10
        actual = np.linspace(0.01, 0.99, 500)
        psi = _psi_numeric(proportions, actual, bin_edges)
        assert psi < 0.05

    def test_fully_shifted_distribution_gives_large_psi(self):
        # Reference: all mass in first bin; actual: all mass in last bin
        bin_edges = [0.0, 0.5, 1.0]
        proportions = [0.99, 0.01]
        actual = np.full(100, 0.9)
        psi = _psi_numeric(proportions, actual, bin_edges)
        assert psi > 0.20  # above the standard alarm threshold


# ────────────────────────────────────────────────────────────
# 2. align_columns
# ────────────────────────────────────────────────────────────


class TestAlignColumns:
    def test_missing_feature_filled_with_zero(self):
        X = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        result = align_columns(X, ["a", "b", "c"])
        assert "c" in result.columns
        assert (result["c"] == 0).all()

    def test_extra_feature_column_does_not_block(self):
        # align_columns logs extra columns but does not remove them —
        # the model selects only training columns at predict time.
        X = pd.DataFrame({"a": [1], "b": [2], "extra_feat": [99]})
        result = align_columns(X, ["a", "b"])
        assert "a" in result.columns
        assert "b" in result.columns

    def test_patient_id_always_preserved(self):
        X = pd.DataFrame({"patient_id": ["P001"], "a": [1], "new_dummy": [9]})
        result = align_columns(X, ["a"])
        assert "patient_id" in result.columns

    def test_no_op_when_columns_already_match(self):
        X = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        result = align_columns(X.copy(), ["a", "b"])
        pd.testing.assert_frame_equal(result[["a", "b"]], X[["a", "b"]])

    def test_multiple_missing_columns(self):
        X = pd.DataFrame({"a": [1]})
        result = align_columns(X, ["a", "x", "y", "z"])
        for col in ("x", "y", "z"):
            assert col in result.columns
            assert result[col].iloc[0] == 0


# ────────────────────────────────────────────────────────────
# 3. detect_drift
# ────────────────────────────────────────────────────────────


@pytest.fixture()
def simple_baseline():
    """Minimal baseline with one numeric and one binary feature."""
    return {
        "num_feat": {
            "type": "numeric",
            "mean": 0.5,
            "hist_bin_edges": [0.0, 0.5, 1.0],
            "hist_proportions": [0.5, 0.5],
            "count": 200,
            "null_rate": 0.0,
        },
        "bin_feat": {
            "type": "binary",
            "proportion_1": 0.30,
            "count": 200,
            "null_rate": 0.0,
        },
    }


class TestDetectDrift:
    def test_returns_dataframe_with_required_columns(self, simple_baseline):
        X = pd.DataFrame(
            {
                "num_feat": np.random.uniform(0, 1, 100),
                "bin_feat": np.random.binomial(1, 0.3, 100),
            }
        )
        df = detect_drift(X, ["num_feat", "bin_feat"], simple_baseline)
        for col in ("feature", "type", "drift_flag"):
            assert col in df.columns

    def test_large_binary_shift_triggers_flag(self, simple_baseline):
        # Baseline proportion_1 = 0.30; score proportion_1 = 1.0 → shift = 0.70
        X = pd.DataFrame(
            {
                "num_feat": np.random.uniform(0, 1, 200),
                "bin_feat": np.ones(200),
            }
        )
        df = detect_drift(X, ["bin_feat"], simple_baseline, binary_shift_threshold=0.10)
        row = df[df["feature"] == "bin_feat"]
        assert len(row) == 1
        assert bool(row["drift_flag"].iloc[0]) is True

    def test_matched_binary_distribution_does_not_flag(self, simple_baseline):
        rng = np.random.RandomState(7)
        X = pd.DataFrame(
            {
                "num_feat": rng.uniform(0, 1, 500),
                "bin_feat": rng.binomial(1, 0.30, 500),
            }
        )
        df = detect_drift(X, ["bin_feat"], simple_baseline, binary_shift_threshold=0.10)
        row = df[df["feature"] == "bin_feat"]
        assert not bool(row["drift_flag"].iloc[0])

    def test_feature_absent_from_baseline_is_skipped(self, simple_baseline):
        X = pd.DataFrame({"unknown_col": [1, 2, 3]})
        df = detect_drift(X, ["unknown_col"], simple_baseline)
        assert len(df) == 0

    def test_feature_absent_from_score_data_is_skipped(self, simple_baseline):
        X = pd.DataFrame({"num_feat": [0.5]})  # bin_feat missing
        df = detect_drift(X, ["num_feat", "bin_feat"], simple_baseline)
        assert "bin_feat" not in df["feature"].values

    def test_empty_score_column_is_skipped(self, simple_baseline):
        X = pd.DataFrame({"num_feat": [np.nan], "bin_feat": [1]})
        df = detect_drift(X, ["num_feat"], simple_baseline)
        # num_feat has no non-null values → skipped
        assert len(df) == 0 or not df[df["feature"] == "num_feat"]["drift_flag"].any()


# ────────────────────────────────────────────────────────────
# 4. predict() workflow
# ────────────────────────────────────────────────────────────


class TestPredictWorkflow:
    def test_returns_tuple_of_dataframes(self, trained_artifacts):
        worklist, drift_df = run_predict(
            config_path=trained_artifacts["config_path"],
            batch="batch1",
        )
        assert isinstance(worklist, pd.DataFrame)
        assert isinstance(drift_df, pd.DataFrame)

    def test_worklist_has_required_columns(self, trained_artifacts):
        worklist, _ = run_predict(
            config_path=trained_artifacts["config_path"],
            batch="batch1",
        )
        for col in ("patient_id", "discontinuation_risk_score", "risk_bucket", "rank"):
            assert col in worklist.columns

    def test_scores_are_valid_probabilities(self, trained_artifacts):
        worklist, _ = run_predict(
            config_path=trained_artifacts["config_path"],
            batch="batch1",
        )
        s = worklist["discontinuation_risk_score"]
        assert (s >= 0.0).all() and (s <= 1.0).all()

    def test_risk_bucket_only_valid_values(self, trained_artifacts):
        worklist, _ = run_predict(
            config_path=trained_artifacts["config_path"],
            batch="batch1",
        )
        assert set(worklist["risk_bucket"].unique()).issubset({"High", "Medium/Low"})

    def test_rank_is_dense_from_one(self, trained_artifacts):
        worklist, _ = run_predict(
            config_path=trained_artifacts["config_path"],
            batch="batch1",
        )
        assert worklist["rank"].min() == 1
        assert worklist["rank"].max() == len(worklist)
        assert worklist["rank"].nunique() == len(worklist)

    def test_one_row_per_patient(self, trained_artifacts):
        worklist, _ = run_predict(
            config_path=trained_artifacts["config_path"],
            batch="batch1",
        )
        assert worklist["patient_id"].is_unique

    def test_predictions_csv_is_written(self, trained_artifacts):
        cfg = trained_artifacts["config"]
        run_predict(config_path=trained_artifacts["config_path"], batch="batch1")
        pred_path = Path(cfg["output"]["predictions_dir"]) / "predictions_batch1.csv"
        assert pred_path.exists()
        df = pd.read_csv(pred_path)
        assert len(df) > 0

    def test_drift_report_csv_is_written(self, trained_artifacts):
        cfg = trained_artifacts["config"]
        run_predict(config_path=trained_artifacts["config_path"], batch="batch1")
        drift_path = Path(cfg["output"]["predictions_dir"]) / "drift_report_batch1.csv"
        assert drift_path.exists()

    def test_invalid_batch_name_raises_value_error(self, trained_artifacts):
        with pytest.raises(ValueError, match="batch"):
            run_predict(
                config_path=trained_artifacts["config_path"],
                batch="nonexistent_batch",
            )

    def test_scores_sorted_by_rank(self, trained_artifacts):
        worklist, _ = run_predict(
            config_path=trained_artifacts["config_path"],
            batch="batch1",
        )
        # Rank 1 should have the highest score
        top_score = worklist.loc[worklist["rank"] == 1, "discontinuation_risk_score"].iloc[0]
        all_scores = worklist["discontinuation_risk_score"]
        assert top_score == all_scores.max()
