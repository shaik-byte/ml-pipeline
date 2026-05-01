"""
Smoke tests: verify the starter kit is complete before you begin.

Run this first:

    pytest tests/test_setup.py -v

All tests here must pass, confirming that pre-processed feature tables,
model artifacts, and config shipped with the case study are present and
loadable. The remaining test modules use synthetic data and do not depend
on these files, but the real pipeline does.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

REQUIRED_ARTIFACT_FILES = [
    "artifacts/model.pkl",
    "artifacts/baseline_statistics.json",
    "artifacts/schema.json",
    "artifacts/train_data.csv",
    "artifacts/score_data_batch1.csv",
    "artifacts/score_data_batch2.csv",
]


@pytest.mark.parametrize("rel_path", REQUIRED_ARTIFACT_FILES)
def test_artifact_file_exists(rel_path):
    p = ROOT / rel_path
    assert p.exists(), f"Missing required artifact: {rel_path}\nExpected at: {p.resolve()}"


def test_model_pkl_is_loadable_and_has_required_keys():
    p = ROOT / "artifacts/model.pkl"
    with open(p, "rb") as fh:
        artifact = pickle.load(fh)
    for key in ("model", "feature_columns", "top_k_pct", "training_prevalence"):
        assert key in artifact, f"model.pkl missing key: '{key}'"


def test_model_has_predict_proba():
    p = ROOT / "artifacts/model.pkl"
    with open(p, "rb") as fh:
        artifact = pickle.load(fh)
    assert hasattr(artifact["model"], "predict_proba"), (
        "Serialized model does not have predict_proba"
    )


def test_baseline_statistics_is_valid_and_nonempty():
    p = ROOT / "artifacts/baseline_statistics.json"
    with open(p) as fh:
        stats = json.load(fh)
    assert len(stats) > 0, "baseline_statistics.json is empty"
    # Each entry should have at least a 'type' key
    for col, entry in stats.items():
        assert "type" in entry, f"Entry for '{col}' missing 'type' field"


def test_schema_is_valid_and_has_required_keys():
    p = ROOT / "artifacts/schema.json"
    with open(p) as fh:
        schema = json.load(fh)
    for key in ("columns", "n_features", "feature_names"):
        assert key in schema, f"schema.json missing key: '{key}'"
    assert schema["n_features"] > 0
    assert len(schema["feature_names"]) == schema["n_features"]


def test_schema_and_model_feature_columns_agree():
    schema_path = ROOT / "artifacts/schema.json"
    model_path = ROOT / "artifacts/model.pkl"

    with open(schema_path) as fh:
        schema = json.load(fh)
    with open(model_path, "rb") as fh:
        artifact = pickle.load(fh)

    schema_features = set(schema["feature_names"])
    model_features = set(artifact["feature_columns"])
    assert schema_features == model_features, (
        f"Schema and model.pkl disagree on feature columns.\n"
        f"In schema only: {schema_features - model_features}\n"
        f"In model only:  {model_features - schema_features}"
    )


def test_config_yaml_exists():
    p = ROOT / "config.yaml"
    assert p.exists(), (
        "config.yaml not found. Copy config_template.yaml to config.yaml before running the pipeline:\n"
        "    cp config_template.yaml config.yaml"
    )
