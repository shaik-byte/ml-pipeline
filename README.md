# ML Engineer Case Study — Discontinuation Risk Pipeline

## Overview

You are working with an existing pipeline that predicts patient discontinuation risk — the likelihood that a patient stops their treatment within 60 days of a prediction anchor point. A field team uses the resulting ranked worklist to intervene with at-risk patients.

The pipeline works end-to-end. Your task is to productionize it.

---

## What you are given

### Code

| File | Description |
|---|---|
| `train.py` | Reads the training feature table, trains the model, writes artifacts. |
| `predict.py` | Scores a batch, runs drift detection, writes a ranked patient worklist. |
| `utils.py` | Shared helpers used by both pipeline steps. |
| `config.yaml` | All configurable settings — paths, model params, thresholds. |
| `check.py` | Runs lint, format checks, and tests. Usage: `python check.py`. |

### Reference data (`data/`)

| File | Description |
|---|---|
| `labels_batch1.csv` | Ground-truth labels for scoring batch 1 |
| `labels_batch2.csv` | Ground-truth labels for scoring batch 2 |
| `case_study_data_dictionary_v3.xlsx` | Feature definitions and data dictionary |

### Pre-processed artifacts (`artifacts/`)

Start here — no feature engineering step is required.

| File | Description |
|---|---|
| `train_data.csv` | Training feature table (3,000 patients, 34 features) |
| `score_data_batch1.csv` | Scoring features — batch 1 (600 patients) |
| `score_data_batch2.csv` | Scoring features — batch 2 (600 patients) |
| `model.pkl` | Trained `HistGradientBoostingClassifier` and supporting metadata |
| `baseline_statistics.json` | Per-feature reference distributions for drift detection |
| `schema.json` | Column-level schema with dtypes, roles, and nullability |

---

## Setup

**Prerequisites:** Python ≥ 3.11

```bash
git clone <repo-url>
cd <repo-directory>

pip install -r requirements.txt
pip install -e ".[dev]"
```

Confirm the artifacts are all present:

```bash
pytest tests/test_setup.py -v
```

Confirm the pipeline logic is intact:

```bash
python check.py
```

64 tests should pass.

---

## Running the pipeline

```
artifacts/train_data.csv          ──►  train.py   ──►  model.pkl + metrics
artifacts/score_data_batch{n}.csv ──►  predict.py ──►  predictions + drift report
```

**Train**

```bash
python train.py
```

Writes `model.pkl`, `baseline_statistics.json`, `schema.json`, `metrics_summary.csv`, `top_drivers.csv` to `artifacts/`.

**Score**

```bash
python predict.py --batch batch1
python predict.py --batch batch2
```

Writes `predictions_batch{n}.csv` and `drift_report_batch{n}.csv` to `artifacts/`.

Pass `--config <path>` to either script to use a different config file.

---

## Checks

```bash
python check.py          # lint + format check + tests
python check.py --fix    # apply fixes, then test
```

Or run steps individually:

```bash
ruff format --check .
ruff format .
ruff check .
ruff check --fix .

pytest tests/ -v
pytest tests/ -v --cov=. --cov-report=term-missing
pytest tests/test_train.py -v
pytest tests/test_train.py::TestMetricsAtTopK::test_perfect_ranker_gets_full_precision -v
```

Ruff config is in `pyproject.toml` (`E`, `F`, `W`, `I` rules, line length 100).

---

## Your task

Productionize this pipeline. Specifically:

1. **Workflow productionization** — Refactor into a well-structured project with clear entrypoints. Make execution parameterized and environment-aware.

2. **Data validation** — Add a validation layer that checks schema compliance, column presence, data types, null rates, categorical domains, and numeric ranges before any step runs. Validation failures should block execution.

3. **Drift detection & retraining governance** — Extend the existing drift detection. Add prediction distribution drift, schema drift, and a retraining trigger. Include safeguards (cooldown periods, consecutive-drift thresholds) and log all decisions.

4. **Observability** — Add structured logging with run metadata: timestamps, row counts, execution duration, drift scores, trigger decisions, and job outcome.

5. **Testing** — Write tests for validation, drift detection, and retraining trigger logic. Cover failure paths as well as happy paths. Don't remove existing passing tests.

6. **Containerization & CI/CD** — Write a `Dockerfile`. Set up a CI pipeline that installs dependencies, runs `check.py`, and builds the image.

7. **Deployment specification** — Provide a Kubernetes Job manifest for one pipeline step and document how you'd configure the rest.

8. **Design documentation** — Update this README with your architecture decisions, orchestration design, model lifecycle strategy, and key trade-offs.

---

## Evaluation

| Area | What we look at |
|---|---|
| ML Pipeline Engineering | Reproducibility, parameterization, clean entrypoints |
| Data Validation | Completeness of schema, type, range, and null checks |
| Drift Detection | Statistical correctness, threshold justification, baseline handling |
| Retraining Governance | Trigger logic soundness, safeguards, failure handling |
| Observability | Structured logging, run metadata, operational visibility |
| Testing | Coverage of validation, drift, trigger, and failure paths |
| Containerization & CI/CD | Working Dockerfile, functional CI pipeline |
| Deployment Specification | Kubernetes manifest correctness and practicality |
| Design Communication | Architecture reasoning, trade-off discussion |
| Code Quality | Modularity, readability, error handling, project structure |
