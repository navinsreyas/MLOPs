# Smart Grid Reliability MLOps Pipeline

[![CI](https://github.com/navinsreyas/MLOPs/actions/workflows/ci.yml/badge.svg)](https://github.com/navinsreyas/MLOPs/actions/workflows/ci.yml)

**Portfolio Project: Applied Systems Thinking with Automated Drift Detection & Self-Healing**

## Overview

This is an end-to-end MLOps pipeline demonstrating:
- **Concept Drift Detection**: Identifying COVID-19's impact on energy demand patterns
- **Transfer Learning**: Adapting the base model to new distributions without catastrophic forgetting
- **Self-Healing**: Automated retraining triggered by drift detection
- **Model Serving**: FastAPI REST API for real-time demand forecasting
- **Experiment Tracking**: MLflow with a local file store and parent-child run tagging (no model
  registry or rollback yet — see Next Steps)

## Systems Thinking Highlights

1. **Cyclic Encoding**: Month encoded as sin/cos to prevent Dec-Jan discontinuity
2. **Time-Based Splits**: No shuffling to simulate production deployment
3. **Forward-Fill Imputation**: Preserves temporal causality (past → future)
4. **Transfer Learning**: Leverages 5 years of pre-COVID learnings
5. **Multi-Level Drift Severity**: GREEN/YELLOW/RED to prevent false alarms

---

## Project Structure

```
Mlops/
├── data/
│   ├── raw/
│   │   └── complete_dataset.csv         # Raw Victorian AEMO energy data (2015-2020)
│   ├── reference/
│   │   └── train_base.csv               # Generated: 2015-2019 reference data (1,826 rows)
│   └── current/
│       └── production_stream.csv        # Generated: 2020 current-period data (280 rows)
├── models/
│   ├── base_model.json                  # Generated: pre-COVID base model (13 features)
│   ├── child_model.json                 # Generated: warm-started challenger (when promoted)
│   ├── production_model.json            # Generated: deployed model (base or child)
│   ├── model_metadata.json              # Generated: base model versioning info
│   └── production_metadata.json         # Generated: deployment decision record
├── reports/
│   ├── drift_report_<timestamp>.html    # Generated: interactive drift report
│   ├── drift_report_<timestamp>.json    # Generated: machine-readable drift report
│   ├── feature_importance.png           # Generated: feature importance plot
│   ├── predictions_vs_actual.png        # Generated: prediction diagnostic plot
│   └── parent_vs_child_comparison.png   # Generated: model comparison chart
├── logs/
│   ├── pipeline.log                     # Generated: all pipeline logs
│   └── predictions.log                  # Generated: API prediction logs
├── src/
│   ├── paths.py                         # Canonical repository-root path resolution
│   ├── features.py                      # Canonical leakage-free feature contract (13 features)
│   ├── pipeline/
│   │   ├── 1_process_data.py            # Data processing & splitting
│   │   ├── 2_train_base.py              # Base model training with MLflow
│   │   ├── 3_detect_drift.py            # Drift detection with Evidently
│   │   └── 4_retrain.py                 # Self-healing retraining
│   └── api/
│       └── app.py                       # FastAPI serving application
├── drift_status.json                    # Generated: drift alert status
├── mlruns/                              # Generated: MLflow tracking data (regenerated locally)
└── README.md                            # This file
```

---

## Dataset Provenance

The raw dataset (`data/raw/complete_dataset.csv`) is Victorian electricity demand and market
data (AEMO/data.vic.gov.au origin): 2,106 daily rows, 2015-01-01 through 2020-10-06.

- SHA-256 of `data/raw/complete_dataset.csv`: `6DF62E45D66C44EFF2DD6BE180EE7F5061581912F885C9F386100EDBAE5F66BA`
- Verify locally:
  ```bash
  python -c "import hashlib; print(hashlib.sha256(open('data/raw/complete_dataset.csv','rb').read()).hexdigest())"
  ```

Two source columns, `demand_pos_RRP` and `demand_neg_RRP`, are analytical decompositions
that sum to the target `demand` for every row. They are retained in raw/processed data for
auditability but are never used as model, drift, or serving inputs. Removing them reduced the
model feature contract from 15 to 13; see the
[Phase 2 critical repair](documents/PHASE2_CRITICAL_REPAIR.md#leakage-analysis-and-corrected-feature-contract)
for the full leakage analysis and corrected feature list.

---

## Installation & Setup

### Prerequisites

Create and activate the `mlops_env` conda environment (Python 3.11, matching the version this
project's pinned `requirements.txt` was verified against), then install the pinned dependencies:

```bash
conda create -n mlops_env python=3.11 -y
conda activate mlops_env
pip install -r requirements.txt
```

For running the test suite, also install the dev dependencies (adds `pytest`/`pytest-cov` on top
of `requirements.txt`):

```bash
pip install -r requirements-dev.txt
```

### Verify Dependencies

`requirements.txt` pins every package to the exact version verified in a fresh virtual
environment (2026-07-25): pandas, numpy, xgboost, scikit-learn, mlflow, evidently, fastapi,
uvicorn, pydantic, matplotlib, seaborn, python-multipart. `evidently` is pinned to `0.7.21`
specifically because `src/pipeline/3_detect_drift.py` imports from the `evidently.legacy`
namespace, which does not exist at earlier versions — installing unpinned or at an older floor
can break Stage 3 with an `ImportError`. A fresh venv + `pip install -r requirements.txt -r
requirements-dev.txt` + `pytest` was re-verified to collect and pass all 21 tests.

### Running Tests

`pytest` is **not** in `requirements.txt` — it lives in `requirements-dev.txt` (a runtime install
alone will not let you run the suite). Install the dev dependencies, then run pytest:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

---

## Execution Guide

### Phase 1: Data Processing

**Script**: [src/pipeline/1_process_data.py](src/pipeline/1_process_data.py)

**Purpose**: Split raw data into reference (2015-2019) and current (2020) datasets.

Run as a module, not by file path — `python src/pipeline/1_process_data.py` fails with
`ModuleNotFoundError: No module named 'src'` because running a script by direct file path does
not put the repository root on `sys.path`, so the script's own `from src.features import ...`
cannot resolve. `python -m` runs it with the current directory on `sys.path` instead, which works
(verified, exit 0):

```bash
python -m src.pipeline.1_process_data
```

(Equivalently, `python run_pipeline.py` runs all four stages in order using this same `-m` form
internally.)

**Expected Output**:
```
[1/5] Loading raw data...
[2/5] Cleaning data...
[3/5] Splitting data by time...
[4/5] Validating data splits...
[5/5] Saving processed datasets...

DATA PROCESSING COMPLETED SUCCESSFULLY

Output files:
  • data\reference\train_base.csv (1826 rows)
  • data\current\production_stream.csv (280 rows)
  • data\metadata.json
```

**Verification**:
- `data/reference/train_base.csv` should have ~1,826 rows (2015-2019)
- `data/current/production_stream.csv` should have ~280 rows (2020)

---

### Phase 2: Base Model Training

**Script**: [src/pipeline/2_train_base.py](src/pipeline/2_train_base.py)

**Purpose**: Train XGBoost model on pre-COVID data (13 leakage-free features) with MLflow tracking.

Run as a module (see Phase 1 above for why — verified, exit 0):

```bash
python -m src.pipeline.2_train_base
```

**Expected Output**:
```
[1/6] Loading and splitting data...
[2/6] Training XGBoost model...
[3/6] Evaluating on training set...
[4/6] Evaluating on validation set...
[5/6] Generating visualizations...
[6/6] Saving model and logging to MLflow...

BASE MODEL TRAINING COMPLETED SUCCESSFULLY

Model Performance Summary (leakage-free, 13 features, best_iteration 172):
  Training MAE:   1,969.11
  Validation MAE: 4,603.01
  Validation R²:  0.6926

Model saved to: models\base_model.json

To view MLflow UI, run: MLFLOW_ALLOW_FILE_STORE=true mlflow ui
```

**Verification**:
- `models/base_model.json` exists
- Validation MAE should be < 15,000 (actual: 4,603.01)
- Feature importance plot: `reports/feature_importance.png`

**View MLflow Dashboard**:

Plain `mlflow ui` fails against the pinned `mlflow==3.14.0` with a "filesystem tracking backend
... is in maintenance mode" error, because the local `mlruns/` file store now requires an explicit
opt-out (or a database backend) to serve. Verified working (reaches "Uvicorn running on
http://127.0.0.1:...", exit via Ctrl+C):

```bash
MLFLOW_ALLOW_FILE_STORE=true mlflow ui
```

Then open [http://localhost:5000](http://localhost:5000) in your browser. (The long-term fix is a
database backend, e.g. `mlflow ui --backend-store-uri sqlite:///mlflow.db` — not set up in this
repository.)

---

### Phase 3: Drift Detection

**Script**: [src/pipeline/3_detect_drift.py](src/pipeline/3_detect_drift.py)

**Purpose**: Detect distribution shift between pre-COVID and COVID periods across the 13
model-input features (target `demand` drift is evaluated separately).

Run as a module (see Phase 1 above for why — verified, exit 0):

```bash
python -m src.pipeline.3_detect_drift
```

**Expected Output**:
```
[1/4] Loading and preparing data...
[2/4] Generating drift report...
[3/4] Analyzing drift metrics...
[4/4] Saving drift reports...

DRIFT DETECTION COMPLETED SUCCESSFULLY

Summary:
  Severity: RED
  Drifted Features: 11 of 13 (84.6%)
  Target Drift: True
  Retraining Required: True

Reports saved to: reports
Status file: drift_status.json

⚠️  RED ALERT: Immediate retraining recommended!
```

**Verification**:
- `drift_status.json` shows `retrain_required: true`, `n_drifted_features: 11`, `target_drift: true`
- Open `reports/drift_report_20260720_004220.html` in browser for interactive visualization
- Expected: RED alert (COVID significantly shifted demand patterns)

---

### Phase 4: Self-Healing Retraining

**Script**: [src/pipeline/4_retrain.py](src/pipeline/4_retrain.py)

**Purpose**: Fine-tune base model on Q1 2020 data via warm-start transfer learning.

Run as a module (see Phase 1 above for why — verified, exit 0):

```bash
python -m src.pipeline.4_retrain
```

**Expected Output**:
```
[1/8] Checking drift status...
[2/8] Loading base (parent) model...
[3/8] Loading and splitting 2020 data...
[4/8] Fine-tuning model on Q1 2020 data...
[5/8] Evaluating parent model on hold-out set...
[6/8] Evaluating child model on hold-out set...
[7/8] Comparing models and making deployment decision...
[8/8] Deploying model and logging to MLflow...

MODEL COMPARISON (May-Oct 2020 hold-out, 159 rows)
Parent Model MAE: 5,789.13
Child Model MAE:  4,006.91
Improvement:      30.79%

✓ DECISION: Deploy CHILD model (improvement: 30.79%)

RETRAINING PIPELINE COMPLETED SUCCESSFULLY

Deployment Summary:
  Selected Model: CHILD (v2.0_covid_adapted)
  Improvement: 30.79%
  Production Model: models\production_model.json
```

**Verification**:
- `models/production_model.json` and `models/production_metadata.json` exist
- `models/production_metadata.json` → `"deployed_model": "child"`, `"model_version": "v2.0_covid_adapted"`
- Actual result: 30.79% MAE improvement on the untouched May-Oct 2020 hold-out (`>= 5.0%` promotion gate)
- Check MLflow UI for parent-child run linking

---

### Phase 5: Model Serving API

**Script**: [src/api/app.py](src/api/app.py)

**Purpose**: Serve model via FastAPI REST API.

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

**Expected Output**:
```
INFO:     Loading production model from models\production_model.json
INFO:     Model loaded successfully: v2.0_covid_adapted
INFO:     ✓ Application startup complete
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

**Access API Documentation**:
- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- ReDoc: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## API Testing

### Health Check

```bash
curl http://localhost:8000/health
```

**Expected Response**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "v2.0_covid_adapted",
  "uptime_seconds": 123.45,
  "timestamp": "2026-01-28T12:34:56.789Z"
}
```

### Make a Prediction

All six market/weather fields below are **required** — the API never invents defaults for
prediction-time inputs (see `src/api/app.py`).

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "date": "2020-05-15",
    "min_temperature": 12.0,
    "max_temperature": 22.0,
    "solar_exposure": 15.0,
    "rainfall": 0.0,
    "school_day": "Y",
    "holiday": "N",
    "RRP": 45.0,
    "RRP_positive": 45.0,
    "RRP_negative": 0.0,
    "frac_at_neg_RRP": 0.0
  }'
```

**Actual response** (reproduced locally against the committed `models/production_model.json`
via `fastapi.testclient.TestClient`, 2026-07-25):
```json
{
  "predicted_demand": 118289.23,
  "model_version": "v2.0_covid_adapted",
  "timestamp": "2026-07-25T10:44:59.790885+00:00",
  "features_used": 13
}
```

### Test with Python

```python
import requests

url = "http://localhost:8000/predict"
data = {
    "date": "2020-05-15",
    "min_temperature": 12.0,
    "max_temperature": 22.0,
    "solar_exposure": 15.0,
    "rainfall": 0.0,
    "school_day": "Y",
    "holiday": "N",
    "RRP": 45.0,
    "RRP_positive": 45.0,
    "RRP_negative": 0.0,
    "frac_at_neg_RRP": 0.0
}

response = requests.post(url, json=data)
print(response.json())
```

---

## Expected Performance Metrics

Actual values are read from **`models/metrics_summary.json`**, a committed JSON artifact whose
values are copied exactly from `documents/PHASE2_CRITICAL_REPAIR.md`'s leakage-free metrics tables (base
model val MAE/R², best_iteration, parent/child hold-out MAE, improvement %, deployed model) — this
is the machine-readable source of truth for these numbers, rather than markdown prose alone.
Feature/drift counts additionally cross-check against `models/model_metadata.json`,
`models/production_metadata.json`, and `reports/drift_report_20260720_004220.json`. API latency
has not been benchmarked; it remains a target only.

| Metric | Target | Acceptance Criteria | Actual (leakage-free run) |
|--------|--------|---------------------|----------------------------|
| Base Model Val MAE | 8,000-12,000 | < 15,000 | 4,603.01 (meets) |
| Base Model Val R² | > 0.85 | > 0.70 | 0.6926 (below acceptance criteria) |
| Child Model Improvement | 10-30% | > 5% | 30.79% (meets) |
| Drift Features Count | 6-10 | > 5 (RED alert) | 11 of 13 model-input features (meets) |
| API Latency (p95) | < 100ms | < 200ms | not yet measured |

---

## SQL Analytics Layer

An additive, read-only analytics layer over the already-processed pipeline data — no pipeline,
model, or serving code is touched by any of this. Three steps, run in order:

### Step 1: Build the warehouse

```bash
python sql/build_warehouse.py
```

Generates **`sql/warehouse.duckdb`**. This is a **generated artifact, not committed to the
repo** — it's rebuilt from the committed CSVs (`data/reference/train_base.csv`,
`data/current/production_stream.csv`) every time you run this script, and is safe to re-run at
any point (it drops and recreates every table). Produces a star schema of ~2,106 rows:

- `fact_daily_demand` — `date`, `actual_demand`
- `dim_date` — `date`, `year`, `month`, `day_of_week`, `is_weekend`, `period_label`, `school_day`, `holiday`
- `dim_weather` — `date`, `min_temperature`, `max_temperature`, `solar_exposure`, `rainfall`

### Step 2: Run the analyst queries

```bash
python sql/run_queries.py
```

Runs the queries in `sql/queries.sql` (monthly demand trend, reference-vs-current comparison,
drift-period slice, weekend-vs-weekday demand) against `sql/warehouse.duckdb` and prints, for
each one, which committed artifact its numbers reconcile to.

### Step 3: Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Opens a 3-tab dashboard at the URL Streamlit prints (default
[http://localhost:8501](http://localhost:8501)), reading only from `sql/warehouse.duckdb` and the
committed `data/metadata.json` / `models/metrics_summary.json` / `drift_status.json` /
`models/production_metadata.json` — nothing hardcoded. Tabs: **Demand Overview** (monthly trend,
reference vs current period, key stats), **Forecast Accuracy** (hold-out MAE/improvement from
`models/metrics_summary.json` — there is no per-row forecast in the committed data, so this is
hold-out evaluation, not a per-row actual-vs-predicted chart), and **Drift & Governance** (drifted
feature count, target drift, severity, and the parent/child promotion decision).

**Both Step 2 and Step 3 require Step 1 to have been run first** — `sql/warehouse.duckdb` doesn't
exist until `build_warehouse.py` creates it, and since it isn't committed to the repo, this is true
on every fresh clone. Running `run_queries.py` or `streamlit run dashboard/app.py` before Step 1
fails immediately with a clear missing-database error rather than a confusing downstream traceback.

**Dev setup**: `duckdb` and `streamlit` are dev/presentation dependencies (not runtime serving
dependencies), pinned in `requirements-dev.txt`:
```bash
pip install -r requirements-dev.txt   # adds duckdb + streamlit on top of requirements.txt
```

---

## Key Features Demonstrated

### 1. Production-Grade Code
- ✅ Comprehensive logging (INFO level, file + console)
- ✅ Error handling with meaningful messages
- ✅ Type hints and Pydantic validation
- ✅ Pathlib for cross-platform paths
- ✅ Reproducible (random seeds set to 42)

### 2. Systems Thinking
- ✅ **Cyclic Encoding**: Month as sin/cos prevents discontinuity
- ✅ **Time-Based Splits**: No shuffling (prevents future leakage)
- ✅ **Forward-Fill**: Preserves temporal causality
- ✅ **Transfer Learning**: Balances stability + adaptation
- ✅ **Multi-Level Drift**: GREEN/YELLOW/RED prevents false alarms

### 3. MLOps Best Practices
- ✅ **Experiment Tracking**: MLflow with parent-child lineage
- ✅ **Drift Monitoring**: Evidently drift signals with GREEN/YELLOW/RED severity gating
- ✅ **Model Versioning**: JSON format (portable, VCS-friendly)
- ✅ **API-First Serving**: FastAPI with auto-documentation
- ✅ **Health Checks**: Load balancer integration
- ✅ **Docker Containerization**: Multi-stage
  [Dockerfile](Dockerfile), [Compose configuration](docker-compose.yml), build scripts for
  [Linux/macOS](docker-build.sh) and [Windows](docker-build.bat), and
  [.dockerignore](.dockerignore)
- ✅ **Leakage Audit Trail**: Documented
  [15 → 13 feature reduction](documents/PHASE2_CRITICAL_REPAIR.md#leakage-analysis-and-corrected-feature-contract)
  with target-derived inputs excluded from training, drift monitoring, and serving

### 4. Advanced ML Techniques
- ✅ **Transfer Learning**: Fine-tuning on 90 days vs. full retrain
- ✅ **Early Stopping**: Prevents overfitting
- ✅ **Feature Importance**: Gain-based XGBoost importance
- ✅ **Model Comparison**: Automated parent-child selection

---

## Troubleshooting

### Issue: "Model not found" error

**Solution**: Ensure you've run scripts in order (1 → 2 → 3 → 4 → 5).

### Issue: MLflow UI not loading

**Solution**: Plain `mlflow ui` fails against the pinned `mlflow==3.14.0` (file-store maintenance
mode) unless `MLFLOW_ALLOW_FILE_STORE=true` is set:
```bash
# Navigate to the repository root
cd /path/to/Mlops

# Start MLflow UI
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --host 0.0.0.0 --port 5000
```

### Issue: API returns 503 Service Unavailable

**Solution**: Check that `models/production_model.json` exists. If not, run script 4 first.

### Issue: Import errors in scripts

**Solution**: Ensure conda environment is activated:
```bash
conda activate mlops_env
```

### Issue: Drift detection shows GREEN (no drift)

**Explanation**: This is unexpected for COVID data. Check that:
- `data/reference/train_base.csv` contains 2015-2019 data
- `data/current/production_stream.csv` contains 2020 data
- Feature engineering is applied correctly

---

## Portfolio Presentation Tips

### Highlight These Points:

1. **Systems Thinking**:
   - "I used cyclic encoding to prevent the December-January discontinuity that would confuse the XGBoost model."
   - "Time-based splits simulate real production deployment—no future leakage."

2. **Transfer Learning**:
   - "Instead of retraining from scratch, I fine-tuned the base model on just 90 days of COVID data, achieving 30% improvement."
   - "Transfer learning preserves the 5 years of pre-COVID knowledge while adapting to the distribution shift."

3. **Automated MLOps**:
   - "The pipeline detects drift automatically using Evidently's statistical tests and triggers retraining only when needed."
   - "MLflow tracks the parent-child model lineage via run tags in a local file store — a model registry with governance and rollback is future work, not implemented yet."

4. **Production-Ready**:
   - "The FastAPI endpoint includes health/readiness checks for load-balancer integration, Pydantic validation for input safety, and comprehensive logging."

### Demo Flow:

1. Show drift report (HTML) highlighting COVID impact
2. Open MLflow UI showing parent-child run comparison
3. Make live API prediction via Swagger UI
4. Walk through code highlighting Systems Thinking comments

---

## Next Steps (Extensions)

Continuous integration is in place: `.github/workflows/ci.yml` runs the test suite (`python -m
pytest`) on every push/PR to `master` via GitHub Actions — see the CI badge at the top of this
file. That covers tests only; orchestration/scheduling and deployment are still future work,
listed below.

To further enhance this portfolio project:

1. **Airflow/Prefect Orchestration**: Automate the 5-script pipeline
2. **A/B Testing**: Gradual rollout of child model (10% → 100%)
3. **Prometheus Monitoring**: Track API latency, throughput, error rates
4. **Feature Store**: Centralize feature engineering logic

---

## Contact

**Author**: Navin Sreyas
**Date**: 2026-07-27
**Framework**: XGBoost, MLflow, Evidently, FastAPI

---

## License

This is a portfolio project for educational and demonstration purposes.

---

## Acknowledgments

- **Data Source**: Victorian Energy Data (Australia)
- **Libraries**: XGBoost, MLflow, Evidently, FastAPI, scikit-learn
- **Inspiration**: Real-world MLOps challenges in energy grid management
