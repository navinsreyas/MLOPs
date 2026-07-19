# Smart Grid MLOps — Personal Technical Reference
*Last updated: 2026-03-06*
*Purpose: Everything I need to remember about how and why this system was built*

---

## 1. The Big Picture (Read This First)

**What problem does this solve?**

Electricity grids need accurate demand forecasts to balance supply. My model was trained on Victorian energy data from 2015–2019 — five years of stable, pre-pandemic patterns. Then COVID-19 hit. Lockdowns changed when people were home, which factories were running, and how energy prices behaved. My model, trained on the old world, became stale overnight.

The project answers: *"How does a production ML system detect when the world has changed, and heal itself without human intervention?"*

**Why COVID-19 as the drift scenario?**

It's not arbitrary. COVID lockdowns caused measurable, documented shifts in electricity demand patterns:
- Residential demand increased (people at home)
- Commercial/industrial demand dropped
- The time-of-day and day-of-week patterns changed
- Energy prices behaved unusually (negative pricing events)

This makes it a real, defensible drift scenario — not a synthetic toy example. In an interview, I can point to documented economic evidence.

**The self-healing loop in plain English:**

```
Train on 2015-2019 → Deploy → 2020 arrives → Drift detected → Fine-tune on Q1 2020 →
Compare new model vs old → If improvement ≥ 5% → Deploy new model → Repeat
```

---

## 2. Data Engineering Decisions (`src/pipeline/1_process_data.py`)

### Decision: Forward-fill for missing temperature, not mean imputation

**What I did:**
```python
df_clean['min_temperature'] = df_clean['min_temperature'].fillna(method='ffill')
```

**Why:** Temperature changes gradually day-to-day. If today's reading is missing, yesterday's is the best proxy — it's what meteorologists do. Mean imputation would replace the gap with the annual average, which might be 18°C in a cold July week. That distorts the distribution.

**What breaks if I change it:** Mean imputation would introduce artificial "normal" values that dilute seasonal signal. The drift detector would see less variance in temperature, making COVID-era shifts harder to detect.

**Why not backfill?** Backfill uses tomorrow's temperature to fill today's gap. In production, tomorrow hasn't happened yet — backfill is future leakage. It works in retrospective analysis, not in real deployments.

### Decision: Time-based split, not random split

**What I did:**
```python
# In 1_process_data.py — line ~95
split_ts = pd.to_datetime(split_date)
reference_df = df[df['date'] <= split_ts].copy()  # 2015-2019
current_df   = df[df['date'] > split_ts].copy()   # 2020+
```

**Why:** Random splitting would let January 2020 observations leak into training while March 2019 goes to validation. The model would "see the future" during training, making validation metrics look artificially good. In production, models are always deployed forward in time — validation should simulate that.

**What breaks if I change it:** Validation R² would jump from ~0.99 to maybe 0.999 — and then fail badly in production because the model memorized temporal patterns it shouldn't have known.

### What `data/metadata.json` contains and why it exists

```json
{
  "processed_timestamp": "2026-01-31T12:47:38",
  "reference_samples": 1827,
  "current_samples": 279,
  "split_date": "2020-01-01"
}
```

It's a reproducibility record. If I run the pipeline again six months later, I can verify that the exact same split was used. It also feeds into downstream automation — the drift detector reads it to confirm it's comparing the right datasets.

---

## 3. Feature Engineering Deep Dive (`src/pipeline/2_train_base.py`)

### The cyclic encoding — full explanation

**The problem with raw month numbers:**

If I use month as an integer (1=Jan, 12=Dec), the model thinks December and January are 11 units apart. But they're actually one day apart. A model trained this way treats winter as discontinuous — it can't learn that demand in late December behaves similarly to early January.

**The fix — cyclic encoding:**

```python
# In 2_train_base.py — engineer_features()
month = df_feat['date'].dt.month
df_feat['month_sin'] = np.sin(2 * np.pi * month / 12)
df_feat['month_cos'] = np.cos(2 * np.pi * month / 12)
```

**Why sin AND cos, not just sin?**

Sin alone is ambiguous. `sin(2π × 1/12) = sin(2π × 5/12)` — months 1 and 5 have the same sine value. The model can't distinguish them. With both sin and cos, every month maps to a unique point on the unit circle. Proven by the test:

```python
# In tests/test_feature_engineering.py — TestCyclicEncoding.test_all_months_unique
encodings = [compute_cyclic_month(m) for m in range(1, 13)]
# All 12 pairs are unique — no two months share the same (sin, cos) point
```

**The Pythagorean identity test:**

```python
# In tests/test_feature_engineering.py — TestProductionReadiness.test_numerical_stability
identity = sin_val**2 + cos_val**2
assert np.isclose(identity, 1.0, rtol=1e-10)
```

sin² + cos² = 1 always, by definition. If this test ever fails, it means floating point corruption has crept into the encoding pipeline. It's a canary test — cheap to run, catastrophic to miss.

**Proof that Dec-Jan is closer than Jan-Jun:**

In the (sin, cos) space:
- Dec-Jan Euclidean distance: `sqrt((sin12-sin1)² + (cos12-cos1)²) ≈ 0.218`
- Jan-Jun Euclidean distance: `sqrt((sin1-sin6)² + (cos1-cos6)²) ≈ 1.732`

December is 8× closer to January in cyclic space than June is. The model learns seasonal continuity correctly.

### Complete feature list (all 15) — why each was kept

| # | Feature | Why kept |
|---|---------|----------|
| 1 | `RRP` | Energy price directly influences demand (price spikes reduce industrial use) |
| 2 | `demand_pos_RRP` | Demand during positive-price periods — baseline consumption signal |
| 3 | `RRP_positive` | Positive price level — market stress indicator |
| 4 | `demand_neg_RRP` | Demand during negative prices — signals excess supply events |
| 5 | `RRP_negative` | Negative price magnitude — extreme market condition signal |
| 6 | `frac_at_neg_RRP` | Fraction of day at negative price — solar/wind oversupply indicator |
| 7 | `min_temperature` | Cold nights drive heating demand — strongest weather predictor |
| 8 | `max_temperature` | Hot days drive air conditioning — summer peak demand driver |
| 9 | `solar_exposure` | Solar panels reduce grid demand; high solar → lower demand |
| 10 | `rainfall` | Correlated with cloud cover → reduced solar generation |
| 11 | `month_sin` | Cyclic month encoding (see above) |
| 12 | `month_cos` | Paired with sin — together encode unique month identity |
| 13 | `is_weekend` | Weekends have ~10-15% lower demand (industrial shutdowns) |
| 14 | `school_day_enc` | School days increase daytime residential patterns |
| 15 | `holiday_enc` | Public holidays behave like Sundays for demand purposes |

---

## 4. Transfer Learning Mechanics (`src/pipeline/4_retrain.py`)

### What `xgb_model=base_model` actually does

```python
# In 4_retrain.py — finetune_model()
child_model = xgb.train(
    params=FINETUNE_PARAMS,
    dtrain=dtrain,
    num_boost_round=50,
    xgb_model=base_model,  # warm-start from parent weights
    evals=evals,
    early_stopping_rounds=10,
)
```

XGBoost builds models by adding trees one at a time (boosting). When `xgb_model` is provided, it starts from the existing ensemble of trees rather than from zero. The new 50 rounds of boosting add 50 more trees that specifically correct the errors the base model makes on COVID-era data.

The base model had 200 trees representing 5 years of learning. The child model has those 200 + up to 50 new trees that represent COVID adaptation. The old knowledge is preserved (in the first 200 trees) and new patterns are learned additively (in the last 50).

### Why 90 days of COVID data is insufficient for full retrain

With 90 days of data, I have only ~90 training samples. XGBoost with `max_depth=6` and 200 boosting rounds would severely overfit to these 90 points. The model would "memorize" Q1 2020 and fail on anything outside that window.

Fine-tuning works because we're not starting from scratch — we're making small corrections to an already well-generalizing model. The base model already understands temperature→demand relationships, day-of-week patterns, and seasonal cycles. We just need to shift its predictions to account for COVID's baseline reduction.

### The 5% threshold — why not 1%? Why not 10%?

```python
IMPROVEMENT_THRESHOLD = 5.0  # percent MAE improvement required to deploy child
```

- **Why not 1%?** With only ~150 hold-out samples (May 2020 onwards), a 1% MAE difference could easily be sampling variance. We'd be deploying noise.
- **Why not 10%?** Too conservative. A genuine 7% improvement would be rejected, leaving a worse model in production.
- **Why 5%?** It's a practical threshold that approximately corresponds to the standard error of MAE estimation on a dataset of this size. It's a judgment call — in production I'd base it on historical model variance, but 5% is a defensible starting point.

**The comparison is always on the hold-out set (May 2020+):**

The hold-out set was never touched during fine-tuning. Both parent and child are scored on the same unseen data. This is the only fair comparison.

### What "catastrophic forgetting" means for XGBoost (vs neural networks)

In neural networks, catastrophic forgetting means new training overwrites weights that encoded old knowledge — the network forgets how to recognize cats when trained on dogs.

XGBoost doesn't have this problem in the same way because new boosting rounds *add* trees rather than *modify* existing ones. The base trees are frozen. However, there's a related risk: if the fine-tuning learning rate is too high (0.05), the new trees will make large corrections that over-compensate for COVID shifts and break performance on normal (non-COVID) patterns.

That's why I use `learning_rate=0.01` for fine-tuning (vs 0.05 for base training) — smaller steps that adapt without over-correcting.

---

## 5. Drift Detection Logic (`src/pipeline/3_detect_drift.py`)

### KS test explained simply

The Kolmogorov-Smirnov test asks: "Could these two samples have been drawn from the same distribution?"

It compares the cumulative distribution functions (CDFs) of two datasets. If the maximum gap between the CDFs is large, the p-value is small — the distributions are likely different. Evidently uses p < 0.05 as the drift threshold by default.

**Why KS for numerical, Chi-squared for categorical?**

- KS test makes no assumptions about the underlying distribution (non-parametric). It works for any continuous variable — temperature, RRP, demand.
- Chi-squared tests whether the frequency distribution of categories has changed. It's designed for count data — school_day (Y/N), holiday (Y/N).

Using the wrong test (e.g., KS on categorical data) would produce meaningless p-values.

### Green/Yellow/Red thresholds

```python
# In 3_detect_drift.py
DRIFT_THRESHOLD_GREEN = 2  # <= 2 drifted features AND no target drift → GREEN
DRIFT_THRESHOLD_RED   = 5  # > 5 drifted features AND target drift    → RED
```

The logic prevents false alarms. If one feature drifts slightly (temperature in an unusual month), that's noise — don't retrain. If the target variable (demand) itself drifts, that's a definitive signal — the model's predictions will be wrong.

The three levels map to three operational responses:
- GREEN → automated monitoring only
- YELLOW → engineer notified, retraining scheduled
- RED → immediate automated retraining trigger

### The Evidently legacy import fix — why it was needed

Evidently v0.7.x moved its public API from the top level to a `legacy` namespace as part of a major architectural refactor. The original imports:

```python
# BROKEN in v0.7.x
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
```

The fix — verified by walking the package tree with `pkgutil.walk_packages`:

```python
# CORRECT for v0.7.x
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset, TargetDriftPreset, DataQualityPreset
from evidently.legacy.utils.data_preprocessing import ColumnMapping
```

Also: `ColumnMapping` must be a typed object, not a plain dict. Passing `{'target': 'demand'}` raises `AttributeError: 'dict' object has no attribute 'embeddings'`.

---

## 6. FastAPI Architecture (`src/api/app.py`)

### The singleton pattern — why it matters

```python
# In app.py
class ModelManager:
    def __init__(self):
        self.model: Optional[xgb.Booster] = None
        # ...

model_manager = ModelManager()  # created once at module load

@app.on_event("startup")
async def startup_event():
    model_manager.load_model(PRODUCTION_MODEL_PATH)  # loaded once, reused forever
```

Loading an XGBoost model from disk takes ~200-500ms. If I loaded the model on every request, a service receiving 100 req/sec would spend 20-50 seconds per second just loading models — impossible. Loading once at startup means every request shares the same in-memory model object. The `startup_event` also causes the API to *fail fast* if the model file is missing — better to crash on boot than to serve broken predictions silently.

### Pydantic validation fields and why the constraints exist

```python
min_temperature: float = Field(..., ge=-50, le=60)   # Victoria's temperature range
max_temperature: float = Field(..., ge=-50, le=60)   # physically impossible outside this
solar_exposure: float = Field(..., ge=0)             # can't be negative
frac_at_neg_RRP: Optional[float] = Field(default=0.0, ge=0, le=1)  # it's a fraction
```

These constraints exist because XGBoost doesn't validate inputs — it will produce a number for any input, including nonsense. A `min_temperature=-999` would produce a prediction, just a wrong one. Pydantic catches bad inputs at the API boundary before they reach the model.

### Feature order enforcement — why XGBoost breaks without it

```python
# In app.py — ModelManager.feature_names (must match 2_train_base.py exactly)
self.feature_names = [
    'RRP', 'demand_pos_RRP', 'RRP_positive', 'demand_neg_RRP',
    'RRP_negative', 'frac_at_neg_RRP', 'min_temperature',
    'max_temperature', 'solar_exposure', 'rainfall',
    'month_sin', 'month_cos', 'is_weekend', 'school_day_enc', 'holiday_enc'
]
```

XGBoost's internal tree structure references features by index position, not by name. If I swap `min_temperature` and `max_temperature` in the serving code, the model reads the wrong values into each tree split. The prediction won't error — it will just be silently wrong.

Test `test_feature_order_training_vs_serving` catches any future divergence between the two lists.

---

## 7. Bugs I Hit and How I Fixed Them

### Bug: UnicodeEncodeError on Windows console

**Symptom:** `UnicodeEncodeError: 'charmap' codec can't encode character '\u2192'`

**Root cause:** Windows console (cp1252 encoding) cannot display Unicode symbols: `→`, `✓`, `⚠️`, `❌`. All five source files used these in log messages.

**Fix:** Replace all Unicode symbols with ASCII equivalents across all source files:
- `→` → `->`, `✓` → `[OK]`, `⚠️` → `[WARN]`, `❌` → `[FAIL]`

**Lesson:** Never use Unicode in log messages in code that might run on Windows. Use ASCII or test on the target platform before deployment.

---

### Bug: `TypeError: Object of type int64 is not JSON serializable`

**Symptom:** `json.dump()` failed when saving `metadata.json`.

**Root cause:** `len(df)` returns `numpy.int64`, not Python `int`. `json.dump` doesn't know how to serialize NumPy types.

**Fix:**
```python
# Before (broken)
"reference_samples": len(reference_df)

# After (fixed)
"reference_samples": int(len(reference_df))
```

**Lesson:** Always cast NumPy scalars to Python native types before JSON serialization. Alternatively, write a custom `JSONEncoder` subclass.

---

### Bug: `ModuleNotFoundError: No module named 'evidently.report'`

**Symptom:** Stage 3 crashed immediately on import.

**Root cause:** Evidently v0.7.x restructured its package. The public API moved to `evidently.legacy.*`.

**Fix:**
```python
# Before (broken for v0.7.x)
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# After (correct for v0.7.x)
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset, TargetDriftPreset, DataQualityPreset
from evidently.legacy.utils.data_preprocessing import ColumnMapping
```

**How I found the correct path:** Used `pkgutil.walk_packages` to enumerate all submodules in the installed Evidently package and searched for `ColumnMapping`.

---

### Bug: `AttributeError: 'dict' object has no attribute 'embeddings'`

**Symptom:** Evidently's `report.run()` crashed when `column_mapping` was a dict.

**Root cause:** Evidently expects a typed `ColumnMapping` object, not a plain dict.

**Fix:**
```python
# Before (broken)
column_mapping = {'target': 'demand'}

# After (correct)
column_mapping = ColumnMapping(target='demand')
```

---

### Bug: Docker healthcheck failing — `curl: command not found`

**Symptom:** Container entered "unhealthy" state immediately.

**Root cause:** `python:3.9-slim` does not include `curl`. The `docker-compose.yml` healthcheck used `curl -f http://localhost:8000/health` which runs *inside* the container.

**Fix:** Add curl installation to the Dockerfile runtime stage:
```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 mlops \
    && chown -R mlops:mlops /app
```

**Key insight:** The Dockerfile `HEALTHCHECK` and the docker-compose `healthcheck` both run inside the container. Any tool they use must be installed in the container image.

---

## 8. Test Suite Explained (`tests/test_feature_engineering.py`)

### TestCyclicEncoding (5 tests)

| Test | What it validates | Production failure prevented |
|------|-------------------|------------------------------|
| `test_december_january_proximity` | Dec-Jan distance < Jan-Jun distance | Model treating winter as discontinuous, missing seasonal demand patterns |
| `test_opposite_months_are_far` | Jan-Jul maximally distant | Encoding collapse — all months being "similar" |
| `test_cyclic_symmetry` | distance(12,1) == distance(1,12) | Asymmetric encoding causing direction-dependent errors |
| `test_all_months_unique` | All 12 (sin,cos) pairs distinct | Two months mapping to same feature values, causing confusion |
| `test_cyclic_values_in_range` | sin and cos in [-1, 1] | Values outside this range indicate a formula bug |

**The mathematical assertion:**
`sqrt((sin(2π×12/12) - sin(2π×1/12))² + (cos(2π×12/12) - cos(2π×1/12))²) ≈ 0.218`
compared to:
`sqrt((sin(2π×1/12) - sin(2π×6/12))² + (cos(2π×1/12) - cos(2π×6/12))²) ≈ 1.732`

### TestDateParsing (4 tests)

| Test | What it validates | Production failure prevented |
|------|-------------------|------------------------------|
| `test_leap_year_february_29` | 2020-02-29 parses without error | Silent crash dropping valid data; 2020 was a leap year and in our dataset |
| `test_year_boundary_dates` | Jan 1 → month 1, Dec 31 → month 12 | Off-by-one errors in month extraction |
| `test_invalid_date_raises_error` | Bad dates raise ValueError | Silent wrong predictions for Feb 30, month 13, etc. |
| `test_weekend_detection` | Sat/Sun → 1, Mon-Fri → 0 | Misclassified weekend demand patterns |

### TestFeatureConsistency (4 tests)

| Test | What it validates | Production failure prevented |
|------|-------------------|------------------------------|
| `test_feature_count` | Exactly 15 features | Extra/missing features causing XGBoost shape errors |
| `test_feature_order_training_vs_serving` | Order identical in both scripts | Silently wrong predictions from misaligned feature indices |
| `test_categorical_encoding_consistency` | Y→1, N→0 consistently | Inconsistent encoding flipping school day effect |
| `test_feature_engineering_end_to_end` | Full pipeline on sample input | Integration regression catching any transformation bug |

### TestProductionReadiness (2 tests)

| Test | What it validates | Production failure prevented |
|------|-------------------|------------------------------|
| `test_missing_data_handling` | Optional field defaults are numeric and valid | NaN injection into model when pricing data unavailable |
| `test_numerical_stability` | sin²+cos²=1 for all months | Floating point corruption in cyclic encoding |

---

## 9. MLflow Experiment Structure

**Experiment name:** `smart-grid-base-training`

**Run hierarchy:**
```
smart-grid-base-training/
├── base_model_2015_2019 (parent run)
│   ├── params: max_depth=6, learning_rate=0.05, n_estimators=200, ...
│   ├── metrics: val_mae=665.87, val_r2=0.9902, val_mape=0.61%
│   ├── artifacts: feature_importance.png, predictions_vs_actual.png
│   └── tags: model_version=v1.0_baseline, status=production
│
└── child_model_covid_adaptation (child run)
    ├── params: learning_rate=0.01, num_boost_round=50, ...
    ├── metrics: parent_mae_holdout, child_mae_holdout, improvement_pct
    ├── artifacts: parent_vs_child_comparison.png
    └── tags: model_type=transfer_learning, parent_model=base_model_2015_2019
```

**How to view:**
```bash
mlflow ui
# Open http://127.0.0.1:5000 in browser
# Click "smart-grid-base-training" experiment
# Compare runs side-by-side using the metric charts
```

**What to look for in the UI:**
- Both runs in the same experiment — confirms parent/child relationship
- `val_r2` ≥ 0.99 on base model — confirms the model learned well
- `improvement_pct` on child run — confirms the fine-tuning helped

---

## 10. Things I Would Do Differently

**1. The 5% threshold should be statistically derived.**
The right approach is to estimate the standard error of MAE on the hold-out set (bootstrap resampling or analytical approximation). If the improvement is less than 2 standard errors, it's noise. I used 5% as a judgment call — in production, I'd calculate this properly.

**2. Model files shouldn't be bundled in the Docker image.**
I copy `models/*.json` into the Docker image at build time. In real production, models should live in object storage (S3, GCS) and be downloaded at container startup. This way you can hot-swap models without rebuilding the image.

**3. Predictions should be logged to a database.**
Right now, predictions go to `logs/predictions.log` — a flat file. In production, every prediction should go to a database (PostgreSQL or BigQuery) with the input features, prediction, and timestamp. This enables:
- Retrospective analysis (did predictions degrade before drift was detected?)
- Online evaluation (compare predictions to actual demand next day)
- Feedback loops for automated retraining

**4. Prometheus metrics are missing.**
The `/health` endpoint is binary (healthy/unhealthy). A production API should expose Prometheus metrics: request count, prediction latency histogram, model version, and prediction distribution statistics. These would feed Grafana dashboards.

**5. The Dockerfile uses Python 3.9 but the local environment is Python 3.11.**
This version mismatch can cause subtle behavior differences. The Dockerfile should match the local development Python version, or both should be pinned to the same version via `.python-version` (pyenv).

---

## 11. Interview Talking Points

**The one-sentence description:**
*"An end-to-end MLOps pipeline that detects COVID-era concept drift in electricity demand forecasting and automatically retrains via XGBoost transfer learning without requiring new training data from scratch."*

**Technical depth questions to prepare for:**

1. *"Why XGBoost over a neural network for this problem?"*
   → Tabular data with strong feature engineering benefits XGBoost. Interpretable (SHAP values), fast to train, handles missing values natively, and warm-start transfer learning is first-class. Neural networks need more data and are harder to interpret for energy domain experts.

2. *"How does your drift detection handle false alarms?"*
   → Three-tier severity system. A single drifted feature doesn't trigger retraining (GREEN). Only when multiple features AND the target variable drift simultaneously do we trigger immediate retraining (RED). This maps to statistical significance — coincidental drift in one feature is likely noise.

3. *"Why not just retrain on all data every week?"*
   → Three reasons: (1) data drift may not have happened — unnecessary retraining wastes compute; (2) the COVID data is genuinely different from baseline — naive full retrain loses 5 years of learning; (3) transfer learning achieves better performance than full retrain with 90 days of data (proven on hold-out set).

4. *"What's the biggest risk in your current architecture?"*
   → Training-serving skew. The feature engineering code is duplicated across `2_train_base.py`, `3_detect_drift.py`, `4_retrain.py`, and `src/api/app.py`. If one diverges, predictions are wrong without any error. The right fix is a shared feature engineering library imported by all four.

**The systems thinking angle:**
This isn't just "I trained an XGBoost model." The project demonstrates:
- Operational thinking: what happens when the model degrades in production?
- Statistical thinking: when is drift real vs noise? (KS test, severity thresholds)
- Engineering thinking: how do we deploy safely? (improvement threshold, hold-out comparison)
- MLOps thinking: how do we track lineage? (MLflow parent-child runs)
