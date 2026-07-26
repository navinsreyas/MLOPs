# FOR_ME.md — Smart Grid MLOps Pipeline, explained line by line

This is the file I read before an interview or before touching this repo again after
six months. It explains every source file's real code, the whole architecture, and
why each decision was made. Numbers quoted here come from the actual artifacts in the
repo (`data/metadata.json`, `models/*.json`, `drift_status.json`, `mlruns/`), not from
illustrative placeholders — where a number can't be traced to a committed artifact, I
say so instead of guessing.

**2026-07-20 leakage repair (read this before anything else below):** the pipeline
originally had exact target leakage — two source columns, `demand_pos_RRP` and
`demand_neg_RRP`, summed to the target `demand` for every row and were being fed to the
model as features. That was found, the leakage columns were excluded from the model
contract, the model was retrained end to end, and every number in this file now reflects
that corrected, leakage-free run. Full before/after detail is in
`PHASE2_CRITICAL_REPAIR.md` in this same `documents/` folder.

---

## One-liner & what it actually does

A four-stage batch pipeline plus a serving API that forecasts daily electricity demand
for the Victorian (Australia) grid, **detects when COVID-19 shifted the demand
distribution, and decides on its own whether to retrain.** It:

1. Splits 2015–2020 energy data into a pre-COVID "reference" set and a 2020 "current" stream.
2. Trains an XGBoost regressor on 2015–2019.
3. Uses Evidently to measure distribution drift between the two periods and writes a
   GREEN/YELLOW/RED verdict to `drift_status.json`.
4. If drift demands it, warm-starts (fine-tunes) the base model on Q1 2020 and only
   promotes the new model to production if it beats the old one by at least 5% on a held-out set.
5. Serves whichever model won through a FastAPI `/predict` endpoint.

The target variable is `demand` (daily electricity demand). The model has exactly **13
leakage-free features** (`models/model_metadata.json` → `"n_features": 13`). Two source
columns, `demand_pos_RRP` and `demand_neg_RRP`, are analytical decompositions that sum to
`demand` for every row; they are excluded from the model, drift, and serving contract by
`src/features.py` and remain in raw/processed data for auditability only.

What actually happened on the last real (post-repair) run:

- Base model validation: **val MAE 4,603.01, val R² 0.6926** (best_iteration 172,
  `models/model_metadata.json`; full train/val metrics in `PHASE2_CRITICAL_REPAIR.md`).
- Drift: **severity RED, 11 of 13 model-input features drifted (84.6%), target_drift true,
  retrain_required true** (`drift_status.json`; target measured separately from feature
  drift, Wasserstein distance 0.2435 against a 0.1 threshold).
- Retrain decision: parent hold-out MAE **5,789.13**, child hold-out MAE **4,006.91**,
  improvement **30.79%** → at or above the 5.0% threshold → **child promoted**
  (`models/production_metadata.json` → `"deployed_model": "child"`,
  `"model_version": "v2.0_covid_adapted"`, `"child_model_path": "models\\child_model.json"`).

So the self-healing system's real-world verdict was "the fine-tuned child is convincingly
better on the untouched hold-out — promote it." The 21-test suite (`pytest`, collected 21 /
passed 21 / failed 0 / skipped 0 in a dependency-complete environment) imports the real
production modules (`src.features`, `src.api.app`, `src.pipeline.3_detect_drift`, etc.),
including a regression test that reads the committed
`reports/drift_report_20260720_004220.json` and asserts the 11/13 + target-drift-true
result above.

---

## The mental model — a whole-system everyday analogy

Think of it as a **weather-forecasting bureau that audits itself.**

- **Stage 1 (process data)** is the archivist. It takes the raw logbook (one CSV of daily
  records) and files it into two cabinets: "normal years" (2015–2019) and "the strange
  year" (2020). It refuses to let any 2020 page slip into the normal-years cabinet, because
  if tomorrow's data leaks into the textbook you're studying, your exam score is a lie.

- **Stage 2 (train base)** is the senior forecaster who studies only the normal years and
  writes a rulebook (`base_model.json`).

- **Stage 3 (detect drift)** is the auditor. It lays the normal-years statistics next to the
  strange-year statistics and asks, feature by feature, "has the world changed?" It writes a
  one-page memo with a traffic light: GREEN (relax), YELLOW (schedule a review), RED (act now).

- **Stage 4 (retrain)** is the apprentice. Only if the memo says "act" does the apprentice
  take the senior's rulebook and *amend it* using 90 days of the strange year — not rewrite
  it from scratch, so five years of hard-won knowledge survive. Then both rulebooks sit a
  blind exam (a hold-out month nobody trained on). The apprentice's amended book is adopted
  **only if it scores at least 5% better**, otherwise the bureau sticks with the senior's book.

- **Stage 5 (the API)** is the front desk. It keeps the winning rulebook open on the counter
  (loaded once into memory) and answers "what will demand be on this date with this weather?"

The single thread tying it together: **the same feature-engineering recipe is applied at
every stage** (training, drift-checking, serving). If the recipe ever diverges between the
forecaster and the front desk, every answer is quietly wrong — that is the deepest fragility
in the whole system, and several files contain comments saying exactly that.

---

## Architecture — one real operation, end to end

Here is a single full pipeline run, naming the real functions and the data handed between them.

1. **`run_pipeline.py` → `run_pipeline()`** validates the environment (`validate_environment()`
   shells out to `validate_setup.py`), then runs four scripts as subprocesses in order via
   `run_script()`: `1_process_data.py`, `2_train_base.py`, `3_detect_drift.py`, `4_retrain.py`.
   Each is a separate `python` process — they communicate only through files on disk.

2. **`1_process_data.py` → `main()`**:
   - `load_data(RAW_DATA_PATH)` reads `data/raw/complete_dataset.csv` (2106 data rows, 14
     columns) and checks every name in `EXPECTED_COLUMNS` is present.
   - `clean_data(df)` forward-fills missing `min_temperature` and sorts by date.
   - `split_by_time(df_clean, '2020-01-01')` returns `(reference_df, current_df)` —
     `< 2020-01-01` vs `>= 2020-01-01`.
   - `validate_split(...)` asserts the two never overlap.
   - `save_datasets(...)` writes `data/reference/train_base.csv` (1,826 rows, 2015-01-01 to
     2019-12-31) and `data/current/production_stream.csv` (280 rows, 2020-01-01 to
     2020-10-06); `save_metadata(...)` writes `data/metadata.json`.

3. **`2_train_base.py` → `main()`**:
   - `load_and_split_data(TRAIN_DATA_PATH, '2019-10-01')` reads `train_base.csv`, calls
     `engineer_features()` (adds `month_sin/cos`, `is_weekend`, `school_day_enc`,
     `holiday_enc`), then time-splits into `X_train/X_val/y_train/y_val` (val = last 3 months of 2019).
   - `train_xgboost_model(...)` builds `xgb.DMatrix` objects and calls `xgb.train(...)` with
     `early_stopping_rounds=20`, producing an `xgb.Booster`.
   - `evaluate_model(...)` returns MAE/RMSE/MAPE/R² dicts for train and val.
   - `save_model_artifacts(...)` writes `models/base_model.json` + `models/model_metadata.json`.
   - `log_to_mlflow(...)` logs params, metrics, the model, and PNGs to `mlruns/`.

4. **`3_detect_drift.py` → `main()`**:
   - `load_and_prepare_data()` reads both CSVs and applies the same `engineer_features()`.
   - `generate_drift_report(...)` runs an Evidently `Report([DataDriftPreset(),
     TargetDriftPreset(), DataQualityPreset()])` with `ColumnMapping(target='demand')`.
   - `extract_drift_metrics(report)` pulls `dataset_drift`, `number_of_drifted_columns`,
     `share_of_drifted_columns`, and a target `drift_score`.
   - `determine_drift_severity(n, target_drift)` maps those to GREEN/YELLOW/RED and a boolean.
   - `save_reports(...)` writes a timestamped HTML + JSON and the machine-readable
     `drift_status.json` (the contract Stage 4 reads).

5. **`4_retrain.py` → `main()`**:
   - `check_drift_status()` reads `drift_status.json`; if `retrain_required` is false it exits.
   - `load_base_model()` loads `base_model.json` into an `xgb.Booster`.
   - `load_2020_data()` splits `production_stream.csv` into fine-tune (≤2020-03-31),
     validation (April), hold-out (May+).
   - `finetune_model(base_model, ...)` calls `xgb.train(..., xgb_model=base_model)` — the
     **warm-start** that makes it transfer learning, not retraining.
   - `evaluate_on_holdout(...)` scores parent and child on the untouched hold-out.
   - `compare_and_select(parent, child)` computes `improvement_pct` and returns
     `("CHILD"/"PARENT", improvement_pct, deploy_child_bool)`.
   - `deploy_model(...)` writes `models/production_model.json` (child if it won ≥5%, else a
     copy of the base) plus `models/production_metadata.json`.

6. **`src/api/app.py`** (separate process, started by hand or by Docker): at startup
   `model_manager.load_model(PRODUCTION_MODEL_PATH)` loads `production_model.json` once. A
   `POST /predict` flows `PredictionRequest` → `engineer_features(request)` → a 15-element
   `np.ndarray` → `model_manager.predict(features)` → clamped, rounded `PredictionResponse`.

The recurring data contract across all of this: **a 15-feature vector in a fixed order**, and
two JSON status files (`drift_status.json`, `production_metadata.json`) that let independent
processes coordinate without talking directly.

---

## `src/__init__.py`, `src/pipeline/__init__.py`, `src/api/__init__.py`

All three are empty package markers (each is a single empty line). Boilerplate omitted — they
exist only so `src`, `src.pipeline`, and `src.api` are importable packages, which is what lets
the Dockerfile run `uvicorn src.api.app:app`.

---

## `tests/__init__.py`

Boilerplate omitted — it is a docstring-only file marking `tests/` as a package
(`Date: 2026-01-29`). No code.

---

## `src/pipeline/1_process_data.py`

**What it is (plain English + analogy):** The archivist. It ingests one raw CSV, sanity-checks
its shape, fills small gaps in temperature with "yesterday's value," and cuts the timeline at
1 Jan 2020 into a pre-COVID training cabinet and a 2020 production-stream cabinet. The whole
file is paranoid about one thing: never letting the future bleed into the past.

**Where it sits:** First stage. Imports only pandas/numpy/json/logging/pathlib. Called as a
subprocess by `run_pipeline.py`. Its outputs (`data/reference/train_base.csv`,
`data/current/production_stream.csv`, `data/metadata.json`) are the inputs to Stages 2 and 3.

**Full annotated code:**

```python
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_PATH = DATA_DIR / 'raw' / 'complete_dataset.csv'
REFERENCE_DIR = DATA_DIR / 'reference'
CURRENT_DIR = DATA_DIR / 'current'
LOGS_DIR = BASE_DIR / 'logs'

REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
CURRENT_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
```

`BASE_DIR = Path(__file__).parent.parent` is deliberate: this file lives in `src/pipeline/`, so
`.parent.parent` is `src/`, and the data/models/logs dirs are resolved relative to `src/`. That
is why `data/`, `models/`, `logs/`, `reports/` are created *inside* `src/` when you run the
scripts, not at the repo root. The `mkdir(exist_ok=True)` calls mean the script is safe to run
repeatedly and on a fresh clone — it never assumes a folder is already there.

```python
DRIFT_START_DATE = '2020-01-01'

EXPECTED_COLUMNS = [
    'date', 'demand', 'RRP', 'demand_pos_RRP', 'RRP_positive',
    'demand_neg_RRP', 'RRP_negative', 'frac_at_neg_RRP',
    'min_temperature', 'max_temperature', 'solar_exposure',
    'rainfall', 'school_day', 'holiday'
]
```

`DRIFT_START_DATE = '2020-01-01'` encodes the domain hypothesis directly: COVID lockdowns are
the drift boundary, so everything from 2020 onward is treated as "potentially drifted." This is
the single most important constant in the project — it defines what "reference" and "current"
even mean. `EXPECTED_COLUMNS` is a hardcoded schema contract (14 names). If the upstream CSV
ever changes shape, the load fails loudly instead of silently producing a model trained on the
wrong columns.

```python
def load_data(data_path: Path) -> pd.DataFrame:
    try:
        logger.info(f"Loading data from {data_path}")
        df = pd.read_csv(data_path, parse_dates=['date'])
        logger.info(f"Loaded {len(df)} rows, date range: {df['date'].min()} to {df['date'].max()}")

        missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing expected columns: {missing_cols}")

        missing_summary = df.isnull().sum()
        if missing_summary.sum() > 0:
            for col, count in missing_summary[missing_summary > 0].items():
                logger.info(f"  Missing {col}: {count} ({count/len(df)*100:.2f}%)")

        return df

    except FileNotFoundError:
        logger.error(f"Data file not found: {data_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise
```

`parse_dates=['date']` makes pandas hand back real `datetime64` objects so every later
comparison (`df['date'] <= split_ts`) is a true temporal comparison, not a string sort where
`'2019-9-1' > '2019-10-1'`. The schema check uses set difference so the error message lists
exactly which columns are missing. The two-tier `except` (FileNotFoundError separately, then
everything else) exists so the logs distinguish "you didn't give me the file" from "the file is
malformed" — both re-raise, because this is a fail-fast stage: there is no sensible default for
missing data, so propagate and stop the pipeline.

```python
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()
    initial_missing = df_clean.isnull().sum().sum()

    if df_clean['min_temperature'].isnull().any():
        missing_count = df_clean['min_temperature'].isnull().sum()
        logger.info(f"Forward-filling {missing_count} missing min_temperature values")
        df_clean['min_temperature'] = df_clean['min_temperature'].fillna(method='ffill')

        if df_clean['min_temperature'].isnull().any():
            remaining = df_clean['min_temperature'].isnull().sum()
            logger.warning(f"Back-filling {remaining} leading NaNs (no prior value available)")
            df_clean['min_temperature'] = df_clean['min_temperature'].fillna(method='bfill')

    final_missing = df_clean.isnull().sum().sum()
    logger.info(f"Imputation complete: {initial_missing} -> {final_missing} missing values")

    return df_clean.sort_values('date').reset_index(drop=True)
```

This is the **Domain Bridge** in action. Forward-fill (`ffill`) is chosen over mean imputation
because for a temperature time series, yesterday's reading is the best estimate of a missing
today — and crucially, `ffill` only ever looks *backward in time*, so it cannot leak future
information. The fallback `bfill` handles the one case `ffill` can't: a missing value at the very
start of the series with no prior value to copy. The docstring spells out the rejected
alternatives: backfill alone would introduce future leakage; mean imputation would flatten the
seasonal distribution. The function `.copy()`s first so the caller's DataFrame is never mutated,
and ends with `sort_values('date').reset_index(drop=True)` so all downstream time logic can
assume chronological order. Note from `data/metadata.json`: on the real data `imputed_values`
is `0`, so this branch never actually fired — but it is there for robustness.

```python
def validate_split(reference_df, current_df) -> None:
    ref_max = reference_df['date'].max()
    curr_min = current_df['date'].min()

    assert ref_max < curr_min, f"Date overlap: reference max={ref_max}, current min={curr_min}"
    assert reference_df['date'].is_monotonic_increasing, "Reference data not chronological"
    assert current_df['date'].is_monotonic_increasing, "Current data not chronological"
    assert not reference_df['date'].duplicated().any(), "Duplicate dates in reference"
    assert not current_df['date'].duplicated().any(), "Duplicate dates in current"
    assert set(reference_df.columns) == set(current_df.columns), "Column schema mismatch"
```

This is the safety net that justifies the rest of the pipeline. Five invariants: no temporal
overlap between the two sets, each set chronological, no duplicate dates, identical columns. If
any assertion trips, the pipeline dies here instead of silently training on leaked data. These
are `assert`s rather than `if/raise` because they encode programmer invariants — "this should be
impossible if `split_by_time` is correct" — and a failure means a bug, not bad user input.

```python
def split_by_time(df: pd.DataFrame, split_date: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    split_ts = pd.to_datetime(split_date)
    reference_df = df[df['date'] <= split_ts].copy()
    current_df = df[df['date'] > split_ts].copy()
    logger.info(f"Split at {split_date}: {len(reference_df)} reference, {len(current_df)} current rows")
    return reference_df, current_df
```

The boundary is `<=` on the reference side and `>` on the current side, so 2020-01-01 itself
lands in *reference* and 2020-01-02 is the first *current* row — which is exactly what
`data/metadata.json` records (`reference end 2020-01-01`, `current start 2020-01-02`). A fixed
date split, never random: the docstring states random splitting would let future data into
training and inflate validation scores.

```python
def save_metadata(reference_df, current_df, imputed_count) -> None:
    metadata = {
        "processed_timestamp": datetime.now().isoformat(),
        "reference_samples": int(len(reference_df)),
        "current_samples": int(len(current_df)),
        ...
        "imputed_values": int(imputed_count),
        "total_samples": int(len(reference_df) + len(current_df)),
        "split_date": DRIFT_START_DATE
    }
    metadata_path = DATA_DIR / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
```

Every count is wrapped in `int(...)` because `len()` on a pandas object can return numpy
integer types, which `json.dump` cannot serialize — a classic, easy-to-miss serialization bug.
The metadata file is the human-and-machine audit record of what the split produced; the real
values it captured are `reference_samples: 1826`, `current_samples: 280`, `total_samples: 2106`
(`data/metadata.json`).

```python
def main():
    ...
    initial_missing = df['min_temperature'].isnull().sum()
    df_clean = clean_data(df)
    ...
    reference_df, current_df = split_by_time(df_clean, DRIFT_START_DATE)
    validate_split(reference_df, current_df)
    save_datasets(reference_df, current_df)
    save_metadata(reference_df, current_df, initial_missing)
```

`main()` is a linear `[1/5]…[5/5]` script wrapped in one try/except that logs and re-raises.
Note `initial_missing` is computed *before* `clean_data` so the metadata records how many values
were imputed, not how many remain (which is zero by construction).

**Decisions made here:**
- Time split at a fixed date → rejected random `train_test_split` → trade-off: you cannot shuffle
  for class balance, but you get an honest simulation of forecasting forward in time.
- Forward-fill imputation → rejected mean/median and backfill → trade-off: only works for
  series where the previous value is a good proxy; would be wrong for, say, a categorical ID.
- `assert`-based validation → rejected silent correction → trade-off: the pipeline is brittle by
  design; one bad row stops everything, which is what you want before training.

**Gotchas / bugs:**
- `fillna(method='ffill')` (line 88) is the pandas-2.x-deprecated form (the modern call is
  `.ffill()`); it emits a `FutureWarning`. Unlike Stages 2–4, this file does **not** call
  `warnings.filterwarnings('ignore')`, so that warning is visible when running Stage 1. It is
  harmless today only because `imputed_values == 0`.
- `BASE_DIR` resolving to `src/` (not the repo root) means generated `data/`, `logs/`, `reports/`
  directories appear under `src/`. Easy to be surprised by when looking for outputs at the root.

---

## `src/pipeline/2_train_base.py`

**What it is (plain English + analogy):** The senior forecaster. It studies only 2015–2019,
engineers calendar features, trains an XGBoost regressor with early stopping, scores it, draws
two diagnostic charts, saves the model, and records the whole experiment in MLflow. This is also
the file that *defines the canonical feature recipe* every other stage must copy.

**Where it sits:** Stage 2. Reads `data/reference/train_base.csv` from Stage 1. Writes
`models/base_model.json` (consumed by Stages 4 and the API) and `models/model_metadata.json`.
Imports xgboost, sklearn metrics, mlflow, matplotlib, seaborn.

**Full annotated code:**

```python
VALIDATION_START_DATE = '2019-10-01'

XGBOOST_PARAMS = {
    'objective': 'reg:squarederror',
    'max_depth': 6,
    'learning_rate': 0.05,
    'n_estimators': 200,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'random_state': 42,
    'tree_method': 'hist',
    'eval_metric': 'mae'
}

MLFLOW_EXPERIMENT_NAME = "smart-grid-base-training"
MLFLOW_TRACKING_URI = "file:" + str(BASE_DIR / "mlruns")

np.random.seed(42)
```

`VALIDATION_START_DATE = '2019-10-01'` holds back the last three months of 2019 as a validation
set the model never trains on — again a *time-based* hold-out, not a random one. The
hyperparameters are conservative-by-design: `max_depth: 6` and `min_child_weight: 3` limit tree
complexity to resist overfitting; `subsample: 0.8` / `colsample_bytree: 0.8` add stochastic
regularization; `learning_rate: 0.05` with `n_estimators: 200` trades training time for a
smoother fit. `tree_method: 'hist'` is the fast histogram algorithm. `random_state: 42` plus the
module-level `np.random.seed(42)` make runs reproducible. `MLFLOW_TRACKING_URI` is a local
`file:` store under `mlruns/` — no remote tracking server needed, which is why the repo carries
its own `mlruns/` directory.

```python
def engineer_features(df: pd.DataFrame, drop_date: bool = True) -> pd.DataFrame:
    if 'date' not in df.columns:
        raise ValueError("Input DataFrame must contain 'date' column")
    df_feat = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_feat['date']):
        df_feat['date'] = pd.to_datetime(df_feat['date'])

    month = df_feat['date'].dt.month
    df_feat['month_sin'] = np.sin(2 * np.pi * month / 12)
    df_feat['month_cos'] = np.cos(2 * np.pi * month / 12)

    df_feat['is_weekend'] = (df_feat['date'].dt.weekday >= 5).astype(int)
    df_feat['school_day_enc'] = (df_feat['school_day'] == 'Y').astype(int)
    df_feat['holiday_enc'] = (df_feat['holiday'] == 'Y').astype(int)

    drop_cols = ['school_day', 'holiday']
    if drop_date:
        drop_cols.append('date')
    df_feat = df_feat.drop(columns=drop_cols, errors='ignore')

    logger.info(f"Feature engineering complete. Features: {list(df_feat.columns)}")
    return df_feat
```

This is the heart of the **Glass Box** explanation. **Cyclic month encoding** is the key idea:
a raw month integer puts December (12) and January (1) eleven units apart, even though they are
adjacent seasons. Mapping the month onto a circle with `sin(2π·month/12)` and `cos(2π·month/12)`
restores adjacency — Dec and Jan end up next to each other on the unit circle. *Both* sin and cos
are required because sin alone is ambiguous (e.g. months 1 and 5 share a sine value); the cosine
disambiguates which side of the circle you are on. `is_weekend` uses `weekday() >= 5` (Sat=5,
Sun=6). The categorical `Y/N` flags become integer `_enc` columns. The raw `date` is dropped
(when `drop_date=True`) so the model cannot memorize year-specific patterns that would not
generalize forward — but here Stage 2 calls it with `drop_date=False` and drops `date` itself
later, after the split, because it still needs the date column to *perform* the split.

```python
def load_and_split_data(data_path, val_start_date):
    df = pd.read_csv(data_path, parse_dates=['date'])
    df_feat = engineer_features(df, drop_date=False)

    val_start = pd.to_datetime(val_start_date)
    train_data = df_feat[df_feat['date'] < val_start].copy().drop(columns=['date'])
    val_data = df_feat[df_feat['date'] >= val_start].copy().drop(columns=['date'])

    target_col = 'demand'
    X_train = train_data.drop(columns=[target_col])
    y_train = train_data[target_col]
    X_val = val_data.drop(columns=[target_col])
    y_val = val_data[target_col]
    return X_train, X_val, y_train, y_val
```

`drop_date=False` is passed so the split can use the date, then `date` is dropped immediately
after with `.drop(columns=['date'])` on both halves. The target `demand` is separated last. This
ordering matters: engineer first (so train and val get identical columns), split on the date,
then strip the date. The resulting `X_train` has exactly 15 feature columns — the 14 raw columns
minus `date`, `demand`, `school_day`, `holiday`, plus the 5 engineered columns.

```python
def train_xgboost_model(X_train, y_train, X_val, y_val, params) -> xgb.Booster:
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(X_train.columns))
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=list(X_train.columns))
    evals = [(dtrain, 'train'), (dval, 'validation')]

    evals_result = {}
    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=params['n_estimators'],
        evals=evals,
        early_stopping_rounds=20,
        evals_result=evals_result,
        verbose_eval=10
    )
    logger.info(f"Training complete. Best iteration: {model.best_iteration}")
    return model
```

This uses XGBoost's **low-level `xgb.train` Booster API**, not the sklearn `XGBRegressor`
wrapper, because Stage 4 needs to warm-start from a saved Booster (`xgb_model=...`), and staying
in the Booster API across both stages keeps the model object type consistent. `feature_names` is
passed explicitly so the saved model carries its column names — this is what lets the API later
build a `DMatrix` by name and catch ordering mistakes. `early_stopping_rounds=20` stops training
if validation MAE hasn't improved for 20 rounds, preventing wasted rounds and overfitting. Note
the real `model_metadata.json` records `best_iteration: 199` against `n_estimators: 200`, which
means early stopping essentially never triggered — the model improved almost to the last round.

```python
def evaluate_model(model, X, y, dataset_name="Dataset") -> Dict[str, float]:
    dmatrix = xgb.DMatrix(X, feature_names=list(X.columns))
    y_pred = model.predict(dmatrix)
    metrics = {
        'mae': mean_absolute_error(y, y_pred),
        'rmse': np.sqrt(mean_squared_error(y, y_pred)),
        'mape': mean_absolute_percentage_error(y, y_pred) * 100,
        'r2': r2_score(y, y_pred)
    }
    return metrics
```

Four metrics, each chosen for a reason: MAE is the headline (same units as demand, robust to
outliers), RMSE punishes large errors, MAPE expresses error as a percentage, R² shows explained
variance. The real leakage-free base run (13 features, `demand_pos_RRP`/`demand_neg_RRP`
excluded) logged **train MAE 1,969.11 / R² 0.9640** and **val MAE 4,603.01 / R² 0.6926**
(`PHASE2_CRITICAL_REPAIR.md`; `best_iteration: 172` in `models/model_metadata.json`). The
train/val gap is the honest signal of some overfitting, which is exactly why the validation
hold-out exists — and the val R² (0.6926) sits below this project's own 0.70 acceptance
criterion, which is worth stating plainly rather than rounding up.

```python
def plot_feature_importance(model, feature_names, output_path, top_n=15) -> None:
    importance_dict = model.get_score(importance_type='gain')
    importance_df = pd.DataFrame([...]).sort_values('importance', ascending=False).head(top_n)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
    ...
    plt.savefig(output_path, dpi=150)
    plt.close()
```

`importance_type='gain'` measures how much each feature improved the loss when it was used to
split — more meaningful than raw split *count* (`weight`), because a feature can be used often
but contribute little. `plt.close()` after every save prevents matplotlib from leaking figure
handles across a long run. `plot_predictions_vs_actual` (omitted here, same pattern) draws a
scatter with a red `y=x` "perfect prediction" diagonal so you can eyeball bias.

```python
def save_model_artifacts(model, feature_names, model_path) -> None:
    model.save_model(str(model_path))
    metadata = {
        'model_version': 'v1.0_baseline',
        'created_at': datetime.now().isoformat(),
        'feature_names': feature_names,
        'n_features': len(feature_names),
        'model_type': 'XGBoost',
        'best_iteration': int(model.best_iteration)
    }
    metadata_path = model_path.parent / 'model_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
```

The comment on line 228 spells out the format choice: XGBoost's native **JSON** model format is
portable and diff-friendly, and avoids the arbitrary-code-execution risk of `pickle`. The
metadata persists `feature_names` so any consumer can verify it agrees on the feature contract.

```python
def log_to_mlflow(model, params, train_metrics, val_metrics, feature_names) -> None:
    with mlflow.start_run(run_name="base_model_2015_2019"):
        mlflow.log_params(params)
        mlflow.log_param("validation_start_date", VALIDATION_START_DATE)
        ...
        for name, value in train_metrics.items():
            mlflow.log_metric(f"train_{name}", value)
        for name, value in val_metrics.items():
            mlflow.log_metric(f"val_{name}", value)
        mlflow.xgboost.log_model(model, "model")
        mlflow.log_artifact(str(REPORTS_DIR / 'feature_importance.png'))
        ...
        mlflow.set_tag("model_version", "v1.0_baseline")
        mlflow.set_tag("data_period", "2015-2019")
        mlflow.set_tag("status", "production")
```

The run is named `base_model_2015_2019` (this is the literal run name I read back from
`mlruns/.../meta.yaml`). Metrics are prefixed `train_`/`val_` so MLflow can chart them side by
side. Tags (`model_version`, `data_period`, `status`) are MLflow's lightweight governance — they
make runs filterable later. The PNGs are logged as artifacts so the experiment record is
self-contained.

**Decisions made here:**
- Low-level `xgb.train` Booster API → rejected sklearn `XGBRegressor` → trade-off: more verbose
  (`DMatrix` boilerplate), but enables warm-start transfer learning in Stage 4 with the same type.
- JSON model serialization → rejected pickle → trade-off: slightly larger files, but safe and
  version-control-friendly.
- Gain-based importance → rejected weight/cover → trade-off: gain reflects predictive
  contribution, not frequency.
- Local `file:` MLflow store → rejected a tracking server → trade-off: zero infra, but `mlruns/`
  must be committed/backed up to keep history, and absolute paths inside it are machine-specific.

**Gotchas / bugs:**
- `warnings.filterwarnings('ignore')` (line 11) silences *all* warnings for the whole module —
  convenient for clean logs, but it will also hide genuine deprecation signals (e.g. pydantic /
  pandas / xgboost API changes).
- The on-disk `models/model_metadata.json` contains an extra `"framework": "xgboost"` key that
  this function does **not** write — evidence the file on disk was produced by a slightly
  different code path or version than the current `save_model_artifacts`. Worth reconciling.
- `best_iteration: 199` vs `n_estimators: 200` shows early stopping never meaningfully fired; if
  you wanted true early stopping you'd likely raise `n_estimators` well above 200.

---

## `src/pipeline/3_detect_drift.py`

**What it is (plain English + analogy):** The auditor. It places the 2015–2019 reference
distribution beside the 2020 current distribution and asks, per feature, "did the world move?"
Evidently runs the statistical tests; this file turns the verbose report into a one-line traffic
light and a machine-readable `drift_status.json` that Stage 4 obeys.

**Where it sits:** Stage 3. Reads both CSVs from Stage 1, applies the *same* `engineer_features`,
and writes `reports/drift_report_<timestamp>.html`/`.json` plus the root `drift_status.json`.
Imports Evidently's **legacy** namespace.

**Full annotated code:**

```python
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset, TargetDriftPreset, DataQualityPreset
from evidently.legacy.utils.data_preprocessing import ColumnMapping
```

The comment on line 11 explains it: Evidently moved its old public API under `evidently.legacy.*`
in the v0.7.x line, so the imports are pinned to that namespace. This is a hard coupling to a
specific Evidently major version (see Gotchas).

```python
TARGET_COLUMN = 'demand'
DRIFT_THRESHOLD_GREEN = 2
DRIFT_THRESHOLD_RED = 5
```

Two integer thresholds define a three-band system. The intent (comments lines 29–31):
GREEN = stable (monitor only), YELLOW = notable shift (schedule retraining), RED = significant
shift / target drift (retrain now). The thresholds are *counts of drifted features*, not shares.

```python
def engineer_features(df: pd.DataFrame, drop_date: bool = False) -> pd.DataFrame:
    df_feat = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_feat['date']):
        df_feat['date'] = pd.to_datetime(df_feat['date'])
    month = df_feat['date'].dt.month
    df_feat['month_sin'] = np.sin(2 * np.pi * month / 12)
    df_feat['month_cos'] = np.cos(2 * np.pi * month / 12)
    df_feat['is_weekend'] = (df_feat['date'].dt.weekday >= 5).astype(int)
    df_feat['school_day_enc'] = (df_feat['school_day'] == 'Y').astype(int)
    df_feat['holiday_enc'] = (df_feat['holiday'] == 'Y').astype(int)
    drop_cols = ['school_day', 'holiday']
    if drop_date:
        drop_cols.append('date')
    return df_feat.drop(columns=drop_cols, errors='ignore')
```

This is a **third copy** of the feature recipe (Stage 2, Stage 3, and the API each have their
own). The docstring is explicit about why it must match: drift detection has to compare
apples-to-apples, so if training cyclically encoded the month, the drift check must too, or it
would be comparing a raw-month distribution against an encoded one. Note the default here is
`drop_date=False` because drift detection wants to drop the date *inside* `generate_drift_report`.

```python
def generate_drift_report(reference_df, current_df) -> Report:
    report = Report(metrics=[
        DataDriftPreset(),
        TargetDriftPreset(),
        DataQualityPreset()
    ])
    ref_data = reference_df.drop(columns=['date'], errors='ignore')
    curr_data = current_df.drop(columns=['date'], errors='ignore')
    column_mapping = ColumnMapping(target=TARGET_COLUMN)
    report.run(reference_data=ref_data, current_data=curr_data, column_mapping=column_mapping)
    return report
```

Three presets run together: `DataDriftPreset` (per-feature distribution tests),
`TargetDriftPreset` (does the target `demand` distribution itself move), `DataQualityPreset`
(missing values, ranges). The docstring justifies separating target drift: feature drift without
target drift may not hurt the model, but target drift almost always does. The comment on line 108
flags a real trap: `ColumnMapping` must be the typed Evidently object — passing a plain dict
raises `AttributeError`. Under the hood Evidently uses the KS test for numerical features
(non-parametric, no distribution assumption) and Chi-squared for categoricals (docstring lines
90–96).

```python
def extract_drift_metrics(report: Report) -> Dict:
    """Extract drift metrics by identity rather than list position."""
    report_dict = report.as_dict()
    metrics = report_dict.get('metrics', [])

    data_metrics = [m for m in metrics if m.get('metric') == 'DatasetDriftMetric']
    drift_tables = [m for m in metrics if m.get('metric') == 'DataDriftTable']
    target_metrics = [
        m for m in metrics
        if m.get('metric') == 'ColumnDriftMetric'
        and m.get('result', {}).get('column_name') == TARGET_COLUMN
    ]
    # each list is asserted to have exactly one entry (raises otherwise) — omitted here
    ...
```

**This replaced a CRITICAL bug** (see `PHASE2_CRITICAL_REPAIR.md`). The original version read
the report **positionally** — `metrics[0]` assumed to be the data-drift result, `metrics[1]` the
target-drift result — and thresholded the target's raw `drift_score` at an arbitrary `> 0.5`
instead of using Evidently's own `drift_detected` flag. In the actual saved report, `metrics[1]`
is `DataDriftTable`, not the target result, so the old code silently read the wrong metric and
produced a false `target_drift: false`.

The corrected version finds each metric **by its `metric` name and, for the target, by
`column_name == 'demand'`** — order-independent, and raises loudly (rather than defaulting to a
wrong answer) if zero or more than one match is found. It also excludes the target column from
`MODEL_FEATURE_NAMES` when computing feature-level drift, so the feature count is 13 model inputs,
not 13 features + the target mixed together. On the corrected real run this produces
`n_drifted_features = 11` (of 13 model inputs, 84.6%) and `target_drift_detected = True`
(Wasserstein distance 0.2435 against a 0.1 threshold) — both asserted directly against the
committed `reports/drift_report_20260720_004220.json` by
`tests/test_drift_and_promotion.py::test_committed_evidently_report_extracts_target_drift_true`.

```python
def determine_drift_severity(n_drifted_features: int, target_drift: bool) -> Tuple[str, bool]:
    if n_drifted_features <= DRIFT_THRESHOLD_GREEN and not target_drift:
        severity, retrain_required = "GREEN", False
    elif n_drifted_features > DRIFT_THRESHOLD_RED and target_drift:
        severity, retrain_required = "RED", True
    else:
        severity, retrain_required = "YELLOW", True
    return severity, retrain_required
```

This truth table was also corrected as part of the leakage repair. The pre-repair version made
*any* target drift force YELLOW regardless of feature-drift count, and only reached RED when more
than five features drifted **without** target drift — the opposite of the intent documented in
its own comments ("RED = significant feature shift *and* target drift"). The corrected version
requires both conditions together for RED (`n_drifted_features > 5 AND target_drift`), matches the
documented intent, and is covered by a parametrized truth-table test in
`tests/test_drift_and_promotion.py`.

Traced on the real numbers (`n=11`, `target_drift=True`): GREEN needs `n <= 2 and not
target_drift` → false; RED needs `n > 5 and target_drift` → `11 > 5` and `True` → **true** →
**RED, retrain required**. The design intent (docstring) is to avoid overreacting to noise: one
feature drifting a little, with no target drift, should not trigger a full retrain.

```python
def save_reports(report, drift_info, severity, retrain_required) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    html_path = REPORTS_DIR / f'drift_report_{timestamp}.html'
    json_path = REPORTS_DIR / f'drift_report_{timestamp}.json'
    report.save_html(str(html_path))
    report.save_json(str(json_path))

    drift_status = {
        "timestamp": datetime.now().isoformat(),
        "drift_detected": drift_info['dataset_drift'],
        "severity": severity,
        "n_drifted_features": drift_info['n_drifted_features'],
        ...
        "retrain_required": retrain_required,
        "html_report_path": str(html_path),
        "json_report_path": str(json_path)
    }
    with open(DRIFT_STATUS_PATH, 'w') as f:
        json.dump(drift_status, f, indent=2)
```

Two audiences, two formats: a timestamped **HTML** report for a human to open and explore, and
**`drift_status.json`** — the minimal machine contract that Stage 4 reads. Timestamping the HTML
means every run is kept, building a drift history; `drift_status.json` is overwritten each run
because it represents "current state."

**Decisions made here:**
- Multi-level GREEN/YELLOW/RED → rejected a single boolean drift flag → trade-off: more nuanced,
  but the thresholds (2 and 5) are arbitrary constants needing tuning per dataset.
- Both HTML and JSON outputs → rejected JSON-only → trade-off: HTML costs render time but gives
  the human-readable artifact that sells the project in a demo.
- Reading the report **by metric identity** (`metric == 'DatasetDriftMetric'`, and for the target
  `metric == 'ColumnDriftMetric' and column_name == 'demand'`) → rejected positional indexing
  (the original, buggy approach) → trade-off: a few more lines, but immune to preset reordering
  and it raises loudly instead of silently reading the wrong metric.

**Gotchas / bugs (still open):**
- `from evidently.legacy.*` couples this file to Evidently's v0.7.x layout, yet `requirements.txt`
  pins `evidently>=0.2.0`. On an actual 0.2.0 install the `legacy` namespace does not exist and
  these imports `ImportError`. The floor in requirements is effectively wrong for this code —
  unfixed as of `PHASE2_CRITICAL_REPAIR.md` (M4).

**Fixed in the 2026-07-20 leakage repair (kept here for history):**
- `extract_drift_metrics` used to index `metrics[0]`/`metrics[1]` positionally and threshold the
  target's raw `drift_score` at an arbitrary `> 0.5` — see the corrected implementation above.
- The committed root-level `drift_status.json` used to contain a stale machine-specific absolute
  path from before the repo was moved to its current location. The current `drift_status.json`
  contains only relative paths (`reports\drift_report_...`). The old, leakage-contaminated run —
  including its stale absolute paths — is preserved unmodified for audit history under
  `outputs/invalidated_target_leakage_run/`.

---

## `src/pipeline/4_retrain.py`

**What it is (plain English + analogy):** The apprentice and the exam invigilator combined. If
the drift memo says "act," it amends (warm-starts) the senior's rulebook on 90 days of 2020 data,
then makes both the old (parent) and amended (child) book sit a blind exam on a hold-out month.
The child is promoted only if it scores at least 5% better; otherwise the parent stays in
production. This is the "self-healing" stage.

**Where it sits:** Stage 4. Reads `drift_status.json` (gate), `models/base_model.json` (parent),
and `data/current/production_stream.csv`. Writes `models/production_model.json` and
`models/production_metadata.json` (the API's inputs), and a `child_model_covid_adaptation`
MLflow run.

**Full annotated code:**

```python
FINETUNE_END_DATE = '2020-03-31'
VALIDATION_END_DATE = '2020-04-30'

FINETUNE_PARAMS = {
    'objective': 'reg:squarederror',
    'max_depth': 6,
    'learning_rate': 0.01,
    'subsample': 0.9,
    'colsample_bytree': 0.9,
    'min_child_weight': 3,
    'random_state': 42,
    'tree_method': 'hist',
    'eval_metric': 'mae'
}
FINETUNE_NUM_BOOST_ROUND = 50
IMPROVEMENT_THRESHOLD = 5.0
```

Three date windows carve up 2020: Q1 (≤2020-03-31) for fine-tuning, April for validation, May
onward as untouched hold-out. The fine-tune learning rate is `0.01` — **five times lower** than
the base model's `0.05`. The comment (line 35) explains why: a conservative LR prevents
*catastrophic forgetting*, so the new COVID rounds nudge the model rather than overwriting five
years of pre-COVID structure. `FINETUNE_NUM_BOOST_ROUND = 50` adds only 50 new boosting rounds on
top of the base model's ~200. `IMPROVEMENT_THRESHOLD = 5.0` is the promotion bar: the comment
(line 50) says 5% avoids deploying marginal gains that could be sampling noise.

```python
def check_drift_status() -> bool:
    if not DRIFT_STATUS_PATH.exists():
        logger.warning(f"Drift status file not found ... — assuming retraining required")
        return True
    with open(DRIFT_STATUS_PATH, 'r') as f:
        drift_status = json.load(f)
    retrain_required = drift_status.get('retrain_required', False)
    return retrain_required
```

The gate. If `drift_status.json` is missing it defaults to `True` ("retrain") — a fail-safe
choice: better to retrain unnecessarily than to skip a needed retrain because a file was absent.
If the file exists, it honors `retrain_required` (default `False` if the key is missing).

```python
def load_2020_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(CURRENT_DATA_PATH, parse_dates=['date'])
    df_feat = engineer_features(df, drop_date=False)
    finetune_df = df_feat[df_feat['date'] <= FINETUNE_END_DATE].copy().drop(columns=['date'])
    validation_df = df_feat[
        (df_feat['date'] > FINETUNE_END_DATE) & (df_feat['date'] <= VALIDATION_END_DATE)
    ].copy().drop(columns=['date'])
    holdout_df = df_feat[df_feat['date'] > VALIDATION_END_DATE].copy().drop(columns=['date'])
    return finetune_df, validation_df, holdout_df
```

Three non-overlapping time windows. The hold-out (May+) is sacred: it is never used in training
or early stopping, so the parent-vs-child comparison is unbiased. This is its own (fourth) copy
of `engineer_features` — see Gotchas about the duplication across files.

```python
def finetune_model(base_model, finetune_df, validation_df) -> xgb.Booster:
    X_finetune = finetune_df.drop(columns=['demand'])
    y_finetune = finetune_df['demand']
    X_val = validation_df.drop(columns=['demand'])
    y_val = validation_df['demand']

    dtrain = xgb.DMatrix(X_finetune, label=y_finetune, feature_names=list(X_finetune.columns))
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=list(X_finetune.columns))
    evals = [(dtrain, 'finetune'), (dval, 'validation')]

    evals_result = {}
    child_model = xgb.train(
        params=FINETUNE_PARAMS,
        dtrain=dtrain,
        num_boost_round=FINETUNE_NUM_BOOST_ROUND,
        xgb_model=base_model,  # warm-start from parent weights
        evals=evals,
        early_stopping_rounds=10,
        evals_result=evals_result,
        verbose_eval=5
    )
    return child_model
```

`xgb_model=base_model` is the **entire trick** that makes this transfer learning rather than
training from scratch. XGBoost continues adding trees on top of the already-trained ensemble, so
the child inherits all the parent's learned structure and only learns the *delta* introduced by
90 days of COVID data. The docstring states the payoff: preserve five years of pre-COVID patterns
while adapting with just 90 days. `early_stopping_rounds=10` is tighter than the base model's 20
because there are far fewer fine-tune rounds (50) to work with.

```python
def evaluate_on_holdout(model, holdout_df, model_name="Model") -> Dict[str, float]:
    X_holdout = holdout_df.drop(columns=['demand'])
    y_holdout = holdout_df['demand']
    dmatrix = xgb.DMatrix(X_holdout, feature_names=list(X_holdout.columns))
    y_pred = model.predict(dmatrix)
    metrics = {
        'mae': mean_absolute_error(y_holdout, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_holdout, y_pred)),
        'r2': r2_score(y_holdout, y_pred)
    }
    return metrics
```

Both parent and child are scored with the *same* function on the *same* hold-out, so the
comparison is fair. (Only MAE/RMSE/R² here — no MAPE, unlike Stage 2.)

```python
def compare_and_select(parent_metrics, child_metrics) -> Tuple[str, float, bool]:
    parent_mae = parent_metrics['mae']
    child_mae = child_metrics['mae']
    improvement_pct = ((parent_mae - child_mae) / parent_mae) * 100

    if improvement_pct >= IMPROVEMENT_THRESHOLD:
        return "CHILD", improvement_pct, True
    elif improvement_pct > 0:
        return "PARENT", improvement_pct, False
    else:
        return "PARENT", improvement_pct, False
```

The promotion rule. `improvement_pct` is the relative MAE reduction. Three outcomes: ≥5% → deploy
child; between 0% and 5% → keep parent (the gain is real but too small to trust over noise);
≤0% → keep parent (child is worse). On the corrected leakage-free run: parent hold-out MAE
`5,789.13`, child hold-out MAE `4,006.91`, improvement `30.79%` → the first branch fired →
**CHILD promoted**. This is the documented, correct behavior, and it is why
`production_metadata.json` says `"deployed_model": "child"`,
`"model_version": "v2.0_covid_adapted"`. (The pre-repair, leakage-contaminated run had produced a
different, much smaller improvement that fell in the middle branch and retained the parent — see
`PHASE2_CRITICAL_REPAIR.md` for why that number was never trustworthy in the first place.)

```python
def deploy_model(base_model, child_model, deploy_child) -> None:
    if deploy_child:
        child_model.save_model(str(PRODUCTION_MODEL_PATH))
        child_model.save_model(str(CHILD_MODEL_PATH))
    else:
        shutil.copy(BASE_MODEL_PATH, PRODUCTION_MODEL_PATH)

    metadata = {
        'model_version': 'v2.0_covid_adapted' if deploy_child else 'v1.0_baseline',
        'deployed_at': datetime.now().isoformat(),
        'deployed_model': 'child' if deploy_child else 'parent',
        'parent_model_path': str(BASE_MODEL_PATH),
        'child_model_path': str(CHILD_MODEL_PATH) if deploy_child else None
    }
    metadata_path = MODELS_DIR / 'production_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
```

When the child wins it is written twice — to both `production_model.json` (what the API serves)
and `child_model.json` (an archival copy). When the parent wins, the base model file is *copied*
to the production path with `shutil.copy`, so `production_model.json` always exists regardless of
the decision — the API never has to know which model won. The version string flips to
`v2.0_covid_adapted` only on a child deploy; the real metadata shows `v1.0_baseline` with
`child_model_path: null`, confirming the parent path executed.

```python
def main():
    if not check_drift_status():
        logger.info("Retraining not required. Exiting.")
        return
    base_model = load_base_model()
    finetune_df, validation_df, holdout_df = load_2020_data()
    child_model = finetune_model(base_model, finetune_df, validation_df)
    parent_metrics = evaluate_on_holdout(base_model, holdout_df, "Parent")
    child_metrics = evaluate_on_holdout(child_model, holdout_df, "Child")
    selected, improvement_pct, deploy_child = compare_and_select(parent_metrics, child_metrics)
    plot_comparison(parent_metrics, child_metrics, REPORTS_DIR / 'parent_vs_child_comparison.png')
    deploy_model(base_model, child_model, deploy_child)
    log_to_mlflow(child_model, parent_metrics, child_metrics, improvement_pct, deploy_child)
```

The `[1/8]…[8/8]` orchestration. The early `return` when drift isn't required is the self-healing
system's "do nothing" path. Note `log_to_mlflow` always logs the *child* model even when the
parent is deployed — so MLflow records the experiment that was run, while `production_metadata.json`
records the deployment decision. Those are two different facts and the code keeps them separate.

**Decisions made here:**
- Warm-start fine-tuning (`xgb_model=`) → rejected full retrain from scratch → trade-off: far
  cheaper and preserves prior knowledge, but the child can only *extend* the parent, never
  restructure it; if COVID needed a fundamentally different tree, this can't express it.
- Lower LR 0.01 for fine-tune → rejected reusing 0.05 → trade-off: gentler adaptation, less
  forgetting, but slower to move if the shift is large.
- 5% promotion gate → rejected "deploy any improvement" → trade-off: protects production from
  noise-driven churn, but can reject a genuine-but-small improvement below the gate. On the
  corrected leakage-free run the child cleared the gate comfortably (30.79% ≥ 5.0%) and was
  promoted; the gate's cost — discarding a smaller-but-real gain — was not paid this run.

**Gotchas / bugs:**
- The two `else`/`elif` branches in `compare_and_select` return identical tuples — both keep the
  parent. The split exists only for the log message ("retain" vs "reject"); functionally they are
  the same path.
- `engineer_features` here is a fourth near-duplicate of the same logic (Stages 2, 3, 4 and the
  API). Any change to the recipe must be made in four places or predictions silently diverge.
- `warnings.filterwarnings('ignore')` (line 11) again hides all warnings module-wide.

---

## `src/api/app.py`

**What it is (plain English + analogy):** The front desk. A FastAPI service that loads the
winning model once into memory and answers demand-forecast questions over HTTP, with strict input
validation and health/info endpoints for orchestrators. The hard rule it enforces: the feature
vector it builds must be byte-for-byte the same recipe and order as training, or every answer is
quietly wrong.

**Where it sits:** Serving layer, a separate process from the pipeline. Reads
`models/production_model.json` and `models/production_metadata.json` (Stage 4's outputs). Run by
`uvicorn src.api.app:app` (locally or via the Dockerfile). Imports FastAPI, pydantic, xgboost.

**Full annotated code (post-repair — corrected 2026-07-20, see `PHASE2_CRITICAL_REPAIR.md`):**

```python
class PredictionRequest(BaseModel):
    date: str = Field(..., description="Date in YYYY-MM-DD format")
    min_temperature: float = Field(..., ge=-50, le=60, description="Min temperature (°C)")
    max_temperature: float = Field(..., ge=-50, le=60, description="Max temperature (°C)")
    solar_exposure: float = Field(..., ge=0, description="Solar exposure")
    rainfall: float = Field(..., ge=0, description="Rainfall (mm)")
    school_day: str = Field(..., description="School day flag (Y/N)")
    holiday: str = Field(..., description="Holiday flag (Y/N)")

    # Market fields are required: serving must never invent prediction-time values.
    RRP: float = Field(..., description="Regional Reference Price")
    RRP_positive: float = Field(..., ge=0, description="Mean positive price")
    RRP_negative: float = Field(..., le=0, description="Mean negative price")
    frac_at_neg_RRP: float = Field(..., ge=0, le=1)
```

This schema is the single biggest behavioral change from the pre-repair version. The old schema
had *six* pricing/leaked fields, all `Optional` with fabricated defaults (`demand_pos_RRP=100000.0`
among them) — two of those six were literally the leakage columns `demand_pos_RRP`/
`demand_neg_RRP`, so the old API was quietly asking callers for the answer and defaulting to a
guess when they didn't provide it. The corrected schema has **10 required fields, no leaked
columns, no defaults for market data**: if a caller doesn't have real `RRP`/`RRP_positive`/
`RRP_negative`/`frac_at_neg_RRP` values, the request is rejected with 422 rather than silently
substituting a number that could bias the prediction. The bound `ge=-50, le=60` on temperatures
and `ge=0` on rainfall/solar encode physical plausibility; `RRP_negative` is bounded `le=0` because
it is defined as a mean of negative prices.

```python
    @field_validator('date')
    @classmethod
    def validate_date(cls, v):
        try:
            datetime.strptime(v, '%Y-%m-%d')
            return v
        except ValueError:
            raise ValueError("Date must be in YYYY-MM-DD format")

    @field_validator('school_day', 'holiday')
    @classmethod
    def validate_binary(cls, v):
        if v not in ['Y', 'N']:
            raise ValueError("Must be 'Y' or 'N'")
        return v

    @model_validator(mode='after')
    def validate_temperature_range(self):
        if self.min_temperature > self.max_temperature:
            raise ValueError("min_temperature must not exceed max_temperature")
        return self
```

Custom validators catch what `Field` constraints can't: that the date string actually parses (so
`2021-02-29` is rejected, not silently mishandled), that the binary flags are exactly `Y`/`N`, and
— new in the repair — a cross-field check that `min_temperature` never exceeds `max_temperature`.
These use Pydantic v2's `@field_validator`/`@model_validator` (the v1 `@validator` idiom is gone,
so there's no more version-mismatch warning against `requirements.txt`'s `pydantic>=2.0.0` floor).

```python
from src.features import MODEL_FEATURE_NAMES, build_feature_frame

class ModelManager:
    def __init__(self):
        self.model: Optional[xgb.Booster] = None
        self.model_version: Optional[str] = None
        self.loaded_at: Optional[str] = None
        self.feature_names = list(MODEL_FEATURE_NAMES)
```

The **singleton model manager**, unchanged in spirit (loading XGBoost on every request would add
~500ms latency, so the model loads once at startup and is reused), but `feature_names` is no
longer a hardcoded 15-item list living only in this file — it's imported from the same
`src.features.MODEL_FEATURE_NAMES` tuple that training and drift detection use, so there is exactly
one place that defines the 13-feature order, not a fifth hand-maintained copy.

```python
    def load_model(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Production model not found: {model_path}")
        self.model = xgb.Booster()
        self.model.load_model(str(model_path))
        if self.model.feature_names != self.feature_names:
            actual = self.model.feature_names
            self.model = None
            raise RuntimeError(
                f"Model feature contract mismatch: expected {self.feature_names}, got {actual}"
            )
        ...

    def predict(self, features: np.ndarray) -> float:
        if not self.is_loaded():
            raise ValueError("Model not loaded")
        dmatrix = xgb.DMatrix([features], feature_names=self.feature_names)
        prediction = self.model.predict(dmatrix)[0]
        return max(0.0, float(prediction))  # demand cannot be negative
```

New in the repair: `load_model` now **refuses to load** a model whose saved `feature_names` don't
exactly match `src.features.MODEL_FEATURE_NAMES`, instead of silently loading a mismatched model
and producing wrong predictions later. `predict` still clamps to 0 because negative electricity
demand is physically impossible.

```python
def request_to_feature_array(request: PredictionRequest) -> np.ndarray:
    """Apply the shared production feature contract to one API request."""
    return build_feature_frame(pd.DataFrame([request.model_dump()])).to_numpy(dtype=float)[0]
```

This is the fix for what used to be "the serving-side fifth copy of the feature recipe, and the
most dangerous one": there is no longer a hand-written, positional `np.array([...])` in this file
at all. The request is converted to a one-row DataFrame and run through the exact same
`build_feature_frame` function that training and drift detection call — training uses pandas
DataFrames, serving now uses the same pandas DataFrame path, not a parallel numpy reimplementation.
They can no longer drift apart by accident because they are, literally, the same function.

```python
@app.on_event("startup")
async def startup_event():
    """Load once at startup while keeping readiness endpoints available on failure."""
    try:
        model_manager.load_model(PRODUCTION_MODEL_PATH)
        logger.info("[OK] Application startup complete")
    except Exception as e:
        logger.error(f"Startup failed — model could not be loaded: {str(e)}")
```

Startup no longer re-raises on failure — the app still comes up, but `/health` and `/predict` will
correctly report 503 until a valid model is loaded, rather than the whole process refusing to
start. (`@app.on_event("startup")` is still the older FastAPI lifecycle hook; modern FastAPI
prefers a `lifespan` handler — deprecated but functional.)

```python
@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    try:
        if not model_manager.is_loaded():
            raise HTTPException(status_code=503, detail="Model not loaded")
        features = request_to_feature_array(request)
        if len(features) != len(model_manager.feature_names):
            raise HTTPException(status_code=500, detail=f"Feature count mismatch: ...")
        prediction = model_manager.predict(features)
        return PredictionResponse(
            predicted_demand=round(prediction, 2),
            model_version=model_manager.model_version,
            timestamp=datetime.now(timezone.utc).isoformat(),
            features_used=len(features)
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
```

Same defensive shape as before (length check, re-raise deliberate `HTTPException`s untouched, wrap
only unexpected exceptions), now calling `request_to_feature_array` instead of the old hand-rolled
`engineer_features`. Reproduced locally against the real committed `models/production_model.json`:
`predicted_demand: 118289.23`, `model_version: v2.0_covid_adapted`, `features_used: 13`.

```python
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    if not model_manager.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    return HealthResponse(status="healthy", model_loaded=True, ...)
```

`/health` still returns **503** when the model isn't loaded, so a load balancer or Kubernetes never
routes traffic to an unready instance. `/info` (same pattern) returns the version, load time, and
full 13-name feature list for debugging.

```python
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled error: {str(exc)}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
```

Fixed in the repair: this now returns a real `JSONResponse` with an explicit `status_code=500`,
instead of the old plain `dict` that couldn't set a non-200 status and risked a secondary handler
failure on a truly unhandled error.

**Decisions made here:**
- Singleton in-memory model → rejected per-request load → trade-off: ~500ms saved per call, but a
  model update requires a process restart to take effect.
- Shared `src.features.build_feature_frame` for the API's feature vector → rejected a hand-rolled,
  positional array builder (the pre-repair approach) → trade-off: one more import, but the API can
  no longer silently diverge from training's feature recipe.
- Pydantic validation at the edge, all market fields required → rejected optional pricing fields
  with fabricated defaults (the pre-repair approach) → trade-off: callers without real market data
  now get a 422 instead of a biased guess — the correct trade for a forecasting API.

**Gotchas / bugs (still open):**
- `@app.on_event("startup")` is FastAPI's deprecated lifecycle hook; a `lifespan` context manager
  is the modern replacement. Still functional, just emits a `DeprecationWarning`.

---

## `tests/test_feature_engineering.py` — removed

This file no longer exists. It was a "spec for the math, not for the code": it re-implemented
cyclic-month encoding and the feature list locally instead of importing `src/`, so its tests
(including a literal `CANONICAL_FEATURES == CANONICAL_FEATURES` tautology) passed regardless of
whether the production code was correct. It was removed in the 2026-07-20 repair and replaced by
`tests/test_feature_contract.py`, `tests/test_paths_and_splits.py`,
`tests/test_drift_and_promotion.py`, and `tests/test_api.py` — all of which import the real
`src.features`, `src.paths`, `src.pipeline.*`, and `src.api.app` modules directly. See
`PHASE2_CRITICAL_REPAIR.md` for the full before/after test inventory.

```python
def compute_cyclic_month(month: int) -> tuple:
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    return month_sin, month_cos

def cyclic_distance(month1: int, month2: int) -> float:
    sin1, cos1 = compute_cyclic_month(month1)
    sin2, cos2 = compute_cyclic_month(month2)
    return np.sqrt((sin1 - sin2) ** 2 + (cos1 - cos2) ** 2)
```

These helpers re-derive the encoding from `2_train_base.py` rather than importing it. `cyclic_distance`
is Euclidean distance in `(sin, cos)` space — the tool used to *prove* that December and January
are close on the circle.

```python
class TestCyclicEncoding:
    def test_december_january_proximity(self):
        dec_jan = cyclic_distance(12, 1)
        jan_jun = cyclic_distance(1, 6)
        assert dec_jan < jan_jun, (...)
        assert dec_jan < 1.0, f"Dec-Jan distance too large: {dec_jan:.4f}"

    def test_opposite_months_are_far(self):
        assert cyclic_distance(1, 7) > cyclic_distance(1, 2)

    def test_cyclic_symmetry(self):
        assert np.isclose(cyclic_distance(12, 1), cyclic_distance(1, 12), rtol=1e-10)

    def test_all_months_unique(self):
        encodings = [compute_cyclic_month(m) for m in range(1, 13)]
        for i in range(12):
            for j in range(i + 1, 12):
                ...
                assert not (np.isclose(sin1, sin2) and np.isclose(cos1, cos2))

    def test_cyclic_values_in_range(self):
        for month in range(1, 13):
            sin_val, cos_val = compute_cyclic_month(month)
            assert -1 <= sin_val <= 1 and -1 <= cos_val <= 1
```

These are genuinely good property tests: Dec–Jan must be closer than Jan–Jun (calendar adjacency
preserved); opposite seasons (Jan vs Jul) must be far; the distance must be symmetric; all 12
months must map to *distinct* points (proving why both sin and cos are needed — sin alone
collapses pairs); and every value must stay in `[-1, 1]`. If any failed, the encoding would be
broken in a way that would quietly degrade the model.

```python
class TestDateParsing:
    def test_leap_year_february_29(self):
        date_obj = datetime.strptime("2020-02-29", '%Y-%m-%d')
        assert date_obj.month == 2
        ...
    def test_invalid_date_raises_error(self):
        invalid_dates = ["2021-02-29", "2020-13-01", "2020-04-31"]
        for invalid_date in invalid_dates:
            with pytest.raises(ValueError):
                datetime.strptime(invalid_date, '%Y-%m-%d')
    def test_weekend_detection(self):
        cases = [("2020-01-04", 1), ("2020-01-05", 1), ("2020-01-06", 0), ("2020-01-10", 0)]
        for date_str, expected in cases:
            is_weekend = 1 if datetime.strptime(date_str, '%Y-%m-%d').weekday() >= 5 else 0
            assert is_weekend == expected
```

These matter because 2020 (the COVID year the whole project is about) *was* a leap year, so Feb 29
must parse. The invalid-date test pins down that `2021-02-29` (not a leap year), month 13, and
April 31 all raise — guarding the API's `validate_date`. The weekend test hardcodes known
Saturdays/Sundays/weekdays to lock the `weekday() >= 5` convention.

```python
class TestFeatureConsistency:
    CANONICAL_FEATURES = [ ... 15 names ... ]

    def test_feature_count(self):
        assert len(self.CANONICAL_FEATURES) == 15

    def test_feature_order_training_vs_serving(self):
        training_order = self.CANONICAL_FEATURES
        serving_order = self.CANONICAL_FEATURES
        assert training_order == serving_order
```

`CANONICAL_FEATURES` documents the 15-feature contract, and `test_feature_count` asserts exactly
15. But `test_feature_order_training_vs_serving` compares the list **to itself** (both variables
point at the same `CANONICAL_FEATURES`), so it can never fail — see Gotchas. The *intent* is to
guard the training/serving order match; the implementation doesn't actually reach into either file.

```python
class TestProductionReadiness:
    def test_numerical_stability(self):
        for month in range(1, 13):
            sin_val, cos_val = compute_cyclic_month(month)
            identity = sin_val ** 2 + cos_val ** 2
            assert np.isclose(identity, 1.0, rtol=1e-10)
```

A neat invariant: `sin² + cos² == 1` (Pythagorean identity) for every month — a violation would
signal a numerical precision bug in the encoding.

**Decisions made here:**
- Property-based assertions on the encoding → rejected golden-value snapshot tests → trade-off:
  tests the *meaning* (adjacency, uniqueness) rather than brittle exact floats.

**Gotchas / bugs:**
- `test_feature_order_training_vs_serving` (lines 172–174) asserts `CANONICAL_FEATURES ==
  CANONICAL_FEATURES` — a tautology that passes unconditionally. It does **not** import the real
  `feature_names` from `app.py` or the training script, so the very drift it claims to guard
  against (serving order ≠ training order) would go undetected.
- `test_categorical_encoding_consistency` (lines 179–180) asserts literal constants
  (`(1 if 'Y'=='Y' else 0) == 1`) — it tests Python, not the project code.
- The file appends `src/` to `sys.path` (line 16) but imports nothing from it; no production
  function is exercised end to end. Coverage of `src/` from these tests is effectively zero.
- The tests are unmarked, yet `pytest.ini` declares markers under `--strict-markers`, so
  `run_tests.py --unit` (which adds `-m unit`) would select zero tests.

---

## `validate_setup.py`

**What it is (plain English + analogy):** The pre-flight checklist. Before you run the pipeline,
it confirms the Python version, that every required package imports, that the raw CSV exists, and
that the expected folders and scripts are present.

**Where it sits:** Repo root. Called by `run_pipeline.py`'s `validate_environment()` as a
subprocess; also runnable standalone. Imports `REPO_ROOT`/`RAW_DATA_PATH` from `src.paths` (fixed
in the repair — it used to compute its own, now-wrong `Path(__file__).parent`), plus stdlib and a
lazy pandas import.

**Full annotated code (post-repair):**

```python
from src.paths import RAW_DATA_PATH, REPO_ROOT

def check_dependencies():
    required_packages = {
        'pandas': 'Data manipulation', 'numpy': 'Numerical computing',
        'xgboost': 'Gradient boosting', 'mlflow': 'Experiment tracking',
        'sklearn': 'Machine learning utilities', 'evidently': 'Drift detection',
        'fastapi': 'API framework', 'uvicorn': 'ASGI server',
        'matplotlib': 'Visualization', 'seaborn': 'Statistical visualization',
        'pydantic': 'Data validation'
    }
    all_installed = True
    for package, description in required_packages.items():
        try:
            __import__(package)
            print(f"  ✓ {package:15s} - {description}")
        except ImportError:
            print(f"  ✗ {package:15s} - MISSING! ({description})")
            all_installed = False
    return all_installed
```

`__import__(package)` attempts a real import so the check reflects what's actually installed, not
what's listed in a requirements file. Note it checks `sklearn` (the import name) rather than
`scikit-learn` (the pip name) — correct, because that's the name `import` uses. Reproduced in this
machine's default environment: `mlflow` and `evidently` reported MISSING (they aren't installed
outside a dedicated environment), everything else reported present.

```python
def check_scripts():
    base_dir = REPO_ROOT
    required_scripts = [
        'src/pipeline/1_process_data.py', 'src/pipeline/2_train_base.py',
        'src/pipeline/3_detect_drift.py', 'src/pipeline/4_retrain.py', 'src/api/app.py'
    ]
    for script in required_scripts:
        script_path = base_dir / script
        if script_path.exists():
            ...
        else:
            print(f"  ✗ {script:30s} - MISSING!")
            all_exist = False
    return all_exist
```

Fixed in the repair: this used to check the old flat layout (`src/1_process_data.py`, `src/app.py`)
against `Path(__file__).parent`, which reported all five scripts MISSING and made
`run_pipeline.py` abort before running anything unless you passed `--skip-validation`. It now
checks the real `src/pipeline/`/`src/api/` paths against the canonical `REPO_ROOT`.

```python
def main():
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Data File", check_data_file),
        ("Folder Structure", check_folder_structure),
        ("Pipeline Scripts", check_scripts)
    ]
    results = []
    for name, check_func in checks:
        try:
            results.append((name, check_func()))
        except Exception as e:
            results.append((name, False))
    all_passed = all(result for _, result in results)
    ...
    return 0 if all_passed else 1
```

Each check runs in its own try/except so one crashing check doesn't abort the rest; the exit code
is 0 only if *every* check passed. That exit code is what `run_pipeline.py` keys off to decide
whether to proceed.

**Decisions made here:**
- Live `__import__` checks → rejected parsing `requirements.txt` → trade-off: reflects reality,
  but only catches presence, not version compatibility (the evidently/pydantic version-floor
  mismatch, `PHASE2_CRITICAL_REPAIR.md` M4, still slips through).

**Gotchas / bugs (still open):**
- Uses Unicode `✓`/`✗`/`⚠️` in print statements. This did not raise `UnicodeEncodeError` when
  re-run in a PowerShell session during the 2026-07 doc repair, but the console encoding this
  depends on is not something the script controls — treat "prints ✓/✗ cleanly" as
  environment-dependent, not guaranteed, especially on `cmd.exe` with a non-UTF-8 code page.

---

## `run_pipeline.py`

**What it is (plain English + analogy):** The conductor. It runs the four pipeline stages in
order as separate Python processes, stopping the moment one fails, with colored console output and
a final "next steps" summary.

**Where it sits:** Repo root, top-level entry point. Calls `validate_setup.py` and the four
`src/pipeline/*.py` scripts via `subprocess`. Depends on nothing in `src/` directly — it shells out.

**Full annotated code:**

```python
def run_script(script_path: Path, description: str) -> bool:
    try:
        subprocess.run([sys.executable, str(script_path)], check=True, text=True)
        print_success(f"{description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print_error(f"{description} failed with exit code {e.returncode}")
        return False
    except Exception as e:
        print_error(f"Unexpected error in {description}: {str(e)}")
        return False
```

Each stage runs with `sys.executable` (the *current* interpreter, so it respects the active
conda/venv) and `check=True` so a non-zero exit raises `CalledProcessError`. Running each stage as
a **subprocess** rather than importing it is deliberate: the stages were written as standalone
scripts with module-level side effects (logging config, `mkdir`, `np.random.seed`), and isolating
them in separate processes avoids those side effects colliding.

```python
from src.paths import REPO_ROOT

def run_pipeline(skip_validation: bool = False) -> bool:
    start_time = datetime.now()
    base_dir = REPO_ROOT
    if not skip_validation:
        if not validate_environment(base_dir):
            return False
    stages = [
        {'script': base_dir / 'src' / 'pipeline' / '1_process_data.py', 'description': 'Data Processing', 'step': 1},
        {'script': base_dir / 'src' / 'pipeline' / '2_train_base.py',   'description': 'Base Model Training', 'step': 2},
        {'script': base_dir / 'src' / 'pipeline' / '3_detect_drift.py', 'description': 'Drift Detection', 'step': 3},
        {'script': base_dir / 'src' / 'pipeline' / '4_retrain.py',      'description': 'Self-Healing Retraining', 'step': 4},
    ]
    for stage in stages:
        if not stage['script'].exists():
            return False
        if not run_script(stage['script'], stage['description']):
            print_error(f"Pipeline aborted at stage {stage['step']}")
            return False
```

`base_dir` is now `REPO_ROOT` from `src.paths` (fixed in the repair — it used to be
`Path(__file__).parent`, which happened to be correct here only because this file itself lives at
the repo root). The loop is fail-stop: any stage returning False aborts the whole run, because each
stage's output is the next stage's input — there is no point continuing past a failure.

```python
class Colors:
    HEADER = '\033[95m'
    ...
```

ANSI escape codes for colored output. On a modern Windows Terminal these render; on older `cmd.exe`
they may print literally — cosmetic only.

**Decisions made here:**
- Subprocess-per-stage → rejected importing and calling `main()` → trade-off: clean isolation of
  module side effects and accurate per-stage exit codes, but no in-process data passing (everything
  goes through files) and higher process-spawn overhead.

**Gotchas / bugs:**
- `validate_setup.py`'s `check_scripts` used to fail on the current layout, forcing
  `--skip-validation` as the practical default invocation. That check was corrected in the
  2026-07-20 repair (see the `validate_setup.py` section above), so `python run_pipeline.py`
  without `--skip-validation` should now pass validation in an environment with all dependencies
  installed — not independently re-verified end to end in this documentation pass.

---

## `run_tests.py`

**What it is (plain English + analogy):** A thin, friendly wrapper around `pytest` — it builds the
command line from flags (`--unit`, `--coverage`, `--verbose`, `--markers`) and prints a tidy
pass/fail banner.

**Where it sits:** Repo root. Shells out to `python -m pytest tests/`. Independent of `src/`.

**Full annotated code:**

```python
def run_tests(args):
    cmd = [sys.executable, "-m", "pytest"]
    cmd.append("tests/")
    if args.verbose:
        cmd.append("-vv")
    else:
        cmd.append("-v")
    if args.unit:
        cmd.extend(["-m", "unit"])
    if args.coverage:
        cmd.extend(["--cov=src", "--cov-report=html", "--cov-report=term"])
    if args.markers:
        cmd.append("--markers")
    cmd.append("--color=yes")
    result = subprocess.run(cmd)
    return result.returncode
```

`python -m pytest` (not bare `pytest`) guarantees it uses the pytest in the active interpreter.
`--cov=src` measures coverage of the `src/` package — which, given the tests import nothing from
`src/`, would report near-zero real coverage.

```python
def main():
    parser = argparse.ArgumentParser(...)
    ...
    try:
        import pytest
    except ImportError:
        print("Error: pytest not installed")
        return 1
    exit_code = run_tests(args)
    if exit_code == 0:
        print("[SUCCESS] All tests passed!")
    else:
        print("[FAILED] Some tests failed")
    return exit_code
```

It checks pytest is importable before running and gives an actionable install hint if not. ASCII
`[SUCCESS]`/`[FAILED]` banners (no Unicode) — consistent with the Windows-console caution seen
elsewhere.

**Decisions made here:**
- Wrapper over raw `pytest` → rejected documenting pytest flags in the README → trade-off:
  discoverable `--coverage`/`--unit` switches, at the cost of a layer that can drift from pytest.

**Gotchas / bugs:**
- `--unit` adds `-m unit`, but no test carries the `unit` marker, so this flag selects zero tests
  (and with `--strict-markers` from `pytest.ini`, the marker is at least registered so it won't
  error — it just matches nothing).

---

## `requirements.txt` and `requirements-dev.txt`

**What it is:** The dependency manifests. `requirements.txt` is runtime; `requirements-dev.txt`
layers test tools on top.

**Where it sits:** Repo root. `requirements.txt` is what the Dockerfile installs.

**Full content:**

```
pandas>=1.5.0
numpy>=1.23.0
xgboost>=1.7.0
scikit-learn>=1.2.0
mlflow>=2.3.0
evidently>=0.2.0
fastapi>=0.100.0
uvicorn[standard]>=0.22.0
pydantic>=2.0.0
matplotlib>=3.6.0
seaborn>=0.12.0
python-multipart>=0.0.6
```

```
-r requirements.txt
pytest>=7.4.0
pytest-cov>=4.1.0
```

All lower-bound (`>=`) pins, so a fresh install gets the newest compatible versions. `uvicorn[standard]`
pulls the performance extras (uvloop/httptools where available). `python-multipart` is FastAPI's
form-parsing dependency. `requirements-dev.txt` includes the runtime file with `-r` and adds
pytest + coverage.

**Decisions made here:**
- Floor-only version pins → rejected exact `==` pins / a lockfile → trade-off: easy upgrades, but
  no reproducibility guarantee, which is how the evidently/pydantic API mismatches below arise.

**Gotchas / bugs:**
- `evidently>=0.2.0` is inconsistent with `3_detect_drift.py`, which imports `evidently.legacy.*`
  (a v0.7.x-era namespace). Installing the floor (0.2.0) would break the import. The real floor
  needed is ~0.7.x.
- `pydantic>=2.0.0` is satisfiable, but `app.py` uses pydantic v1 idioms (`@validator`,
  `schema_extra`) that are deprecated under v2.

---

## `pytest.ini`

**What it is:** Pytest's configuration — test discovery patterns, default flags, and the declared
marker vocabulary.

**Full content:**

```ini
[pytest]
python_files = test_*.py
python_classes = Test*
python_functions = test_*
testpaths = tests
addopts =
    -v
    --tb=short
    --strict-markers
    --color=yes
log_cli = false
log_cli_level = INFO
markers =
    unit: Unit tests for isolated functions
    integration: Integration tests for pipeline stages
    slow: Tests that take longer to run
    systems_thinking: Tests that validate systems thinking concepts
```

`testpaths = tests` scopes discovery. `--strict-markers` makes any *unregistered* marker an error,
which is why all four markers are declared even though no test uses them — it's a guardrail against
typo'd markers. `--tb=short` keeps tracebacks readable.

**Gotchas / bugs:**
- The four markers are declared but **never applied** to any test. They exist as intent; combined
  with `run_tests.py --unit`, the consequence is a silent zero-test selection.

---

## `Dockerfile`

**What it is (plain English + analogy):** The shipping container blueprint. A two-stage build:
stage one compiles/installs the Python deps with build tools; stage two copies only the installed
packages and the API into a slim runtime image, runs as a non-root user, and exposes a health
check.

**Where it sits:** Repo root. Built by `docker-compose.yml` and the `docker-build.*` scripts.
Bakes in `models/` and `data/reference/`.

**Full annotated code:**

```dockerfile
FROM python:3.11-slim AS builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt
```

The **builder** stage installs `gcc`/`g++` because some wheels (xgboost, numpy build paths) may
need compilation, and installs everything under `--prefix=/install` so the entire dependency tree
sits in one copyable directory. `--no-cache-dir` and deleting apt lists keep the layer small.

```dockerfile
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/install/bin:${PATH}" \
    PYTHONPATH="/install/lib/python3.11/site-packages:${PYTHONPATH}"
WORKDIR /app
COPY --from=builder /install /install
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 mlops \
    && chown -R mlops:mlops /app
```

The **runtime** stage starts clean (no gcc/g++) and copies just `/install` from the builder — the
classic multi-stage trick to keep the final image small and free of build tooling.
`PYTHONUNBUFFERED=1` makes logs flush immediately (critical for container log capture);
`PYTHONDONTWRITEBYTECODE=1` skips `.pyc` files. `curl` is installed solely for the health check.
A non-root `mlops` user (uid 1000) is created and owns `/app` — least-privilege.

```dockerfile
COPY --chown=mlops:mlops src/api/ ./src/api/
COPY --chown=mlops:mlops src/__init__.py ./src/__init__.py
COPY --chown=mlops:mlops src/paths.py ./src/paths.py
COPY --chown=mlops:mlops src/features.py ./src/features.py
COPY --chown=mlops:mlops models/ ./models/
COPY --chown=mlops:mlops data/reference/ ./data/reference/
RUN mkdir -p logs reports data/current && chown -R mlops:mlops logs reports data
USER mlops
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "4", "--log-level", "info", "--access-log"]
```

Only the API code is copied — pipeline scripts aren't needed to *serve* — plus the two new shared
modules the API now imports (`src/paths.py`, `src/features.py`), the trained `models/`, and
`data/reference/`. Since `src/paths.py` lives at `/app/src/paths.py` inside the image,
`REPO_ROOT = Path(__file__).resolve().parents[1]` resolves to `/app`, which is exactly where
`models/` and `data/` were copied — the pre-repair version of this Dockerfile copied to
`/app/models` while the API looked for `/app/src/models`, a mismatch that's fixed by both sides now
agreeing on `/app` as the root. The model is **baked into the image**, not mounted. The
`HEALTHCHECK` curls `/health` — which returns 503 until the model loads, so Docker marks the
container unhealthy until it's truly ready. `--workers 4` runs four uvicorn workers; each loads its
own copy of the model into memory.

**Decisions made here:**
- Multi-stage build → rejected single-stage → trade-off: smaller, safer runtime image; more
  complex Dockerfile.
- Non-root user → rejected running as root → trade-off: security best practice; occasional
  permission friction with mounted volumes.
- Baking the model into the image → rejected mounting it at runtime → trade-off: the image is
  self-contained and immutable, but updating the model means rebuilding the image, and the build
  *requires* `models/production_model.json` to already exist (you must run the pipeline first).

**Gotchas / bugs:**
- The base image was bumped from `python:3.9-slim` to `python:3.11-slim` in the repair to align
  with the development environment; `requirements.txt` itself is still unpinned (M4, open).
- The build will fail if `models/` or `data/reference/` are empty (fresh clone before running the
  pipeline), since those `COPY` lines have nothing to copy — not an issue for this repository
  specifically, since `models/*.json` and `data/reference/*.csv` are force-committed past
  `.gitignore` and present on a fresh clone.
- No successful `docker build`/`docker run` has been recorded against this corrected Dockerfile on
  any host used for this repair (Docker was unavailable during the code repair; a later
  documentation-only pass found Docker's CLI present but its daemon not running). Treat the path
  fixes above as statically verified, not build-verified.

---

## `docker-compose.yml`

**What it is:** One-command orchestration for the API container — build, port-map, health-check,
resource-limit, and persist logs/reports.

**Full annotated code:**

```yaml
version: '3.8'
services:
  api:
    build:
      context: .
      dockerfile: Dockerfile
    image: smart-grid-mlops:latest
    container_name: smart-grid-api
    ports:
      - "8000:8000"
    environment:
      - PYTHONUNBUFFERED=1
      - LOG_LEVEL=info
    volumes:
      - ./logs:/app/logs
      - ./reports:/app/reports
    restart: unless-stopped
    healthcheck:
      test: ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 15s
    networks:
      - mlops-network
    deploy:
      resources:
        limits:
          cpus: '2.0'
          memory: 2G
        reservations:
          cpus: '0.5'
          memory: 512M
networks:
  mlops-network:
    driver: bridge
volumes:
  logs:
  reports:
```

`./logs` and `./reports` are bind-mounted so logs and drift reports survive container restarts and
are visible on the host. `restart: unless-stopped` keeps the API up across reboots. The compose
health check mirrors the Dockerfile's (with a longer `start_period: 15s` to allow model load). The
`deploy.resources` block caps the container at 2 CPUs / 2G and reserves 0.5 CPU / 512M — note these
limits only take effect under Swarm or `docker compose --compatibility`; under plain `docker compose up`
they are advisory.

**Gotchas / bugs:**
- The commented-out Prometheus/Grafana services and the top-level `volumes: {logs, reports}` (which
  are unused because the mounts are bind paths, not named volumes) are scaffolding for future
  monitoring, not wired up.

---

## `.dockerignore`

**What it is:** The build-context exclusion list — keeps the Docker image small and free of
secrets, caches, and runtime junk.

**Where it sits:** Repo root; read implicitly by `docker build`.

It excludes `__pycache__`, virtualenvs, `mlruns/`, `logs/`, `reports/`, `tests/`, `htmlcov`,
`data/raw/` and `data/current/` and all `*.csv` (only `data/reference/` is copied explicitly in the
Dockerfile), `.git/`, IDE files, all markdown/`docs/`, CI files, the Docker files themselves, `.env`
/ `.env.*` / `*.env` (secret hygiene), notebooks, build artifacts, and the runner scripts
(`validate_setup.py`, `run_pipeline.py`, `run_tests.py`) — none of which the runtime image needs.

**Decisions made here:**
- Aggressive excludes (esp. `*.csv` and `mlruns/`) → rejected copying the whole repo → trade-off:
  smaller, safer image; but you must remember the Dockerfile copies `data/reference/` *explicitly*
  to override the blanket `*.csv` ignore (which it does), or the model would have no reference data.

**Gotchas / bugs:**
- The interaction between `*.csv` here and `COPY ... data/reference/` in the Dockerfile is subtle:
  `.dockerignore` filters the build *context*, and a broad `*.csv` would exclude the reference CSV
  too — it is copied because the Dockerfile's explicit `COPY data/reference/` still works against
  files present in the context. Worth verifying on any change to either file.

---

## `.env.example`

**What it is:** A template for environment variables — copy to `.env` and fill in. Documents the
knobs the project *could* read from the environment.

**Full content:**

```
MLFLOW_TRACKING_URI=./mlruns
MLFLOW_EXPERIMENT_NAME=smart-grid-base-training
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4
BASE_MODEL_PATH=./models/base_model.json
PRODUCTION_MODEL_PATH=./models/production_model.json
DRIFT_THRESHOLD_GREEN=2
DRIFT_THRESHOLD_RED=5
IMPROVEMENT_THRESHOLD=0.05
LOG_LEVEL=INFO
LOG_FILE=./logs/pipeline.log
```

It documents the same constants that live in the Python files (experiment name, the two drift
thresholds `2`/`5`, ports, model paths).

**Gotchas / bugs:**
- This is **aspirational** — the Python code does **not** call `os.getenv` for these. The pipeline
  hardcodes `MLFLOW_EXPERIMENT_NAME = "smart-grid-base-training"`, `DRIFT_THRESHOLD_GREEN = 2`,
  `DRIFT_THRESHOLD_RED = 5`, `IMPROVEMENT_THRESHOLD = 5.0`, etc., as module constants. So editing
  `.env` changes nothing today. Also note `IMPROVEMENT_THRESHOLD=0.05` here is a *fraction* (0.05),
  while the code's `IMPROVEMENT_THRESHOLD = 5.0` is a *percentage* — different units, another sign
  these are docs, not wired config.

---

## `docker-build.sh` and `docker-build.bat`

**What it is (plain English + analogy):** The same one-button remote for the Docker workflow,
written twice — Bash for macOS/Linux and a `.bat` for Windows `cmd.exe`. Both expose
`build`/`run`/`test`/`stop`/`all`/`clean` subcommands.

**Where it sits:** Repo root. Wrap `docker build`/`docker run`/`curl`. Independent of the Python.

**Full annotated code (`docker-build.sh`):**

```bash
set -e
IMAGE_NAME="smart-grid-mlops"
IMAGE_TAG="latest"
CONTAINER_NAME="smart-grid-api"
PORT=8000
```

`set -e` aborts the script on the first failing command — important so `all` doesn't run tests
against an image that failed to build.

```bash
run_container() {
    if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        docker stop ${CONTAINER_NAME} 2>/dev/null || true
        docker rm ${CONTAINER_NAME} 2>/dev/null || true
    fi
    docker run -d --name ${CONTAINER_NAME} -p ${PORT}:8000 \
        --restart unless-stopped ${IMAGE_NAME}:${IMAGE_TAG}
    sleep 5
}
```

Before starting, it removes any container of the same name (idempotent re-runs). `sleep 5` is a
crude wait for the API to boot before tests hit it.

```bash
test_api() {
    if curl -s http://localhost:${PORT}/health | grep -q "healthy"; then ... fi
    if curl -s http://localhost:${PORT}/ | grep -q "Smart Grid"; then ... fi
    RESPONSE=$(curl -s -X POST http://localhost:${PORT}/predict \
        -H "Content-Type: application/json" \
        -d '{ "date": "2020-05-15", "min_temperature": 12.0, ... "holiday": "N" }')
    if echo "$RESPONSE" | grep -q "predicted_demand"; then ... fi
}
```

A smoke test of all three endpoints: `/health` must say `healthy`, `/` must mention `Smart Grid`,
and `/predict` must return a `predicted_demand`. It uses the exact example payload from the API's
schema. The `.bat` mirrors this with `findstr` instead of `grep` and escaped JSON.

```bash
main() {
    local option=${1:-help}
    case "$option" in
        build) build_image ;;
        all) build_image; run_container; test_api; ... ;;
        clean) clean_all ;;
        ...
    esac
}
main "$@"
```

A dispatch table defaulting to `help`. `all` is the full build→run→test loop; `clean` stops the
container, removes the image, and prunes.

**Decisions made here:**
- Two parallel scripts (sh + bat) → rejected a single cross-platform tool (e.g. a Makefile or
  Python CLI) → trade-off: native ergonomics on each OS, at the cost of maintaining the logic
  twice (they can drift).

**Gotchas / bugs:**
- The fixed `sleep 5` / `timeout /t 5` is a race: on a slow machine the API (which must load the
  model) may not be ready, so the smoke test can spuriously fail even though the image is fine. The
  Docker `HEALTHCHECK` is the robust signal; these scripts don't wait on it.

---

## Honest limitations (whole system)

**Fixed in the 2026-07-20 leakage repair (`PHASE2_CRITICAL_REPAIR.md`) — kept here for history:**
- ~~The feature recipe was copy-pasted five times~~ — centralized into `src/features.py`
  (`build_feature_frame`), now imported by training, drift detection, retraining, the API, and the
  tests. One place to change the recipe; leakage columns are structurally excluded there too.
- ~~Tests don't test the real code~~ — the current suite (`tests/test_feature_contract.py`,
  `tests/test_paths_and_splits.py`, `tests/test_drift_and_promotion.py`, `tests/test_api.py`, 21
  tests total) imports `src.features`, `src.api.app`, and `src.pipeline.*` directly; the old
  tautological, non-importing `test_feature_engineering.py` was removed.
- ~~`validate_setup.py` looks for the old flat script paths~~ — it now imports `RAW_DATA_PATH`,
  `REPO_ROOT` from `src.paths` and checks `src/pipeline/*.py`/`src/api/app.py`.
- ~~README oversells the result~~ (in progress) — `README.md` was rewritten in the same pass as this
  file to report the real leakage-free numbers (base val MAE 4,603.01, 11/13 drifted features,
  child promoted at 30.79%) instead of the old placeholder figures.

**Still open (see `PHASE2_CRITICAL_REPAIR.md` for the full remaining-findings list):**
- **Dependency floors are inconsistent with the code.** `evidently>=0.2.0` vs `evidently.legacy.*`
  imports; `pydantic>=2.0.0` vs v1 `@validator`/`schema_extra` (already migrated in `src/api/app.py`
  to `field_validator`/`model_validator`, but the floor itself is still unpinned). There is no
  lockfile, so reproducibility is not guaranteed.
- **`.env.example` is decorative.** None of those variables are read by the code; all config is
  hardcoded module constants. The advertised tunability doesn't exist yet.
- **Single-machine, file-based MLflow.** A local `file:` store under `mlruns/`, with a string tag
  for parent/child linkage rather than a real parent run ID or model-registry alias. No remote
  tracking, no registry, no rollback action. (The old machine-specific `Desktop\Mlops` absolute
  paths are gone from the live `drift_status.json`/`production_metadata.json` — they're preserved,
  intentionally, only inside the archived `outputs/invalidated_target_leakage_run/` history.)
- **Scale ceiling.** The API loads the model per worker in memory and serves one prediction per
  request (no batch endpoint). Fine for a demo; a high-throughput service would want batching, a
  shared model cache, and async model reload instead of a process restart.
- **Hardcoded domain constants** that are dataset-specific: drift boundary `2020-01-01`, validation
  start `2019-10-01`, fine-tune/validation windows, thresholds `2`/`5`/`5.0`. None are learned or
  configurable; they bake in assumptions about this specific dataset and the COVID story.
- **Docker is unverified.** The Dockerfile's paths were corrected to match `src.paths`'s
  repo-root resolution, but no successful `docker build`/`docker run` has been recorded on any
  host used for this repair. Treat "containerized" as "configured," not "proven," until that
  changes.

## Resume / interview soundbites (only what the repo supports)

- "Built a four-stage MLOps pipeline (process → train → drift-detect → self-heal) plus a FastAPI
  serving layer for daily electricity-demand forecasting on 2015–2020 Victorian grid data
  (2,106 daily records)."
- "Engineered cyclic (sin/cos) month features so December and January are adjacent in feature
  space, with property tests proving the calendar topology is preserved (`sin²+cos²=1`, Dec–Jan
  closer than Dec–Jun)."
- "Used time-based, leak-free splits everywhere — a fixed 2020-01-01 drift boundary and a
  2019-10-01 validation hold-out — with assertion-based split validation."
- "Detected COVID-driven distribution drift with Evidently (Wasserstein distance for continuous
  features, Jensen-Shannon for encoded binary features), classified into a GREEN/YELLOW/RED
  severity system requiring both a feature-drift-count threshold and target drift for RED, and
  emitted a machine-readable `drift_status.json` that gates retraining — the corrected real run
  flagged RED with 11 of 13 model-input features drifted (target drift evaluated separately and
  also true)."
- "Implemented transfer-learning retraining via XGBoost warm-start (`xgb_model=`) at a reduced
  learning rate (0.01 vs 0.05) to adapt on 90 days of COVID data without catastrophic forgetting."
- "Guarded production with an automated promotion gate: the fine-tuned child is deployed only on
  ≥5% hold-out MAE improvement — on the corrected leakage-free run it cleared the gate at 30.79%
  and was promoted to production (`v2.0_covid_adapted`)."
- "Found and fixed an exact target-leakage bug of my own making: two source columns summed to the
  label and were being used as model features; removing them, re-deriving the 13-feature contract,
  and re-running the full pipeline changed nearly every downstream number — documented end to end
  in `PHASE2_CRITICAL_REPAIR.md`."
- "Tracked every experiment in MLflow with parent/child lineage and tags; served the winning model
  through a FastAPI app with Pydantic validation, a singleton in-memory model, and 503-aware health
  checks for orchestrators."
- "Containerized with a multi-stage Dockerfile (non-root user, baked-in model, curl health check)
  and docker-compose with resource limits and persisted logs/reports."

## Open questions for me to fill in (code cannot reveal these)

- [ ] What is the real-world *dollar* and time cost of one full pipeline run on my hardware? (Code
      only logs durations; I haven't recorded them.)
- [ ] Why XGBoost over a temporal model (LSTM/Prophet/SARIMAX) for a time series? Both could work —
      what was the actual reasoning (interpretability? training speed? tabular features)?
- [ ] Why these exact hyperparameters (`max_depth=6`, `lr=0.05`, `n_estimators=200`)? Were they
      tuned, or chosen by convention? No tuning code exists in the repo.
- [ ] Why the 5% promotion threshold specifically (not 3% or 10%)? Is it grounded in a measured
      noise floor on the hold-out, or a guess?
- [ ] Why `learning_rate=0.01` for fine-tuning — was catastrophic forgetting actually observed at a
      higher LR, or is the comment a precaution?
- [ ] What were the actual API latency numbers? The README claims p95 < 100ms target but there's no
      benchmark in the repo.
- [ ] Which features actually drove the model and which drifted under COVID? The
      `feature_importance.png` and the drift HTML exist but I should record the specific findings.
- [ ] The production model is now the *child* (`v2.0_covid_adapted`, 30.79% hold-out MAE
      improvement) — is a fixed `>= 5.0%` gate on a single hold-out period the right bar, or should
      it account for uncertainty/variance in that estimate (`PHASE2_CRITICAL_REPAIR.md` M9, still
      open)?
- [ ] Did I ever run this on a real schedule (cron/Airflow), or only manually? The README lists
      orchestration as a "next step," implying manual-only — confirm.
- [ ] Were the evidently/pydantic version mismatches ever hit in practice, and what versions are
      actually installed in `mlops_env` right now? (Run `pip freeze` and record them.)
