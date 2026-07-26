# Smart Grid MLOps Forensic Audit

Audit date: 2026-07-19 (Australia/Sydney)  
Scope: `README.md`, `docs/`, both `FOR_ME.md` files, Python source, comments/docstrings, tests, configuration, data, models, reports, logs, and local MLflow artifacts.  
Method: read-only inspection of the source tree; all execution that could write logs, caches, models, or reports was performed in isolated directories under `C:\tmp`. This file is the only repository file created by the audit.

## Verdict

The directory contains a useful prototype and internally consistent historical artifacts, but it is not a reproducible or production-ready repository. The Git repository has no commits and every project file is either untracked or ignored, so an exact clone is empty. The current source layout is also broken: pipeline modules and the API resolve the repository root as `src/`, while the data and models are at the actual repository root.

More seriously, the model has target leakage. For all 2,106 observations, `demand_pos_RRP + demand_neg_RRP == demand` within floating-point tolerance. Those two target-derived columns are model inputs, and `demand_pos_RRP` is the model's largest gain-importance feature. The reported validation MAE/R² therefore do not demonstrate a usable demand forecast.

The historical artifacts establish the following actual run result: 1,827 reference rows and 279 current rows; 15 model inputs; base validation MAE 665.87 and R² 0.9902; 14 of 16 Evidently columns drifted (including the target); parent hold-out MAE 1,006.15; child hold-out MAE 977.62; 2.8356% improvement; and the parent retained. The README's 1,826/280 split, eight drifted features, 29.74% improvement, and child deployment are contradicted.

## Classification scheme

- `VERIFIED`: reproduced from current code/data/artifacts or directly established by static configuration.
- `CITED-BUT-UNCHECKED`: attributed to an external source or real-world event, but the repository contains no source material sufficient to check it.
- `UNVERIFIABLE`: no measurement, artifact, or external identifier exists to test the claim.
- `CONTRADICTED`: code, data, artifacts, or a reproduction attempt directly disagrees with the claim.

## 1. Project summary

### Business problem

The intended business problem is daily electricity-demand forecasting for a claimed Victorian, Australia grid dataset, with an operational loop that detects changes between a historical baseline and newer observations, conditionally updates the model, selects between parent and child models, tracks experiments, and serves predictions.

This goal is not achieved as a valid real-time forecast in the supplied implementation because two inputs reconstruct the target exactly, the API substitutes arbitrary defaults for those inputs, and the current source cannot locate its root-level model.

### Dataset and target

`data/raw/complete_dataset.csv` has 2,106 daily rows, 14 columns, and dates from 2015-01-01 through 2020-10-06. The target is `demand`. The split code uses `date <= 2020-01-01` for reference and `date > 2020-01-01` for current, producing 1,827 and 279 rows respectively. The reference set therefore includes 2020-01-01 and is not literally 2015–2019.

The raw/reference data contain four unresolved nulls: one in `solar_exposure` and three in `rainfall`. The only imputation implemented is for `min_temperature`, which has no missing values in the supplied data.

### Four pipeline stages

1. `1_process_data.py` validates the 14-column schema, attempts `min_temperature` forward-fill, sorts by date, makes the inclusive/exclusive 2020-01-01 split, validates non-overlap/order/duplicate dates, and writes two CSVs plus metadata.
2. `2_train_base.py` adds cyclic month, weekend, and encoded flag features; splits at 2019-10-01 into 1,734 training and 93 validation rows; trains a 200-round XGBoost booster; calculates regression metrics; writes plots/model metadata; and records a local MLflow run.
3. `3_detect_drift.py` runs Evidently data-drift, target-drift, and data-quality presets over 16 columns (15 model inputs plus `demand`), then attempts to reduce the report to a GREEN/YELLOW/RED status file.
4. `4_retrain.py` gates on `drift_status.json`, warm-starts the base booster on 90 rows from 2020-01-02 through 2020-03-31, uses 30 April rows for early-stopping evaluation, compares parent and child on 159 May–October rows, and promotes the child only when relative MAE improvement is at least 5.0%.

All four current modules calculate `BASE_DIR = Path(__file__).parent.parent`. From `src/pipeline/*.py` this resolves to `src`, not the repository root, so the stages currently look under `src/data`, `src/models`, `src/logs`, and `src/mlruns`.

### XGBoost model

The supplied base booster has 200 trees, `best_iteration=199`, and 15 named inputs. Parameters include `reg:squarederror`, depth 6, learning rate 0.05, histogram tree construction, 0.8 row/column sampling, and MAE evaluation. Early stopping is configured for 20 rounds but did not stop early. The saved model and MLflow metrics agree.

The apparent accuracy is compromised by exact target leakage. It must not be quoted as forecasting performance until the target-derived features are removed and the full evaluation is repeated.

### Evidently drift detection

Both saved Evidently 0.7.20 reports show dataset drift: 14 of 16 columns (87.5%) drifted. The two non-drifted columns are `holiday_enc` and `is_weekend`. The target `demand` is explicitly reported as drifted with normalized Wasserstein distance 0.235369 at threshold 0.1.

The status extractor is wrong. It assumes `metrics[1]` is the target result, but in the saved report `metrics[1]` is `DataDriftTable`; the target `ColumnDriftMetric` is at `metrics[2]`. It then compares a distance to `> 0.5` instead of using Evidently's `drift_detected`. This produced the false `target_drift: false` status.

The current Evidently defaults in the artifact are normalized Wasserstein distance for continuous columns and Jensen–Shannon distance for the encoded binary columns—not KS and chi-squared tests.

### Warm-start retraining

The child is created with `xgb_model=base_model` and 50 additional rounds at learning rate 0.01. Artifact inspection confirms 200 parent trees plus 50 child trees and that the first 200 child trees are identical to the parent. This is accurately described as warm-start/continued XGBoost boosting. Calling it “transfer learning” is broader than the evidence: it is the same regression task and schema, and there is no scratch-retrain comparator or test of catastrophic forgetting.

### Parent-versus-child promotion rule

The code uses `improvement_pct >= 5.0`, not `> 5.0`. Equality at 5.0% deploys the child. The real improvement was 2.835620%, so the parent was retained. `production_model.json` is byte-for-byte identical to `base_model.json`, `production_metadata.json` says `deployed_model: parent`, and no root `child_model.json` exists.

### MLflow tracking

The supplied ignored `mlruns/` directory contains five repeated base runs and two repeated child runs in a local file-store experiment named `smart-grid-base-training`. Parameters, metrics, model files, and plots are present. The child runs have a string tag `parent_model=base_model_2015_2019`; they are not nested MLflow child runs and do not store a parent run ID. There is no remote tracking server, model registry, stage transition, rollback operation, or durable governance record.

The current code points to `src/mlruns`, not the supplied root `mlruns`. In the clean environment, MLflow 3.14.0 also refused new file-store writes unless `MLFLOW_ALLOW_FILE_STORE=true` is set or a database backend is used.

### FastAPI serving

The application statically registers `GET /`, `POST /predict`, `GET /health`, and `GET /info`, plus FastAPI's `/docs`, `/redoc`, and `/openapi.json`. It intends to load one booster per worker at startup, enforce a 15-value feature order, return 503 when the model is unavailable, validate inputs with Pydantic, and clamp negative predictions to zero.

The current application does not start because it looks for `src/models/production_model.json`, while the supplied model is `models/production_model.json`. The README also imports the nonexistent module `src.app`; the real module is `src.api.app`. Consequently the requested live health and prediction calls could not connect.

### Docker deployment

The Dockerfile is statically a two-stage `python:3.9-slim` build with a UID-1000 non-root runtime user, curl health check, port 8000, and four Uvicorn workers. Docker Compose adds bind-mounted logs/reports and resource declarations.

There is no verified Docker deployment. Docker is not installed in the audit host, so build/run could not be executed. Independently, the image would copy models to `/app/models` while the API looks in `/app/src/models`, causing startup failure. A genuine clone would also contain no model because model JSON files are ignored. Cloud Run is only named as a future option; there is no Cloud Run service configuration, project/service identifier, URL, revision, build record, or log.

## 2. Ranked findings

### CRITICAL

#### C1 — The Git repository is empty

`git rev-parse HEAD` fails because the `master` branch has no commits. Every project file is untracked or ignored. An exact clone contains only `.git` and prints “You appear to have cloned an empty repository.” No code, README, data, model, or test can be obtained from Git.

Impact: none of the project, artifacts, or documentation is reproducible, reviewable by revision, or attributable to a source commit.

#### C2 — Exact target leakage invalidates the forecasting metrics

For every row, `demand_pos_RRP + demand_neg_RRP` reconstructs `demand` (maximum absolute floating-point difference `7.28e-11`). Both are training inputs. `demand_pos_RRP` is the largest gain-importance feature (`1,229,355,776`, versus `284,742,368` for the next feature).

Impact: MAE 665.87 and R² 0.9902 largely measure recovery of the answer embedded in the features, not forward demand forecasting. The API cannot know these target-derived inputs at prediction time and replaces them with arbitrary defaults, producing severe training/serving skew.

#### C3 — All current production stages and the API resolve the wrong base directory

The pipeline modules and API resolve `BASE_DIR` to `src`. Stage 1 looks for `src/data/raw/complete_dataset.csv`; stages 2–4 look under `src/data`/`src/models`; the API looks under `src/models`. Actual artifacts are root-level.

Impact: even after correcting the README's stale paths, every stage and the API fail.

#### C4 — Target drift extraction and severity classification are logically wrong

The extractor reads the wrong Evidently metric and applies an arbitrary `>0.5` comparison to a distance whose configured threshold is 0.1. The actual report says target drift is true, while `drift_status.json` says false. The severity code also makes any target drift YELLOW—even when more than five columns drift—and makes more than five columns with no target drift RED, opposite the comments/docs that describe RED as significant feature shift plus target drift.

Impact: automated retraining priority is based on corrupted monitoring state.

### HIGH

#### H1 — README outcome numbers and deployment decision are fabricated/placeholders

README values 7,842.34/9,156.78, 14,567.23/10,234.56, 29.74%, and child deployment disagree with logs, MLflow metrics, model metadata, and model hashes. The actual base train/validation MAE is 164.21/665.87; parent/child hold-out MAE is 1,006.15/977.62; improvement is 2.84%; parent retained.

#### H2 — A new user cannot follow the documented workflow

The README's four Python paths and `src.app:app` module do not exist. It provides no Conda creation command, no raw-data download/source URL, and no pytest installation command. `validate_setup.py` repeats the stale paths and crashes on the Windows cp1252 console before validation completes.

#### H3 — Current code cannot be proven to have generated the artifacts

Logs/models/reports are dated January 2026 and contain the old `C:\Users\sreya\OneDrive\Desktop\Mlops` layout. Current Python files were modified in March 2026 after being moved to `src/pipeline` and `src/api`. With no commit history or captured source snapshot, the generating revision is unrecoverable.

#### H4 — “15/15 passing” does not test production code

The current suite does pass 15 tests, but it imports no production module. It reimplements cyclic encoding, hardcodes the feature list/defaults, and compares the same list object to itself. The existing `.coverage` database has five old source paths and zero recorded line data. Thus test success does not validate processing, training, drift, selection, API behavior, paths, or Docker.

#### H5 — The drift result is data drift, not demonstrated concept drift

Evidently compares marginal column distributions. No test evaluates a change in `P(y|X)`, residual deterioration, or model performance across matched periods. The current comparison also contrasts five full years with only January–October 2020, so seasonal coverage alone makes `month_sin` and `month_cos` drift. COVID causality is not established.

#### H6 — MLflow lineage/governance/rollback claims are overstated

Tracking is an ignored local file store. A string name tag is the only parent link; there is no parent run ID, registry, alias/stage, approval, rollback action, or remote durable store. Current MLflow rejects new file-store writes by default.

#### H7 — Docker serving is structurally broken and unverified

The Dockerfile copies `/app/models`, while the API loads `/app/src/models`. Models are ignored by Git, and `.dockerignore` excludes all CSVs from the build context. No successful image/container artifact is supplied, Docker was unavailable during audit, and Cloud Run has no deployment evidence.

#### H8 — Feature engineering is duplicated five times

Near-identical logic exists in base training, drift detection, retraining, API serving, and locally reimplemented tests. The tests do not compare those implementations. Training-serving skew can therefore be introduced without a failing test.

### MEDIUM

#### M1 — The “pre-COVID 2015–2019” and validation boundaries are inaccurate

The reference data include 2020-01-01; validation has 93 rows through that date. Base fitting itself uses 2015-01-01 through 2019-09-30 (1,734 rows), not five complete years.

#### M2 — Missing-data handling is incomplete

Four raw/reference nulls remain after processing because only `min_temperature` is handled. Metadata records `imputed_values: 0`; the “cleaning complete” language can be mistaken for a complete imputation policy.

#### M3 — Configuration is decorative and internally inconsistent

The `.env`/`.env.example` variables are never loaded. Python hardcodes paths, logging, MLflow, drift thresholds, API bind values, and workers. `.env` says `IMPROVEMENT_THRESHOLD=0.05`, while code uses percentage points `5.0`; the unused values happen to represent the same ratio in different units.

#### M4 — Dependencies are not reproducible and lower bounds are incompatible with imports

There are no upper bounds or lock file. `evidently>=0.2.0` does not guarantee the later `evidently.legacy` namespace. The Docker image uses Python 3.9 while a fresh Python 3.11 install selected packages now requiring Python 3.10/3.11. Pydantic v2 warns that `schema_extra` is renamed, and legacy validators/startup events are deprecated. The README omits `requirements-dev.txt`.

#### M5 — API error handling has correctness gaps

The catch-all exception handler returns a plain dictionary instead of a Starlette `Response`, causing a secondary handler failure rather than a controlled JSON 500 response. Explicit JSON `null` is accepted for `Optional[float]` pricing fields and fails later inside XGBoost as a 500 instead of being rejected as 422. There is no check that minimum temperature is less than maximum temperature.

#### M6 — “Production-grade” serving controls are absent

There is no authentication, authorization, rate limiting, request ID, structured audit event, latency metric, Prometheus endpoint, model/data contract version, or online performance feedback. Prediction logs are flat local files. The model is “singleton” only per worker; four workers load four copies.

#### M7 — Hardcoded and stale machine paths persist in artifacts/docs

README, drift status, production metadata, logs, MLflow metadata, and `.coverage` contain `C:\Users\sreya\OneDrive\Desktop\Mlops` or other machine-local paths. Current location is under `OneDrive\Documents\Projects\Mlops`.

#### M8 — Orchestration behavior is misleading

`run_pipeline.py` is manual subprocess sequencing, not a scheduler. Its default validation crashes on Unicode on the audited Windows console; if bypassed, Stage 1 fails on the wrong root. `run_tests.py --unit` selects zero tests because none has the `unit` marker.

#### M9 — Promotion threshold rationale is not statistically supported

The code correctly applies a 5.0% gate, but no bootstrap, confidence interval, repeated time split, or historical variance analysis supports the claim that 5% approximates the MAE standard error. The child improves MAE while worsening RMSE and R² slightly, which the selector ignores.

#### M10 — Serving defaults are unsupported and semantically unsafe

The API describes six price/target-derived defaults as sensible or typical, but no derivation is recorded. For the README request the supplied production model predicts 102,323.35 with those defaults, not the documented 125,340.56.

### LOW

#### L1 — Cyclic-distance documentation numbers are wrong

The implemented encoding gives Dec–Jan distance 0.517638, Jan–Jun 1.931852, and a ratio of 26.79%, not 0.2181, 1.7321, and 13%. The qualitative adjacency tests still pass.

#### L2 — Early stopping did not stop either saved model early

The base used all 200 rounds (`best_iteration=199`) and the child used all 50 additions (`best_iteration=249`). Early stopping is configured, but “prevents overfitting” is not demonstrated by these runs.

#### L3 — Unused/dead scaffolding remains

`evals_result` is populated but never read in both training stages; `deploy_model` receives an unused `base_model` object; top-level named Docker volumes are declared but bind mounts are used; commented Prometheus/Grafana services are placeholders; `python-multipart` is unused; and the API copies reference data it never reads.

#### L4 — Docker scaling instructions conflict with the Compose definition

The guide recommends `--scale api=3`, but a fixed `container_name` and fixed host port prevent ordinary same-host scaling. Compose `deploy.resources` behavior also depends on deployment mode and is not demonstrated.

#### L5 — No credentials were found

This is a positive finding. The ignored `.env` contains configuration only, and the repository-wide credential-pattern scan found no API keys, tokens, passwords, private keys, or embedded cloud credentials.

## 3. Claim-verification table

Rows consolidate duplicate wording across README, docs, FOR_ME files, comments/docstrings, resume snippets, and configs. “Sources” identifies every material location for that claim family. Reproduction IDs expand to exact commands below.

| ID | Claim and sources | Documentation value | Actual code/artifact value | Class | Evidence | Reproduce | Required correction |
|---|---|---|---|---|---|---|---|
| Q01 | Dataset provenance (`README:478`, `FOR_ME:1978-1980`) | Victorian grid data | No source URL, license, download command, or provenance manifest | CITED-BUT-UNCHECKED | README acknowledgment only | R02 | Add authoritative dataset URL, version/hash, license, and acquisition command; otherwise say “claimed Victorian dataset.” |
| Q02 | Raw size/schema (`FOR_ME:87`, resume snippet) | 2,106 rows, 14 columns | 2,106 rows, 14 columns | VERIFIED | `data/raw/complete_dataset.csv` | R02 | Keep; add SHA-256 and distinguish 13 non-date columns from model inputs. |
| Q03 | Raw date range (`README:30`, `FOR_ME:17`) | 2015–2020 | 2015-01-01 through 2020-10-06, daily with no duplicate dates | VERIFIED | raw CSV | R02 | Publish exact endpoints, not year-only range. |
| Q04 | Reference rows (`README:114,120`) | 1,826 | 1,827 | CONTRADICTED | reference CSV; metadata; logs | R02 | Replace every 1,826 occurrence with 1,827. |
| Q05 | Current rows (`README:115,121`) | 280 | 279 | CONTRADICTED | current CSV; metadata; logs | R02 | Replace every 280 occurrence with 279. |
| Q06 | Reference period (`README:97,120,415`; resume) | 2015–2019/pre-COVID | 2015-01-01 through 2020-01-01 because split is `<=` | CONTRADICTED | `1_process_data.py:135-136`; reference CSV | R02/R03 | Either split at `< 2020-01-01` or document inclusion of 2020-01-01. |
| Q07 | Current period | 2020 production data | 2020-01-02 through 2020-10-06 | VERIFIED | current CSV | R02 | State exact range and that it is historical batch data, not a stream. |
| Q08 | Time split is leak-free everywhere (`FOR_ME:1984-1985`) | No future leakage | Time ordering is enforced, but target leakage is exact and base validation includes 2020-01-01 | CONTRADICTED | CSV identity; split code | R03/R05 | Say “chronological split”; remove target-derived inputs before claiming leak-free evaluation. |
| Q09 | Base train/validation periods (`2_train_base.py:29-32`; FOR_ME) | Last three months of 2019 held out | Train: 1,734 rows, 2015-01-01..2019-09-30; validation: 93 rows, 2019-10-01..2020-01-01 | CONTRADICTED | reference CSV | R03 | Describe 93-day period or change boundary/reference split. |
| Q10 | Missing-value cleaning (`README`, Stage 1 docstrings) | Domain-aware forward-fill cleaning | Only `min_temperature`; actual four `solar_exposure`/`rainfall` nulls remain; zero values imputed | CONTRADICTED | raw/reference CSV; metadata | R02 | Document column-specific policy and validate/handle all remaining nulls. |
| Q11 | Metadata feeds drift detector (`docs/FOR_ME:63-74`) | Stage 3 reads metadata | Stage 3 never reads `data/metadata.json` | CONTRADICTED | imports/functions in `3_detect_drift.py` | R12 | Remove claim or implement an explicit metadata contract. |
| Q12 | Model feature count (`README:315`; FOR_ME; docs) | 15 | 15 named model inputs | VERIFIED | `models/model_metadata.json`, booster | R06 | Keep count, but disclose that two are target-derived and must be removed. |
| Q13 | Valid forecast inputs/real-time serving (`README:11`) | Weather/temporal/price features forecast demand | `demand_pos_RRP + demand_neg_RRP` equals target for every row; API guesses them | CONTRADICTED | raw CSV, API defaults, feature importance | R05 | Redesign features to be available at forecast time; retrain/re-evaluate. |
| Q14 | Base configuration (`docs/FOR_ME:440`; code) | depth 6, LR .05, 200 rounds, seed 42, early stop 20 | Saved booster has 200 trees and best iteration 199; parameters logged | VERIFIED | base model; MLflow | R06 | Keep as configuration; do not imply tuning or early-stop benefit. |
| Q15 | README base metrics (`README:147-149`) | train MAE 7,842.34; val MAE 9,156.78; val R² .8734 | train MAE 164.21496; val MAE 665.86656; val R² .990164 | CONTRADICTED | MLflow metrics; logs | R04 | Replace placeholders with actual values and target-leakage warning; ultimately regenerate after redesign. |
| Q16 | FOR_ME base metrics (`FOR_ME:31`; `docs/FOR_ME:441`) | val MAE 665.87, R² .9902, MAPE .61% | Same values in five repeated base runs | VERIFIED | root `mlruns`, logs | R04 | Keep only as historical leaked-feature metrics. |
| Q17 | Performance acceptance (`README:345-346`) | MAE <15,000; R² >.70/.85 | Numerically met | VERIFIED | MLflow | R04 | Do not present acceptance as meaningful until leakage-free evaluation and business thresholds exist. |
| Q18 | Drifted-feature count (`README:190`) | 8 | Evidently says 14 of 16 columns | CONTRADICTED | both drift JSON reports | R07 | Replace 8 with 14/16 columns; avoid calling all 14 “features.” |
| Q19 | Drift percentage (`FOR_ME:33`, resume) | 87.5%, 14/16 features | 87.5% of 16 columns; includes target, so 13/15 model features drifted (86.67%) | CONTRADICTED | `DataDriftTable` | R08 | Say “14/16 analyzed columns, including target; 13/15 inputs.” |
| Q20 | Dataset drift/severity (`README:189`; status) | Dataset drift true, RED, retrain true | Status artifact agrees; result derives from flawed severity/target extraction | VERIFIED | `drift_status.json` | R07 | Retain historical status only with defect note; regenerate after logic fix. |
| Q21 | Target drift (`README:191` vs `FOR_ME:33`) | README true; FOR_ME/status false | Evidently target metric says true (distance .235369 > .1); extractor/status says false | README VERIFIED; status/FOR_ME CONTRADICTED | report metric 2; `drift_status.json` | R07/R08 | Use target metric's `drift_detected`; update status/FOR_ME. |
| Q22 | Evidently tests (`README:371`; docs; resume) | KS for numeric, chi-squared for categorical, p<.05 | Wasserstein for continuous and Jensen–Shannon for encoded binary columns, threshold .1 | CONTRADICTED | drift report per-column table | R08 | Document the actual version-selected tests/thresholds or configure tests explicitly. |
| Q23 | RED rule (`docs/FOR_ME:214-223,499-500`) | >5 drifted features AND target drift -> RED | Code returns YELLOW whenever target drift is true; >5 with target false -> RED | CONTRADICTED | `3_detect_drift.py:144-152` | R12 | Define a truth table and implement/test exactly that policy. |
| Q24 | Concept drift/COVID causality (`README:8`; resume) | COVID-driven concept drift | Only marginal data/target distribution drift; no conditional/performance or causal test | UNVERIFIABLE | report contents; no matched-period experiment | R08 | Say “observed distribution drift between periods”; add concept-drift/performance design before causal wording. |
| Q25 | Fine-tune/validation/holdout sizes (`docs/FOR_ME`) | ~90/~150; Q1/April/May+ | 90, 30, 159 rows with exact dates | VERIFIED | current CSV and split code | R03 | Publish exact sizes/dates. |
| Q26 | Warm start (`4_retrain.py`; docs) | 200 parent trees + up to 50 additions; old trees preserved | Child has 250 trees; first 200 dumps are identical | VERIFIED | MLflow child model | R06 | Call it warm-start/continued boosting; keep exact evidence. |
| Q27 | Early stopping benefit (`README:378`; comments) | Prevents overfitting | Configured but base and child both used every allowed round | UNVERIFIABLE | best iterations 199 and 249 | R06 | Say “configured”; validate benefit with learning curves/comparator. |
| Q28 | Transfer learning/catastrophic forgetting (`README`; docs; resume) | Transfer learning preserves five years without forgetting | Same-task warm-start confirmed; no forgetting measurement or scratch/full-retrain comparator | UNVERIFIABLE | tree comparison; absent experiments | R06 | Use “warm-start incremental XGBoost training”; remove unmeasured claims. |
| Q29 | Better than full retrain (`docs/FOR_ME:503`) | Proven on holdout | No from-scratch retrain run exists | CONTRADICTED | code/MLflow inventory | R04 | Remove or add a controlled full-retrain baseline. |
| Q30 | README parent/child MAE (`README:229-230`) | 14,567.23 / 10,234.56 | 1,006.14955 / 977.61897 | CONTRADICTED | MLflow/logs; recomputation | R04 | Replace with actual historical values, then regenerate leakage-free. |
| Q31 | Improvement (`README:231`; FOR_ME:35-36`) | README 29.74%; FOR_ME 2.84% | 2.835620% | README CONTRADICTED; FOR_ME VERIFIED | MLflow/logs | R04 | Remove 29.74/30% claims. |
| Q32 | Deployment decision (`README:233-239`; FOR_ME) | README child; FOR_ME parent | Parent retained; production/base SHA-256 identical; no root child model | README CONTRADICTED; FOR_ME VERIFIED | production metadata/hashes | R09 | State parent retained and model version v1.0_baseline. |
| Q33 | Promotion comparator (`README:347`; code/docs) | README `>5%`; docs “at least”/`>=5%` | Code is `>= 5.0`; exactly 5% deploys | README CONTRADICTED; code/docs VERIFIED | `4_retrain.py:206,216` | R12 | Standardize wording to “at least 5.0% (`>=`).” |
| Q34 | Threshold config (`.env.example:23`) | `0.05` | Runtime ignores env and uses `5.0` percentage points | CONTRADICTED | config/code search | R12 | Load one typed config and use one unit/name. |
| Q35 | 5% is sampling-noise/standard-error threshold (`docs/FOR_ME:177-179`) | Approximately MAE standard error | No bootstrap/SE/variance calculation | UNVERIFIABLE | no analysis artifact | R12 | Label judgment call or derive statistically. |
| Q36 | MLflow tracking (`README:12`; docs) | Full integration, every experiment | Seven local ignored runs with params/metrics/artifacts | VERIFIED for local tracking only | root `mlruns` | R04 | Narrow wording to local file-store experiment history. |
| Q37 | Parent-child lineage/governance/rollback (`README:370,435`; resume) | Lineage, governance, rollback | One string tag; no parent run ID, registry, promotion record, or rollback | CONTRADICTED | MLflow directory/tags | R04 | Add run-ID lineage and registry/alias workflow, or remove claims. |
| Q38 | Reproducibility (`README:360`) | Reproducible because seed=42 | Git empty; data/models ignored; dependencies unpinned; no lock; generated revision unknown | CONTRADICTED | Git state/config | R01/R12 | Version code/config, provide data acquisition/hashes, pin environment, record commit in runs. |
| Q39 | Tests (`docs/TESTING:5,178`) | 15/15 pass | 15 pass in existing environment (Python 3.13.5, 0.15s) | VERIFIED for count | current pytest run | R10 | Keep count with date/platform; do not imply production coverage. |
| Q40 | Tests validate training-serving consistency (`docs/TESTING`; resume) | Detect divergence | No production import; same constant compared to itself; coverage has zero lines | CONTRADICTED | test source; `.coverage` | R10/R12 | Import one shared production transformer and API schema/model contract. |
| Q41 | Cyclic distance (`docs/TESTING`; docs/FOR_ME) | .2181 vs 1.7321; 13% ratio | .517638 vs 1.931852; 26.79% ratio | CONTRADICTED | formula/test helper | R17 | Correct numbers; qualitative adjacency remains true. |
| Q42 | Weekend demand (`docs/FOR_ME:139`) | 10–15% lower | 12.4143% lower by overall sample means | VERIFIED | raw CSV | R18 | State calculation definition and period. |
| Q43 | API routes (`README`, code) | `/predict`, `/health`, `/docs` | Also `/`, `/info`, `/redoc`, `/openapi.json`, OAuth redirect; static registration succeeds | VERIFIED statically | route enumeration | R11 | Document complete public route surface. |
| Q44 | FastAPI startup (`README:257-265`) | `src.app:app`, v2 child loads | Module missing; actual module then fails looking for `src/models`; metadata is v1 parent | CONTRADICTED | clean startup attempts | R13 | Fix module docs and root resolution; report actual version. |
| Q45 | Health/503 behavior (`README`; app docstring) | Healthy response; 503 if unloaded | 503 branch exists, but service never starts; live call connection refused | CONTRADICTED operationally | API source/startup/curl | R13 | Fix startup and add live API tests. |
| Q46 | Example prediction (`README:312`) | 125,340.56, v2 | Artifact model with documented defaults computes 102,323.35, v1 | CONTRADICTED | production model/metadata | R16 | Replace fabricated value only after leakage-free model/API integration test. |
| Q47 | API latency/model-load timing (`README:349`; docstrings/docs) | p95 <100 ms target; <200 ms acceptance; ~200–500/500 ms load | No benchmark or latency artifact | UNVERIFIABLE | absence of benchmark/telemetry | R12 | Label targets only and add reproducible benchmark. |
| Q48 | API validation (`README:357`; docs) | Pydantic input safety | Basic bounds/date/Y-N validation exists; nullable numeric loophole and no min<=max check | VERIFIED partially | `src/api/app.py:34-65` | R12 | Make required values non-null and add cross-field validation/tests. |
| Q49 | Docker build/run (`docs/DOCKER*`; resume) | Portable working deployment | Static Docker files exist; build unattemptable without Docker; runtime path is wrong | CONTRADICTED operationally | Dockerfile/API path; audit command | R15 | Fix paths, pin/test build in CI, publish digest and smoke-test evidence. |
| Q50 | Docker size/time/reduction (`docs/DOCKER:7,103`; portfolio) | ~450 MB; 3–5 min/30 sec; 40% reduction | No image, baseline, timing, or build log | UNVERIFIABLE | no Docker artifact | R15 | Remove or measure on a named engine/platform/image digest. |
| Q51 | Docker security (`docs/DOCKER:8,606-613`) | non-root, slim, multi-stage, curl health, no secrets | Configured statically; read-only suggestion would fail because app opens a log file at import unless writable mount supplied | VERIFIED statically, read-only claim CONTRADICTED | Dockerfile/app logging | R12 | Keep static controls; qualify read-only mode and test it. |
| Q52 | Docker/Compose scaling (`docs/DOCKER`) | `--scale api=3`, resource limits | Fixed `container_name` and host port conflict with scaling; limits not demonstrated | CONTRADICTED | `docker-compose.yml` | R12 | Remove fixed name/host-port for replicas and verify deployment-mode semantics. |
| Q53 | Cloud Run status (`docs/DOCKER:678`) | Future deployment option | No service/project/revision/config/URL/log; not shown as deployed | UNVERIFIABLE | repository inventory | R12 | State “not deployed”; add deployment evidence only after an actual release. |
| Q54 | Production-grade/self-healing (`README:7-12`) | Automated production system | Manual runner; no schedule/CI; current stages fail; monitor state is wrong; no deployment | CONTRADICTED | Git/fresh-run/code | R01/R13 | Describe as prototype until end-to-end automation is reproducibly proven. |
| Q55 | No secrets in image/repo (`docs/DOCKER`) | No embedded secrets | No credential material found; `.env` is ignored and `.dockerignore` excludes env files | VERIFIED | scan/config | R14 | Maintain secret scanning in CI. |
| Q56 | API numeric contract (`src/api/app.py`; docs/FOR_ME) | Temperatures -50..60; solar/rain >=0; negative-price fraction 0..1; six pricing defaults | These constraints/defaults are statically implemented; their “Victoria range”/“typical” rationale is not measured | VERIFIED for implementation; rationale UNVERIFIABLE | Pydantic model | R12 | Document units/source and reject nulls; derive or remove unsupported defaults. |
| Q57 | Domain feature rationales (`docs/FOR_ME:123-141`) | Price/weather/calendar variables causally influence demand; min temperature is strongest weather predictor | No causal/ablation/SHAP analysis; leaked `demand_pos_RRP` dominates gain and `max_temperature` gain exceeds `min_temperature` | UNVERIFIABLE/CONTRADICTED | feature table; booster gain | R05 | Present as hypotheses and add leakage-free ablation/interpretability evidence. |
| Q58 | Docker numeric runtime configuration (`Dockerfile`; Compose) | Port 8000, four workers, UID 1000, 30 s checks, 2 CPU/2 GiB limit and .5 CPU/512 MiB reservation | Values are present in config; no runtime evidence that limits/health behavior work | VERIFIED statically; operational effect UNVERIFIABLE | Dockerfile/Compose | R12/R15 | Distinguish declared configuration from measured deployment status. |
| Q59 | Imputation rationale (`1_process_data.py` docstring) | Yesterday is the best proxy; forward-fill preserves causality | No missing `min_temperature` values and no comparison/error analysis | UNVERIFIABLE | raw CSV; no imputation experiment | R02 | Say “chosen causal policy”; validate forecasting error before claiming “best.” |
| Q60 | JSON model portability/version-control claim (`2_train_base.py` comment) | JSON is portable and VCS-friendly; avoids pickle risk | JSON format is used and avoids pickle loading, but model JSON is explicitly Git-ignored and portability is not tested across pinned XGBoost versions | CONTRADICTED in VCS claim; portability UNVERIFIABLE | model file; `.gitignore` | R01/R12 | Keep security rationale, remove VCS claim, and add cross-version load test/artifact store. |
| Q61 | XGBoost interpretability/SHAP (`docs/FOR_ME:497`) | Interpretable with SHAP values | Only gain feature importance is generated; no SHAP code or artifact exists | CONTRADICTED as project capability | source/report inventory | R12 | Say “gain importance plot”; add SHAP analysis before claiming it. |

## 4. Consistency table

| Topic | README | FOR_ME/docs | Code | Artifact/data ground truth | Consistent verdict |
|---|---|---|---|---|---|
| Git/fresh clone | Implies a usable repo | Root FOR_ME discusses fresh clone as runnable | `.gitignore` excludes all ground-truth artifacts | No HEAD; clone empty | No |
| Script layout | `src/1_process_data.py`, `src/app.py` | Several stale links; root FOR_ME notices some stale validation paths | Actual files under `src/pipeline`, `src/api` | Exact commands exit 2/3 | No |
| Base directory | Root-level `data/models/logs` | Explanations assume root | Resolves to `src` | Artifacts are root-level | No |
| Reference/current rows | 1,826 / 280 | 1,827 / 279 | Inclusive split predicts 1,827 / 279 | 1,827 / 279 | README no; later FOR_ME yes |
| Reference period | 2015–2019 | Mostly “pre-COVID” | `<= 2020-01-01` | Ends 2020-01-01 | No |
| Feature count | 15 | 15 | 15 | 15 | Yes, but two leak target |
| Base metrics | 7,842/9,157/.8734 | 164/666/.9902 | Metric implementation agrees with later values | Later values in five runs | README no; FOR_ME yes |
| Drift count | 8 | 14/16 “features” | Reads 14/16 columns | 14/16 including target | README no; terminology no |
| Target drift | True | Root FOR_ME/status says false | Wrong extractor yields false | Evidently target metric says true | No |
| Drift tests | KS/chi-squared | KS/chi-squared | Relies on defaults | Wasserstein/Jensen–Shannon | No |
| Severity rule | >5 implies RED | Docs say >5 AND target | Target forces YELLOW; >5/no-target gives RED | Status RED with target falsely false | No |
| Concept drift | Claimed | Claimed in resume/interview | Marginal distribution report only | No concept/causal test | No |
| Warm start | “Transfer learning” | 200+50, preserves trees | `xgb_model=base_model` | 250 trees; first 200 identical | Mechanism yes; label/effects overstated |
| Parent/child MAE | 14,567 / 10,235 | 1,006 / 978 | Formula correct | 1,006 / 978 | README no; later FOR_ME yes |
| Improvement | 29.74% | 2.84% | 2.8356% formula | 2.8356% | README no; later FOR_ME yes |
| Promotion comparator | `>5%` | “at least”/`>=5%` | `>=5.0` | Parent retained at 2.84% | README comparator no |
| Deployed model | Child/v2 | Parent/v1 in root FOR_ME | Code would select parent for 2.84% | Parent; identical SHA-256 | README no; root FOR_ME yes |
| Pytest | 15/15 | 15 passing | 15 local self-contained tests | 15 pass; zero production coverage | Count yes; capability no |
| MLflow lineage | Full governance/rollback | Parent/child hierarchy | Same experiment + name tag | Local ignored runs, no run-ID lineage/registry | No |
| API | Runnable v2 service | Described as production | Static routes; wrong model root | Startup fails; v1 model | No |
| Docker | Working/optimized deployment | Working/resume claim | Static multi-stage config; wrong app/model path | No image/run evidence | No |
| Cloud Run | Future option | No deployed claim | No config | No evidence | Not deployed/unverifiable |

## 5. Fresh-clone log

### Isolation and interpretation

Two simulations were required:

1. Exact Git clone: `git clone --no-local <repo> C:\tmp\smart_grid_audit_clone_20260719`. This is authoritative for a fresh clone and produced an empty repository.
2. Working-tree snapshot: because the project exists only as untracked/ignored files, those files were copied to `C:\tmp\smart_grid_audit_snapshot_20260719` solely to diagnose the unchanged README commands. This is not represented as a successful clone.

The clean Conda environment was created at `C:\tmp\smart_grid_audit_env_20260719` with Python 3.11.15. The README contains no environment-creation command, so the audit command is explicitly supplemental rather than silently presented as documented behavior.

| Step | Command attempted | Expected from docs | Actual | Failure reason/status |
|---|---|---|---|---|
| Clone | `git clone --no-local ... C:\tmp\smart_grid_audit_clone_20260719` | Project checkout | Clone contains only `.git` | Repository has no commits; warning says empty repository |
| 1. Environment creation | `conda create --prefix C:\tmp\smart_grid_audit_env_20260719 python=3.11 -y` | Clean `mlops_env` available | Success; Python 3.11.15 | README supplies only `conda activate mlops_env`, not creation instructions |
| 2. Dependency installation | Exact README list: `pip install pandas numpy xgboost mlflow scikit-learn evidently fastapi uvicorn matplotlib seaborn` | All runtime dependencies | Success after 701.9 s | Unpinned current versions installed; pytest/pytest-cov absent |
| 3. Data processing | `python src/1_process_data.py` | 1,826/280 outputs | Exit 2 | Documented file does not exist |
| 4. Base training | `python src/2_train_base.py` | XGBoost model/metrics/MLflow | Exit 2 | Documented file does not exist |
| 5. Drift detection | `python src/3_detect_drift.py` | RED, 8, target true | Exit 2 | Documented file does not exist |
| 6. Retraining | `python src/4_retrain.py` | 29.74%, child deploy | Exit 2 | Documented file does not exist |
| 7. Pytest | `python -m pytest tests/test_feature_engineering.py -v` | 15 passing | Exit 1 | README install list did not install pytest |
| 8. FastAPI startup | `uvicorn src.app:app --host 0.0.0.0 --port 8000` | v2 model loads | Exit 3 | Module `src.app` does not exist |
| 9. `/health` | `curl -i http://localhost:8000/health` | HTTP 200 healthy JSON | curl exit 7 | No server listening |
| 10. `/predict` | README POST body | HTTP 200 prediction JSON | curl exit 7 | No server listening |
| 11. Docker build | `docker build -t smart-grid-mlops:latest .` | Successful image | Not executed by engine | `docker` command is not installed on audit host |
| 12. Docker run/health | `docker run ...`; then `/health` | Healthy container | Docker unavailable; curl exit 7 | No engine/container/server |

### Diagnostic attempts using the actual current paths

These did not alter the documented results and were performed only in the temporary snapshot.

| Command | Actual result |
|---|---|
| `python src/pipeline/1_process_data.py` | Exit 1; looks for `src/data/raw/complete_dataset.csv` and fails |
| `python src/pipeline/2_train_base.py` | Exit 1 before reading data; MLflow 3.14 refuses file-store writes without opt-out/migration |
| `python src/pipeline/3_detect_drift.py` | Exit 1; looks for `src/data/reference/train_base.csv` |
| `python src/pipeline/4_retrain.py` | Exit 1; cannot find `src/drift_status.json`, assumes retrain, then cannot find `src/models/base_model.json` |
| `uvicorn src.api.app:app ...` | Imports with Pydantic warning, then startup exits because `src/models/production_model.json` is absent |
| `python run_pipeline.py` | Exit 1; `validate_setup.py` raises `UnicodeEncodeError` printing check/cross marks under Windows cp1252 |

### Installed versions selected by the unpinned README command

| Package | Version | Declared Python requirement |
|---|---:|---|
| pandas | 2.3.3 | >=3.9 |
| numpy | 2.4.6 | >=3.11 |
| xgboost | 3.2.0 | >=3.10 |
| mlflow | 3.14.0 | >=3.10 |
| scikit-learn | 1.9.0 | >=3.11 |
| evidently | 0.7.21 | >=3.10 |
| fastapi | 0.139.2 | >=3.10 |
| uvicorn | 0.51.0 | >=3.10 |
| pydantic | 2.13.4 | >=3.9 |
| matplotlib | 3.11.1 | >=3.11 |
| seaborn | 0.13.2 | >=3.8 |

This resolution cannot be reproduced in the Python 3.9 Docker image; pip must choose older, different releases.

## 6. Code-health findings

| Area | Evidence | Risk | Severity |
|---|---|---|---|
| Duplicated feature engineering | Four production implementations plus tests | Silent training/drift/serving skew | HIGH |
| Tests do not import production | `sys.path.append` is unused; all helpers/constants local | Green tests do not validate shipped code | HIGH |
| Tautological tests | Feature-order test compares one list to itself; encoding/default tests assert literals | False confidence | HIGH |
| Target leakage | Two inputs sum to target exactly | Invalid model evaluation and serving contract | CRITICAL |
| Broken path root | `Path(__file__).parent.parent` after layout move | Every stage/API fails | CRITICAL |
| Stale file references | README, validation script, Docker docs use old flat `src` layout | Setup/startup failure | HIGH |
| Hardcoded paths/config | All paths/thresholds/logging/MLflow constants in source | No environment portability | MEDIUM |
| OneDrive/`C:\Users` paths | README and historical JSON/log/MLflow/coverage artifacts | Stale links; identity/path leakage | MEDIUM |
| Local `mlruns` dependency | Ignored local store; code points to different `src/mlruns`; new MLflow blocks writes | Lost lineage and fresh-run failure | HIGH |
| Unused environment variables | Entire `.env` contract is not loaded | Configuration changes have no effect | MEDIUM |
| Dependency incompatibility | Unbounded minimums, Python 3.9 image, Evidently legacy import, MLflow file-store change | Nonrepeatable/failing builds | HIGH |
| Incorrect drift metric indexing | Positional `metrics[1]` assumption | False target status | CRITICAL |
| Incorrect drift threshold semantics | Distance compared to .5 rather than report threshold/.`drift_detected` | False target status | CRITICAL |
| Contradictory severity branches | Target drift forces YELLOW; >5/no-target produces RED | Wrong operational response | CRITICAL |
| Incorrect/invalid API error response | Catch-all handler returns dict, not Response | Secondary failures; inconsistent 500 body | MEDIUM |
| Nullable numeric fields | `Optional[float]` accepts null; XGBoost later fails | Client error becomes 500 | MEDIUM |
| API path/module mismatch | Docs `src.app`; code `src.api.app`; model root mismatch | No serving | HIGH |
| Generated artifacts from older code | Jan artifact dates/old layout vs March current sources | No trustworthy provenance | HIGH |
| Missing-data policy | Four unresolved nulls | Hidden assumptions; inconsistent claims | MEDIUM |
| Target-derived API defaults | Unsupported constants for unavailable leaked features | Severe training-serving skew | HIGH |
| Early stopping result ignored | Both models used all rounds; `evals_result` unused | Capability overstated; dead state | LOW |
| Dead/unused arguments/deps | `base_model` deploy argument, `python-multipart`, reference COPY, named volumes | Maintenance noise | LOW |
| Manual “self-healing” | No scheduler/CI/trigger; runner is subprocess sequence | Automation claim false | HIGH |
| Unicode Windows failure | `validate_setup.py` prints Unicode on cp1252 | Default runner aborts | MEDIUM |
| Docker context mismatch | CSVs ignored; models absent in clone; image/app paths disagree | Container cannot reproduce/run | HIGH |
| Cloud deployment | No Cloud Run or other cloud state/config | Deployment status cannot be claimed | MEDIUM |
| Secrets | Pattern scan clean; `.env` has no credentials | No current secret finding | LOW/positive |

### Dead or unreachable behavior details

- The global exception handler's intended successful return path is not a valid FastAPI/Starlette response path because it returns a plain `dict`.
- `run_tests.py --unit` has no matching marked tests and therefore exercises nothing.
- The documented default `run_pipeline.py` cannot reach its stages on the audited Windows console because validation crashes first; with UTF-8/validation bypassed it reaches the path failures.
- Child-model deployment and child-file creation are reachable in code but were not reached by the supplied run because 2.84% is below the gate.
- Docker Compose's placeholder Prometheus/Grafana blocks are comments, not capabilities.

### API status-code assessment

- `GET /health` correctly intends 503 when no model is loaded, but startup fails before the route can be served.
- Request schema violations handled by Pydantic should return 422.
- Explicit null pricing values pass the schema and later cause an internal 500; these should be 422.
- Feature-count mismatch returns 500, which is appropriate for an internal contract breach.
- The catch-all handler is invalid and should return a JSON response with status 500; as written it can mask the original exception with a second error.

### Secrets and credentials

No secrets were found. The scan covered `.env`, configs, docs, code, local settings, logs, JSON, and MLflow text metadata for common key/token/password/private-key patterns. The GitHub Actions example contains only `${{ secrets.* }}` placeholders.

## 7. Exact recommended repair order

1. Establish provenance before changing behavior: create a real initial commit/branch; decide what data/model artifacts may be versioned; add dataset source/license/download command and SHA-256; preserve the current historical artifacts under an immutable audit label with the generating-code limitation noted.
2. Redesign the forecasting contract: remove `demand_pos_RRP`, `demand_neg_RRP`, and any other feature unavailable at forecast time; document forecast horizon and feature availability; create leakage assertions; retrain all models from scratch. Do not repair documentation metrics before this step because all current accuracy numbers are invalid for forecasting.
3. Fix path ownership and layout: resolve repository root correctly (or use injected settings), remove import-time directory/log writes, and make CLI/API/Docker paths use the same typed configuration.
4. Centralize one production feature transformer and feature schema; import it from training, drift, retraining, API, and tests. Persist and validate the schema/version with the model.
5. Repair drift logic with report-type/key lookup rather than positional indexing; consume Evidently's `drift_detected`; define and unit-test the complete GREEN/YELLOW/RED truth table; report target separately from feature counts.
6. Decide what is actually being monitored: configure named statistical tests/thresholds, compare seasonally matched windows, add performance/residual monitoring when labels arrive, and call the result data drift unless concept drift is directly tested.
7. Create a locked environment compatible with one supported Python version. Pin direct/transitive dependencies, align Docker and development Python, migrate MLflow to SQLite/remote backend (or explicitly accept file-store maintenance mode), and make README install `requirements-dev` for tests.
8. Replace the test suite with production-importing unit tests plus integration tests for all four stages in temporary directories, leakage tests, exact 5% boundary tests, drift truth-table tests, API TestClient tests, and a clean-clone smoke test. Preserve the useful mathematical property tests but remove tautologies.
9. Re-run a leakage-free experiment: publish exact train/validation/holdout dates and counts, compare base/warm-start/from-scratch baselines, quantify uncertainty around MAE improvement, and select using a predeclared multi-metric/business policy.
10. Repair API behavior: eliminate leaked/default target-derived inputs, enforce non-null/cross-field validation, return proper error responses/status codes, add structured logging/request IDs/latency metrics, and verify `/health`, `/predict`, `/info`, docs, and model-version output.
11. Make MLflow lineage real: log source commit/data hashes/config/environment, record the actual parent run ID, use a registry alias or equivalent atomic promotion record, and test rollback. Do not label a string tag as full governance.
12. Rebuild documentation only from regenerated artifacts. Remove placeholder metrics, stale paths, fake example prediction, KS/chi claims, concept/causal claims, unsupported transfer-learning/full-retrain claims, and unmeasured latency/image/build-time numbers. Standardize `>=5.0%` wording.
13. Repair and verify Docker: copy/load the same model path, ensure a fresh checkout can acquire the model, lock dependencies, add container-level API smoke tests, publish image digest/size/build time, and test non-root/read-only behavior with explicit writable mounts.
14. Only after local container verification, add CI and an actual deployment workflow. For Cloud Run, record project, region, service, revision, image digest, URL, IAM posture, health result, and logs; until then state “not deployed.”

## Reproduction command appendix

All commands are read-only against the source repository unless explicitly pointed at `C:\tmp`.

### R01 — Git/fresh-clone state

```powershell
git rev-parse HEAD
git log -1 --oneline
git status --short --ignored
git clone --no-local . C:\tmp\smart_grid_audit_clone_20260719
Get-ChildItem C:\tmp\smart_grid_audit_clone_20260719 -Force
```

### R02 — Data rows, columns, dates, missingness, and hashes

```powershell
python -c "import pandas as pd,hashlib; fs=['data/raw/complete_dataset.csv','data/reference/train_base.csv','data/current/production_stream.csv']; [(print(f,len(d:=pd.read_csv(f,parse_dates=['date'])),len(d.columns),d.date.min(),d.date.max(),d.isna().sum().to_dict(),hashlib.sha256(open(f,'rb').read()).hexdigest())) for f in fs]"
Get-Content data/metadata.json
```

### R03 — Exact split sizes

```powershell
python -c "import pandas as pd; r=pd.read_csv('data/reference/train_base.csv',parse_dates=['date']); c=pd.read_csv('data/current/production_stream.csv',parse_dates=['date']); print(len(r[r.date<'2019-10-01']),len(r[r.date>='2019-10-01'])); print(len(c[c.date<='2020-03-31']),len(c[(c.date>'2020-03-31')&(c.date<='2020-04-30')]),len(c[c.date>'2020-04-30']))"
```

### R04 — MLflow metrics

```powershell
Get-Content mlruns/873719591560824408/24c92b76cbdc4916b60419a15c9a1ec0/metrics/*
Get-Content mlruns/873719591560824408/106147ceebff464b8270d61f8df11a1f/metrics/*
rg -n "Training Metrics|Validation Metrics|Parent Model MAE|Child Model MAE|Improvement|Selected Model" logs/pipeline.log
```

### R05 — Target leakage and feature importance

```powershell
python -c "import pandas as pd,numpy as np; d=pd.read_csv('data/raw/complete_dataset.csv'); e=d.demand-d.demand_pos_RRP-d.demand_neg_RRP; print(len(d),np.abs(e).max(),np.allclose(e,0))"
python -c "import xgboost as x; m=x.Booster(); m.load_model('models/base_model.json'); print(sorted(m.get_score(importance_type='gain').items(),key=lambda z:z[1],reverse=True))"
```

### R06 — Booster rounds and warm-start preservation

```powershell
python -c "import xgboost as x; b=x.Booster(); b.load_model('models/base_model.json'); c=x.Booster(); c.load_model('mlruns/873719591560824408/models/m-dd6b1eeb46f5446790547aa09a85408a/artifacts/model.ubj'); print(b.num_boosted_rounds(),b.attr('best_iteration')); print(c.num_boosted_rounds(),c.attr('best_iteration')); print(b.get_dump()==c.get_dump()[:200])"
```

### R07 — Drift summary and target metric

```powershell
python -c "import json; d=json.load(open('reports/drift_report_20260131_124804.json')); print(d['metrics'][0]); print(d['metrics'][2])"
Get-Content drift_status.json
```

### R08 — Per-column Evidently tests

```powershell
python -c "import json; d=json.load(open('reports/drift_report_20260131_124804.json')); t=d['metrics'][1]['result']['drift_by_columns']; [print(k,v['stattest_name'],v['stattest_threshold'],v['drift_score'],v['drift_detected']) for k,v in t.items()]"
```

### R09 — Production selection

```powershell
Get-Content models/production_metadata.json
Get-FileHash models/base_model.json,models/production_model.json -Algorithm SHA256
Test-Path models/child_model.json
```

### R10 — Tests and coverage evidence

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python -m pytest -p no:cacheprovider -q
python -c "import sqlite3; c=sqlite3.connect('file:.coverage?mode=ro',uri=True); print(c.execute('select id,path from file').fetchall()); print(c.execute('select count(*) from line_bits').fetchone())"
```

### R11 — Static API route enumeration in isolated snapshot

```powershell
C:\tmp\smart_grid_audit_env_20260719\python.exe -c "from src.api.app import app; print([(getattr(r,'methods',None),r.path) for r in app.routes])"
```

### R12 — Static code/config checks

```powershell
rg -n "BASE_DIR|IMPROVEMENT_THRESHOLD|DRIFT_THRESHOLD|metrics\[1\]|drift_score|global_exception_handler|schema_extra|src.app|src/1_process_data|C:\\Users|OneDrive" README.md docs documents/FOR_ME.md src tests *.py *.yml .env.example
rg -n "engineer_features|compute_cyclic_month|CANONICAL_FEATURES" src tests
```

### R13 — Isolated workflow/API attempts

```powershell
C:\tmp\smart_grid_audit_env_20260719\python.exe src/1_process_data.py
C:\tmp\smart_grid_audit_env_20260719\python.exe src/pipeline/1_process_data.py
C:\tmp\smart_grid_audit_env_20260719\Scripts\uvicorn.exe src.app:app --host 0.0.0.0 --port 8000
C:\tmp\smart_grid_audit_env_20260719\Scripts\uvicorn.exe src.api.app:app --host 0.0.0.0 --port 8000
curl.exe -i http://localhost:8000/health
```

### R14 — Credential scan

```powershell
rg -n --hidden -i -g '!.git/**' -g '!*.pyc' "api[_-]?key|secret|password|passwd|token|credential|BEGIN .*PRIVATE KEY|ghp_|sk-" .
```

### R15 — Docker availability/attempt

```powershell
docker --version
docker build -t smart-grid-mlops:latest .
docker run -d -p 8000:8000 --name smart-grid-api smart-grid-mlops:latest
curl.exe -i http://localhost:8000/health
```

### R16 — Documented sample prediction against supplied production model

```powershell
python -c "import xgboost as x,numpy as np; from datetime import datetime; d=datetime.strptime('2020-05-15','%Y-%m-%d'); n=['RRP','demand_pos_RRP','RRP_positive','demand_neg_RRP','RRP_negative','frac_at_neg_RRP','min_temperature','max_temperature','solar_exposure','rainfall','month_sin','month_cos','is_weekend','school_day_enc','holiday_enc']; f=[50,100000,50,0,0,0,12,22,15,0,np.sin(2*np.pi*d.month/12),np.cos(2*np.pi*d.month/12),int(d.weekday()>=5),1,0]; m=x.Booster(); m.load_model('models/production_model.json'); print(m.predict(x.DMatrix([f],feature_names=n))[0])"
```

### R17 — Cyclic distances

```powershell
python -c "import numpy as np; f=lambda m:(np.sin(2*np.pi*m/12),np.cos(2*np.pi*m/12)); d=lambda a,b:np.hypot(f(a)[0]-f(b)[0],f(a)[1]-f(b)[1]); print(d(12,1),d(1,6),d(12,1)/d(1,6))"
```

### R18 — Weekend-demand claim

```powershell
python -c "import pandas as pd; d=pd.read_csv('data/raw/complete_dataset.csv',parse_dates=['date']); w=d.date.dt.weekday>=5; a=d.loc[~w,'demand'].mean(); b=d.loc[w,'demand'].mean(); print(a,b,(a-b)/a*100)"
```

## Final scope note

No source, data, model, report, log, configuration, test, or existing artifact was modified by this audit. No fix was applied. The exact clone and all potentially mutating workflow attempts were isolated under `C:\tmp`; Docker could not be used because no Docker executable was present.
