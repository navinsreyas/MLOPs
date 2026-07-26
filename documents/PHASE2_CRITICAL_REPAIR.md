# Phase 2 critical repair

## Provenance baseline

- Baseline commit: `69ab4082419ce109f00c268e425dd8ea7f6d01cf`
- Baseline subject: `chore: establish audited baseline snapshot`
- Raw data: `data/raw/complete_dataset.csv`
- Raw rows: 2,106
- Raw-data SHA-256: `6DF62E45D66C44EFF2DD6BE180EE7F5061581912F885C9F386100EDBAE5F66BA`
- Leakage identity proof: on all 2,106 rows,
  `demand_pos_RRP + demand_neg_RRP` reconstructs `demand`; the maximum
  absolute floating-point error is `7.275957614183426e-11`.

The baseline commit has not been rewritten or deleted. Secrets, virtual
environments, caches, test coverage, runtime logs, generated MLflow runs, and
regenerable outputs remain excluded by `.gitignore`. Required source data and
the evidence present at the audit baseline were force-added to the baseline.

## Repair commits

The requested focused history is preserved, with two small follow-up repair
commits where verification exposed additional compatibility issues:

1. Baseline snapshot: `69ab4082419ce109f00c268e425dd8ea7f6d01cf`
2. Path correction: `79761c7b3f35f4ebfdf82ea73888e1e76b56df67`
3. Leakage removal and canonical features: `5295dffb0265dbd28b561038b63f2b890d08c1cc`
4. Drift extraction: `7aa6346c77a29c1626a9457692dc74d9b804b293`
5. Production tests: `621cfe7caf06ec77ae58537e3665e4d8ba0448e0`
6. Feature-only drift count correction: `bba2303ea9fbf5821687bff9b0a55a25b37cf4f1`
7. Runtime compatibility hardening: `874b472c58d28791a8c1da2c33f55b0d386ab1cb`
8. Corrected artifacts and this report: the commit containing this file.

## Files changed

Production source and runtime configuration:

- `src/paths.py` (new canonical repository-root and runtime paths)
- `src/features.py` (new canonical feature contract)
- `src/pipeline/1_process_data.py`
- `src/pipeline/2_train_base.py`
- `src/pipeline/3_detect_drift.py`
- `src/pipeline/4_retrain.py`
- `src/api/app.py`
- `run_pipeline.py`
- `validate_setup.py`
- `Dockerfile`

Tests:

- `tests/conftest.py`
- `tests/test_paths_and_splits.py`
- `tests/test_feature_contract.py`
- `tests/test_drift_and_promotion.py`
- `tests/test_api.py`
- removed `tests/test_feature_engineering.py`, whose tests duplicated rather
  than imported production behavior

Regenerated or preserved evidence:

- `data/reference/train_base.csv`
- `data/current/production_stream.csv`
- `data/metadata.json`
- `models/base_model.json`
- `models/child_model.json`
- `models/production_model.json`
- `models/model_metadata.json`
- `models/production_metadata.json`
- `reports/feature_importance.png`
- `reports/predictions_vs_actual.png`
- `reports/parent_vs_child_comparison.png`
- `reports/drift_report_20260720_004220.html`
- `reports/drift_report_20260720_004220.json`
- `drift_status.json`
- `outputs/invalidated_target_leakage_run/` (immutable copy of historical,
  invalid evidence, including the old processed data, models, reports, MLflow
  store, and drift status)
- `PHASE2_CRITICAL_REPAIR.md`

## Canonical paths

`src.paths.REPO_ROOT` is `Path(__file__).resolve().parents[1]`. All production
callers import repository-owned paths from that module. Runtime data, models,
reports, logs, MLflow tracking, and drift status resolve respectively under
`data/`, `models/`, `reports/`, `logs/`, `mlruns/`, and
`drift_status.json` at the repository root. Runtime source contains no personal,
OneDrive, or absolute Windows path.

## Leakage analysis and corrected feature contract

Target column: `demand`.

Excluded leakage fields:

| Field | Creation/dependency proof | Why excluded |
|---|---|---|
| `demand_pos_RRP` | Source analytical field; together with `demand_neg_RRP` it sums to `demand` for every raw row. | It contains a component of the observed target and is unavailable before demand is observed. |
| `demand_neg_RRP` | Source analytical field; together with `demand_pos_RRP` it sums to `demand` for every raw row. | It contains the remaining component of the observed target and is unavailable before demand is observed. |

They remain in raw and processed data only for analytical traceability. The
canonical transformer ignores extra input columns and never emits either field
to training, serving, retraining, or model-input drift monitoring.

Permitted ordered model features:

1. `RRP`
2. `RRP_positive`
3. `RRP_negative`
4. `frac_at_neg_RRP`
5. `min_temperature`
6. `max_temperature`
7. `solar_exposure`
8. `rainfall`
9. `month_sin`
10. `month_cos`
11. `is_weekend`
12. `school_day_enc`
13. `holiday_enc`

- Old feature count: 15
- Corrected feature count: 13

The first eight fields are explicit prediction-time inputs. The last five are
derived centrally from the request date and Y/N calendar flags. The API no
longer accepts either target component and no longer invents defaults for the
remaining market inputs.

## Corrected pipeline rerun

The stages ran in the required order: processing, base training, drift
detection, then challenger retraining. The final challenger step was repeated
after runtime compatibility verification; deterministic metrics were unchanged.

Data and split evidence:

| Window | Dates (inclusive) | Rows |
|---|---:|---:|
| Raw | 2015-01-01 to 2020-10-06 | 2,106 |
| Reference | 2015-01-01 to 2019-12-31 | 1,826 |
| Current | 2020-01-01 to 2020-10-06 | 280 |
| Base training | 2015-01-01 to 2019-09-30 | 1,734 |
| Base validation | 2019-10-01 to 2019-12-31 | 92 |
| Challenger fine-tune | 2020-01-01 to 2020-03-31 | 91 |
| Challenger validation | 2020-04-01 to 2020-04-30 | 30 |
| Parent/child hold-out | 2020-05-01 to 2020-10-06 | 159 |

Four missing weather values (one `solar_exposure`, three `rainfall`) were
forward-filled using past-only observations. The reference/current split is
strictly chronological with no row or date overlap.

Leakage-free base-model metrics:

| Metric | Training | Validation |
|---|---:|---:|
| MAE | 1,969.105115 | 4,603.013478 |
| RMSE | 2,586.031386 | 6,065.558011 |
| MAPE | 1.646891% | 4.160953% |
| R-squared | 0.963983 | 0.692608 |

The base model used 13 features and selected best iteration 172.

Leakage-free drift and retraining results:

- Model-input drift: 11 of 13 features (`84.6154%`)
- Target drift: `true`
- Target test: Wasserstein distance (normalised)
- Target score: `0.2434599423848401`
- Target threshold: `0.1`
- Severity: `RED`
- Parent hold-out MAE: `5789.1294202044055`
- Parent hold-out RMSE: `7358.107801400116`
- Child hold-out MAE: `4006.908199685538`
- Child hold-out RMSE: `5368.646130282071`
- MAE improvement: `30.785651712998668%`
- Promotion boundary: child is selected at `>= 5.0%`
- Selected production model: `CHILD` (`v2.0_covid_adapted`)

The old `14/16` value was not preserved. It mixed target and leaked analytical
columns with model inputs. With target reported separately and leakage removed,
the corrected count is `11/13` model inputs; target drift remains `true`.

## Invalidated historical evidence

The baseline's leakage-contaminated evidence is preserved under
`outputs/invalidated_target_leakage_run/` with its own README. It is historical
only and must not be used to assess forecast quality.

Old invalid base metrics:

| Metric | Training | Validation |
|---|---:|---:|
| MAE | 164.214955 | 665.866559 |
| RMSE | 220.650934 | 1,099.978001 |
| MAPE | 0.137420% | 0.611756% |
| R-squared | 0.999738 | 0.990164 |

Old invalid retraining evidence: parent hold-out MAE `1006.149552`, child
hold-out MAE `977.618970`, reported improvement `2.835620%`, parent retained.

Old drift status: `14/16`, severity `RED`, and
`target_drift = false`. The associated Evidently report actually records
target drift as `true`, proving that the old positional extractor corrupted the
automation status.

## Drift extraction regression

`extract_drift_metrics` locates exactly one `ColumnDriftMetric` whose
`column_name` is `demand`; it consumes that metric's `drift_detected`, score,
test name, and threshold. It also locates `DatasetDriftMetric` and
`DataDriftTable` by identity, validates all 13 canonical model features, and
computes feature drift without counting the target. It does not depend on metric
list position.

The regression test reads the committed
`reports/drift_report_20260720_004220.json` and proves
`target_drift_detected is True`, score `0.2434599423848401`, threshold `0.1`,
and `11/13` model-input drift.

## Test results

Executed with Python 3.11.15 and the project dependencies:

- Collected: 21
- Passed: 21
- Failed: 0
- Skipped: 0

The tests import production functions and cover repository-root resolution,
chronological splitting, the exact split boundary, non-overlap, leakage
exclusion, canonical names/order/count, cyclic month and weekend encoding,
training/API parity, target extraction, the drift-severity truth table, exact
`>= 5.0%` promotion, historical `2.84%` parent retention, missing-model 503,
invalid-request 422, and valid corrected prediction behavior.

The machine's unrelated default Python 3.13 environment did not contain
Evidently, so it cannot collect the drift tests. This is environment setup, not
a skipped or failed project test; the complete dependency environment produced
the counts above.

## API verification

FastAPI was started in-process against the regenerated production model.

| Check | Status | Result |
|---|---:|---|
| Application startup | n/a | Loaded `v2.0_covid_adapted`; 13 feature names matched model metadata and XGBoost. |
| `GET /health` | 200 | Healthy, model loaded. |
| Valid `POST /predict` | 200 | Predicted `118289.23`; response reported `features_used: 13`. |
| Invalid `POST /predict` (`rainfall = -1`) | 422 | Rejected by request validation. |
| `GET /info` | 200 | Reported the canonical 13 ordered feature names. |
| Missing-model `GET /health` | 503 | `Model not loaded`. |
| Missing-model `POST /predict` | 503 | `Model not loaded`. |

Docker was not available on the verification host, so no container build or
container-level smoke test is claimed.

## Remaining HIGH and MEDIUM findings

This phase repairs the CRITICAL findings and the production-test defect needed
to prove them. It does not claim the broader audit is complete.

Remaining HIGH work:

- H1: README still contains placeholder/historical metrics and deployment claims.
- H2: README and supporting docs still contain stale commands/module paths.
- H5: Evidently demonstrates marginal data/target distribution drift, not
  concept drift or COVID causality.
- H6: MLflow remains a local file store without registry aliases, durable remote
  lineage, approval, or rollback controls.
- H7: Docker paths/runtime were corrected, but Docker could not be built or
  smoke-tested on this host.

H3 (source/artifact provenance), H4 (non-production tests), and H8 (duplicated
feature engineering) were repaired in this phase.

Remaining MEDIUM work:

- M3: `.env` configuration is still largely decorative and hard-coded settings
  remain outside the canonical path contract.
- M4: dependencies are not locked/reproducible despite Python/Docker version
  alignment and compatibility fixes.
- M6: authentication, rate limiting, structured telemetry, and related serving
  controls remain absent.
- M7: stale personal paths remain in historical documentation/evidence; the
  archived copies are intentionally preserved as audit history.
- M8: orchestration is still a manual subprocess runner rather than a scheduler.
- M9: the 5% promotion rule still lacks statistical uncertainty analysis.

M1 (split boundaries), M2 (weather missing-data handling), M5 (API validation
and error responses), and M10 (unsafe serving defaults) were repaired for the
critical pipeline contract in this phase.

No SQL, Power BI, Excel, Cloud Run, Australian market extension, or other new
product feature was added.
