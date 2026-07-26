# Testing Guide - Smart Grid MLOps Pipeline

## Overview

This document describes the testing strategy for the pipeline's leakage-free feature contract,
path resolution, drift-detection regression, and serving API.

**Test Results: 21/21 tests passing** (collected 21, passed 21, failed 0, skipped 0 — verified
2026-07-25 in a dependency-complete environment; see `documents/PHASE2_CRITICAL_REPAIR.md` and
`requirements.txt`/`requirements-dev.txt` for the exact pinned environment this was verified
against).

**`tests/test_feature_engineering.py` (the file this guide used to describe, 15 tests) was
removed in the 2026-07-20 leakage repair.** It re-implemented cyclic-month encoding and a
hardcoded 15-feature list locally instead of importing `src/`, and one of its tests
(`test_feature_order_training_vs_serving`) compared a list to itself — a tautology that could
never fail. It was replaced by four test modules that import the real production code directly:
`tests/test_feature_contract.py`, `tests/test_paths_and_splits.py`,
`tests/test_drift_and_promotion.py`, and `tests/test_api.py`.

---

## Test Modules

### 1. `tests/test_feature_contract.py` (7 tests) — the feature recipe

Imports `src.features.build_feature_frame` and `src.api.app.request_to_feature_array` directly.

#### `test_leakage_columns_are_excluded_from_model_inputs`
**What it tests:** `demand_pos_RRP` and `demand_neg_RRP` never appear in the model feature frame.

**Why it matters:** These two source columns are analytical decompositions that sum to the target
`demand` for every row (verified on all 2,106 raw rows, max floating-point error `7.28e-11`) — they
are unavailable before demand is observed, so using them as model inputs was exact target leakage.
This test is the regression guard against that bug ever coming back.

#### `test_canonical_feature_names_order_and_count`
**What it tests:** The feature frame has exactly 13 columns, in the canonical order:

1. `RRP`
2. `RRP_positive`
3. `RRP_negative`
4. `frac_at_neg_RRP`
5. `min_temperature`
6. `max_temperature`
7. `solar_exposure`
8. `rainfall`
9. `month_sin` (cyclic)
10. `month_cos` (cyclic)
11. `is_weekend`
12. `school_day_enc`
13. `holiday_enc`

**Why it matters:** XGBoost is order-sensitive — if training and serving disagree on column
order, predictions are silently wrong, not erroring.

#### `test_cyclic_and_weekend_encoding` (parametrized, 3 cases)
**What it tests:** For three sample dates, `sin² + cos² == 1` (Pythagorean identity, proves no
numerical corruption in the cyclic encoding) and the weekend flag is correct (`2020-01-04`
Saturday, `2020-01-05` Sunday → 1; `2020-01-06` Monday → 0).

#### `test_training_and_api_feature_vectors_are_identical`
**What it tests:** For the same input row, `src.features.build_feature_frame` (used by
training/drift) and `src.api.app.request_to_feature_array` (used by serving) produce byte-identical
output.

**Why it matters:** This is the direct replacement for the old tautological
`test_feature_order_training_vs_serving` — it actually calls both code paths and compares their
output, instead of comparing one list to itself.

#### `test_feature_validation_rejects_invalid_binary_flag`
**What it tests:** A `school_day`/`holiday` value outside `{'Y', 'N'}` is rejected.

---

### 2. `tests/test_paths_and_splits.py` (4 tests) — repo-root resolution and the time split

#### `test_repository_root_is_canonical_and_cwd_independent`
**What it tests:** `src.paths.REPO_ROOT` resolves to the same directory regardless of the caller's
current working directory.

**Why it matters:** The pre-repair pipeline computed `BASE_DIR` as `Path(__file__).parent.parent`
from `src/pipeline/*.py`, which resolved to `src/`, not the repository root — every stage and the
API failed to find their own data/models. This test guards against that class of bug.

#### `test_split_is_chronological`, `test_split_boundary_assigns_2020_01_01_to_current`, `test_split_has_no_row_or_date_overlap`
**What they test:** The reference/current split is strictly chronological, `2020-01-01` lands in
`current` (the split rule is `reference < split_date; current >= split_date`), and the two sets
never overlap in dates.

---

### 3. `tests/test_drift_and_promotion.py` (7 tests) — drift extraction and the promotion gate

#### `test_committed_evidently_report_extracts_target_drift_true`
**What it tests:** Reads the real committed `reports/drift_report_20260720_004220.json` and
asserts `extract_drift_metrics` returns `n_drifted_features == 11`, `target_drift_detected is
True`, `target_stattest_name == "Wasserstein distance (normed)"`, score `≈0.2435`, threshold
`0.1` — and that `"demand"` is not counted among the 13 model-input features.

**Why it matters:** The pre-repair extractor read the Evidently report **positionally**
(`metrics[0]`, `metrics[1]`), which happened to land on the wrong metric and produced a false
`target_drift: false`. The corrected extractor finds each metric by identity (`metric ==
'DatasetDriftMetric'`; target by `column_name == 'demand'`) and this test pins the exact
corrected numbers against the real artifact so that bug can't silently return.

#### `test_drift_severity_policy` (parametrized, 4 cases)
**What it tests:** The GREEN/YELLOW/RED truth table: `(2, False)→GREEN`, `(2, True)→YELLOW`,
`(6, False)→YELLOW`, `(6, True)→RED`. RED requires **both** more than 5 drifted features **and**
target drift — the pre-repair version made RED and YELLOW's conditions swap the target-drift
requirement in a way that contradicted the documented intent; the real run (11 drifted, target
drift true) exercises exactly the RED case.

#### `test_exactly_five_percent_improvement_promotes_child`
**What it tests:** A synthetic 100.0 → 95.0 MAE improvement (exactly 5.0%) promotes the child —
proves the boundary is `>=`, not `>`.

#### `test_2_84_percent_improvement_retains_parent`
**What it tests:** A synthetic 1006.15 → 977.62 MAE improvement (2.84%, below the 5.0% gate)
retains the parent. This is a fixed regression input (not a claim about the current production
run) — it documents the exact scenario from the pre-repair, leakage-contaminated evaluation,
preserved here as a boundary-condition test. The real, current leakage-free run produced a much
larger improvement (30.79%, parent MAE 5,789.13 → child MAE 4,006.91) and the child was promoted
to production (`models/production_metadata.json` → `"deployed_model": "child"`,
`"model_version": "v2.0_covid_adapted"`).

---

### 4. `tests/test_api.py` (3 tests) — the serving contract

Uses `fastapi.testclient.TestClient` against the real `src.api.app` app.

#### `test_missing_model_returns_503`
**What it tests:** `/health` returns 503 when no model is loaded.

#### `test_invalid_request_returns_422`
**What it tests:** A request with `rainfall = -1.0` is rejected by Pydantic validation.

#### `test_valid_corrected_prediction_uses_13_features`
**What it tests:** A valid request (all 10 required fields, including the market fields `RRP`,
`RRP_positive`, `RRP_negative`, `frac_at_neg_RRP` — none of which are optional or defaulted
anymore) returns 200 with `features_used == 13`.

**Why it matters:** The pre-repair API made six pricing fields `Optional` with fabricated
defaults (one of which, `demand_pos_RRP=100000.0`, defaulted an actual leakage column). The
corrected API requires real market data and returns 422 if it's missing, instead of silently
substituting a guess.

---

## Running Tests

### Quick Start

```bash
# Run all tests
python -m pytest -v

# Run with detailed output
python -m pytest -vv

# Run with coverage report
python -m pytest --cov=src --cov-report=html
```

### Using the Test Runner

```bash
# Run all tests
python run_tests.py

# Run with coverage
python run_tests.py --coverage

# Run verbose
python run_tests.py --verbose

# Show available markers
python run_tests.py --markers
```

---

## Test Output

### Successful Run

Reproduced 2026-07-25 in a fresh virtual environment built from the pinned `requirements.txt` +
`requirements-dev.txt`:

```
============================= test session starts =============================
platform win32 -- Python 3.11.15, pytest-9.1.1, pluggy-1.6.0
collected 21 items

tests\test_api.py ...                                                    [ 14%]
tests\test_drift_and_promotion.py .......                                [ 47%]
tests\test_feature_contract.py .......                                   [ 80%]
tests\test_paths_and_splits.py ....                                      [100%]

======================= 21 passed, 3 warnings in 22.41s =======================
```

---

## Portfolio Presentation Tips

### Highlighting Systems Thinking

When presenting this to recruiters/interviewers, emphasize:

1. **Found and fixed my own bug:**
   - "I discovered exact target leakage in my own pipeline — two source columns summed to the
     label and were being used as model features. I removed them, re-derived a 13-feature
     contract, and re-ran the full pipeline end to end."
   - "I found that my drift-detection code was reading the wrong Evidently metric by list
     position, silently inverting the target-drift status — and fixed it to look up metrics by
     identity instead."

2. **Tests import production code, not copies:**
   - "Every test imports `src.features`, `src.paths`, `src.pipeline.*`, or `src.api.app` directly
     — there's no local reimplementation of the logic being tested."
   - "The training/serving consistency test actually calls both code paths on the same input and
     compares their output, instead of comparing a list to itself."

3. **Mathematical Rigor:**
   - "I validated the Pythagorean identity (sin² + cos² = 1) holds for the cyclic month encoding
     on real sample dates."

4. **Production Robustness:**
   - "I validated the exact `>= 5.0%` promotion boundary and a historical below-threshold
     scenario as regression tests, so the promotion gate's edge cases are pinned."

### Demo Flow

1. **Show the test files:** `tests/test_feature_contract.py`, `tests/test_drift_and_promotion.py`
2. **Run the tests:** `python run_tests.py --verbose`
3. **Explain key tests:**
   - `test_leakage_columns_are_excluded_from_model_inputs` — proves the leakage bug can't come back
   - `test_committed_evidently_report_extracts_target_drift_true` — pins the corrected drift
     numbers against the real committed report
   - `test_training_and_api_feature_vectors_are_identical` — proves training and serving can't
     silently diverge
4. **Show test coverage:** `python run_tests.py --coverage`

---

## Next Steps

To extend testing:

1. **Integration Tests:**
   - Test full pipeline end-to-end
   - Validate data processing → training → drift detection → retraining

2. **Model Tests:**
   - Test model predictions on known samples
   - Validate model reproducibility (same inputs → same outputs)

3. **Performance Tests:**
   - Benchmark feature engineering speed
   - Test API latency under load

---

## File Structure

```
tests/
├── __init__.py                      # Package init
├── conftest.py                      # Shared pytest fixtures
├── test_feature_contract.py         # Feature contract & leakage exclusion (7 tests)
├── test_paths_and_splits.py         # Repo-root resolution & time split (4 tests)
├── test_drift_and_promotion.py      # Drift extraction & promotion gate (7 tests)
└── test_api.py                      # FastAPI serving contract (3 tests)

pytest.ini                            # Pytest configuration
run_tests.py                          # Test runner script
requirements-dev.txt                  # pytest, pytest-cov (on top of requirements.txt)
docs/TESTING.md                       # This file
```

---

## Continuous Integration (CI/CD)

Not yet implemented — no `.github/workflows/` exists in this repository. To add automated testing
to GitHub Actions:

```yaml
# .github/workflows/test.yml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
        with:
          python-version: '3.11'
      - run: pip install -r requirements.txt -r requirements-dev.txt
      - run: pytest tests/ --cov=src --cov-report=xml
      - uses: codecov/codecov-action@v2
```

---

## Summary

**21/21 tests passing**, importing production code directly, covering:
- Leakage exclusion and the 13-feature canonical contract
- Repository-root path resolution and the chronological time split
- Drift-metric extraction by identity (not list position) and the GREEN/YELLOW/RED severity
  truth table, pinned against the real committed drift report
- The exact `>= 5.0%` promotion boundary
- The FastAPI serving contract, including required (not defaulted) market inputs
