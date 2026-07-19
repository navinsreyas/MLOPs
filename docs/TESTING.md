# Testing Guide - Smart Grid MLOps Pipeline

## Overview

This document describes the testing strategy for validating the "Applied Systems Thinking" logic in the feature engineering pipeline.

**Test Results: ✅ 15/15 tests passing**

---

## Test Categories

### 1. **Cyclic Encoding Tests** (Systems Thinking Validation)

Tests that validate the cyclic month encoding preserves seasonal topology:

#### ✅ `test_december_january_proximity`
**What it tests:** December (12) and January (1) are closer in cyclic space than January and June.

**Why it matters:** In linear encoding, Dec and Jan are 11 units apart. In cyclic encoding, they should be adjacent (one rotation). This proves the model understands seasonal continuity.

**Result:**
```
Dec-Jan distance: 0.2181
Jan-Jun distance: 1.7321
Ratio: 0.13x closer (13% of the distance)
```

#### ✅ `test_opposite_months_are_far`
**What it tests:** Opposite months (6 months apart) are maximally distant.

**Why it matters:** January and July are opposite seasons. They should be far apart in cyclic space.

#### ✅ `test_cyclic_symmetry`
**What it tests:** `Distance(Dec, Jan) == Distance(Jan, Dec)`

**Why it matters:** Ensures the encoding is mathematically sound and symmetric.

#### ✅ `test_all_months_unique`
**What it tests:** All 12 months have unique (sin, cos) representations.

**Why it matters:** No collisions - each month has a distinct encoding.

#### ✅ `test_cyclic_values_in_range`
**What it tests:** sin/cos values are in valid range [-1, 1].

**Why it matters:** Ensures numerical stability and valid trigonometric values.

---

### 2. **Date Parsing Tests** (Robustness Validation)

Tests that validate edge cases and production robustness:

#### ✅ `test_leap_year_february_29`
**What it tests:** Feb 29, 2020 (leap year) parses without errors.

**Why it matters:** Critical for production - prevents crashes on edge dates.

**Result:**
```
Leap year date (2020-02-29) handled correctly
Month: 2, sin: 0.5000, cos: 0.8660
```

#### ✅ `test_year_boundary_dates`
**What it tests:** Jan 1 and Dec 31 parse correctly.

**Why it matters:** Year boundaries are high-traffic dates in production.

#### ✅ `test_invalid_date_raises_error`
**What it tests:** Invalid dates (e.g., 2021-02-29) raise `ValueError`.

**Why it matters:** Fail-fast validation prevents silent errors downstream.

#### ✅ `test_weekend_detection`
**What it tests:** Saturday and Sunday are correctly marked as weekends.

**Why it matters:** Weekend flag is a key feature for demand patterns.

---

### 3. **Feature Consistency Tests** (Training vs Serving)

Tests that validate consistency between training ([2_train_base.py](src/2_train_base.py)) and serving ([app.py](src/app.py)):

#### ✅ `test_feature_count`
**What it tests:** Feature engineering produces exactly 15 features.

**Expected features:**
1. `RRP` (Reserve Reliability Price)
2. `demand_pos_RRP`
3. `RRP_positive`
4. `demand_neg_RRP`
5. `RRP_negative`
6. `frac_at_neg_RRP`
7. `min_temperature`
8. `max_temperature`
9. `solar_exposure`
10. `rainfall`
11. `month_sin` (cyclic)
12. `month_cos` (cyclic)
13. `is_weekend`
14. `school_day_enc`
15. `holiday_enc`

#### ✅ `test_feature_order_training_vs_serving`
**What it tests:** Training and serving use identical feature order.

**Why it matters:** **CRITICAL** - XGBoost is order-sensitive! If feature order differs, predictions will be completely wrong.

#### ✅ `test_categorical_encoding_consistency`
**What it tests:** `Y -> 1`, `N -> 0` for categorical flags.

**Why it matters:** Ensures consistent encoding between training and serving.

#### ✅ `test_feature_engineering_end_to_end`
**What it tests:** End-to-end feature engineering produces valid output.

**Validates:**
- Correct number of features (15)
- All values are numeric
- Cyclic values in range [-1, 1]
- Binary flags are 0 or 1

---

### 4. **Production Readiness Tests**

Additional tests for robustness:

#### ✅ `test_missing_data_handling`
**What it tests:** Optional pricing features use sensible defaults.

**Defaults:**
- `RRP`: 50.0
- `demand_pos_RRP`: 100000.0
- `frac_at_neg_RRP`: 0.0

#### ✅ `test_numerical_stability`
**What it tests:** `sin² + cos² = 1` (Pythagorean identity).

**Why it matters:** Validates numerical stability of cyclic encoding.

---

## Running Tests

### Quick Start

```bash
# Run all tests
python -m pytest tests/test_feature_engineering.py -v

# Run with detailed output
python -m pytest tests/test_feature_engineering.py -vv

# Run with coverage report
python -m pytest tests/test_feature_engineering.py --cov=src --cov-report=html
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

```
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.0.2, pluggy-1.6.0
collected 15 items

tests/test_feature_engineering.py::TestCyclicEncoding::test_december_january_proximity PASSED [  6%]
tests/test_feature_engineering.py::TestCyclicEncoding::test_opposite_months_are_far PASSED [ 13%]
tests/test_feature_engineering.py::TestCyclicEncoding::test_cyclic_symmetry PASSED [ 20%]
tests/test_feature_engineering.py::TestCyclicEncoding::test_all_months_unique PASSED [ 26%]
tests/test_feature_engineering.py::TestCyclicEncoding::test_cyclic_values_in_range PASSED [ 33%]
tests/test_feature_engineering.py::TestDateParsing::test_leap_year_february_29 PASSED [ 40%]
tests/test_feature_engineering.py::TestDateParsing::test_year_boundary_dates PASSED [ 46%]
tests/test_feature_engineering.py::TestDateParsing::test_invalid_date_raises_error PASSED [ 53%]
tests/test_feature_engineering.py::TestDateParsing::test_weekend_detection PASSED [ 60%]
tests/test_feature_engineering.py::TestFeatureConsistency::test_feature_count PASSED [ 66%]
tests/test_feature_engineering.py::TestFeatureConsistency::test_feature_order_training_vs_serving PASSED [ 73%]
tests/test_feature_engineering.py::TestFeatureConsistency::test_categorical_encoding_consistency PASSED [ 80%]
tests/test_feature_engineering.py::TestFeatureConsistency::test_feature_engineering_end_to_end PASSED [ 86%]
tests/test_feature_engineering.py::TestProductionReadiness::test_missing_data_handling PASSED [ 93%]
tests/test_feature_engineering.py::TestProductionReadiness::test_numerical_stability PASSED [100%]

============================= 15 passed in 1.31s ==============================
```

---

## Portfolio Presentation Tips

### Highlighting Systems Thinking

When presenting this to recruiters/interviewers, emphasize:

1. **Mathematical Rigor:**
   - "I validated that December and January are 13% of the distance apart compared to January and June in cyclic space"
   - "I ensured the Pythagorean identity (sin² + cos² = 1) holds for all months"

2. **Production Robustness:**
   - "I tested leap year handling (Feb 29) to prevent production crashes"
   - "I validated feature order consistency between training and serving to prevent silent errors"

3. **Domain Knowledge:**
   - "Cyclic encoding is critical because energy demand in December is similar to January (winter), not June (summer)"
   - "Linear encoding would treat Dec-Jan as 11 units apart, breaking seasonality"

4. **Testing Philosophy:**
   - "I didn't just test that the code works - I tested that the Systems Thinking is correct"
   - "These tests validate assumptions, not just implementation"

### Demo Flow

1. **Show the test file:** `tests/test_feature_engineering.py`
2. **Run the tests:** `python run_tests.py --verbose`
3. **Explain key tests:**
   - `test_december_january_proximity` - proves cyclic encoding works
   - `test_leap_year_february_29` - shows production robustness
   - `test_feature_order_training_vs_serving` - prevents silent errors
4. **Show test coverage:** `python run_tests.py --coverage`

---

## Next Steps

To extend testing:

1. **Integration Tests:**
   - Test full pipeline end-to-end
   - Validate data processing → training → drift detection → retraining

2. **API Tests:**
   - Test FastAPI endpoints with `pytest-asyncio`
   - Validate request/response schemas

3. **Model Tests:**
   - Test model predictions on known samples
   - Validate model reproducibility (same inputs → same outputs)

4. **Performance Tests:**
   - Benchmark feature engineering speed
   - Test API latency under load

---

## File Structure

```
tests/
├── __init__.py                      # Package init
├── test_feature_engineering.py      # Feature engineering tests (15 tests)
└── conftest.py                      # (Future) pytest fixtures

pytest.ini                            # Pytest configuration
run_tests.py                          # Test runner script
TESTING.md                            # This file
```

---

## Continuous Integration (CI/CD)

To add automated testing to GitHub Actions:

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
      - run: pip install -r requirements.txt
      - run: pytest tests/ --cov=src --cov-report=xml
      - uses: codecov/codecov-action@v2
```

---

## Summary

**✅ All 15 tests passing**

This testing suite validates that your MLOps pipeline demonstrates:
- ✅ Mathematical correctness (cyclic encoding)
- ✅ Production robustness (leap years, edge cases)
- ✅ Consistency (training vs serving)
- ✅ Systems thinking (seasonal topology)

These tests prove your understanding goes beyond "code that works" to "code that thinks."
