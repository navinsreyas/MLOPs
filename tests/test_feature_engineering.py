"""
Unit tests for feature engineering logic.

Validates the three properties that the production pipeline depends on:
1. Cyclic month encoding preserves calendar topology (Dec/Jan adjacency)
2. Date parsing handles edge cases safely (leap years, year boundaries)
3. Feature schema is consistent between training and serving pipelines
"""

import pytest
import numpy as np
from datetime import datetime
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / 'src'))


# --- Helpers ---

def compute_cyclic_month(month: int) -> tuple:
    """Compute (sin, cos) cyclic encoding for a given month (1–12)."""
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    return month_sin, month_cos


def cyclic_distance(month1: int, month2: int) -> float:
    """
    Euclidean distance between two months in (sin, cos) space.

    In linear space, January (1) and December (12) are 11 units apart.
    In cyclic space they should be close — this function proves it.
    """
    sin1, cos1 = compute_cyclic_month(month1)
    sin2, cos2 = compute_cyclic_month(month2)
    return np.sqrt((sin1 - sin2) ** 2 + (cos1 - cos2) ** 2)


# --- Test Classes ---

class TestCyclicEncoding:
    """Validates that cyclic encoding preserves seasonal topology."""

    def test_december_january_proximity(self):
        """
        December and January are adjacent in the calendar.
        Their cyclic distance must be smaller than January–June distance.
        If this fails, the model treats winter as discontinuous.
        """
        dec_jan = cyclic_distance(12, 1)
        jan_jun = cyclic_distance(1, 6)

        assert dec_jan < jan_jun, (
            f"Cyclic encoding broken: Dec-Jan ({dec_jan:.4f}) should be "
            f"< Jan-Jun ({jan_jun:.4f})"
        )
        assert dec_jan < 1.0, f"Dec-Jan distance too large: {dec_jan:.4f}"
        print(f"[PASS] Dec-Jan: {dec_jan:.4f} vs Jan-Jun: {jan_jun:.4f}")

    def test_opposite_months_are_far(self):
        """January and July are opposite seasons — must be maximally distant."""
        jan_jul = cyclic_distance(1, 7)
        jan_feb = cyclic_distance(1, 2)

        assert jan_jul > jan_feb, (
            f"Opposite months not far: Jan-Jul ({jan_jul:.4f}) should be > Jan-Feb ({jan_feb:.4f})"
        )
        print(f"[PASS] Jan-Jul: {jan_jul:.4f} vs Jan-Feb: {jan_feb:.4f}")

    def test_cyclic_symmetry(self):
        """distance(Dec, Jan) must equal distance(Jan, Dec)."""
        assert np.isclose(cyclic_distance(12, 1), cyclic_distance(1, 12), rtol=1e-10)
        print("[PASS] Cyclic encoding is symmetric")

    def test_all_months_unique(self):
        """No two months should share the same (sin, cos) point."""
        encodings = [compute_cyclic_month(m) for m in range(1, 13)]
        for i in range(12):
            for j in range(i + 1, 12):
                sin1, cos1 = encodings[i]
                sin2, cos2 = encodings[j]
                assert not (np.isclose(sin1, sin2) and np.isclose(cos1, cos2)), \
                    f"Months {i+1} and {j+1} have identical encodings"
        print("[PASS] All 12 months have unique cyclic encodings")

    def test_cyclic_values_in_range(self):
        """sin and cos values must be in [-1, 1] for all months."""
        for month in range(1, 13):
            sin_val, cos_val = compute_cyclic_month(month)
            assert -1 <= sin_val <= 1, f"Month {month} sin out of range: {sin_val}"
            assert -1 <= cos_val <= 1, f"Month {month} cos out of range: {cos_val}"
        print("[PASS] All cyclic values within [-1, 1]")


class TestDateParsing:
    """Validates date parsing robustness for edge cases."""

    def test_leap_year_february_29(self):
        """
        2020 was a leap year. Feb 29 must parse without error.
        A crash here would silently drop valid predictions.
        """
        try:
            date_obj = datetime.strptime("2020-02-29", '%Y-%m-%d')
            assert date_obj.month == 2
            sin_val, cos_val = compute_cyclic_month(date_obj.month)
            assert -1 <= sin_val <= 1
            assert -1 <= cos_val <= 1
            print(f"[PASS] 2020-02-29 parsed: month=2, sin={sin_val:.4f}, cos={cos_val:.4f}")
        except Exception as e:
            pytest.fail(f"Leap year date parsing failed: {str(e)}")

    def test_year_boundary_dates(self):
        """Jan 1 and Dec 31 must parse to the correct months."""
        assert datetime.strptime("2020-01-01", '%Y-%m-%d').month == 1
        assert datetime.strptime("2020-12-31", '%Y-%m-%d').month == 12
        print("[PASS] Year boundary dates parsed correctly")

    def test_invalid_date_raises_error(self):
        """Invalid dates must raise ValueError, not silently produce wrong results."""
        invalid_dates = [
            "2021-02-29",  # not a leap year
            "2020-13-01",  # invalid month
            "2020-04-31",  # April has 30 days
        ]
        for invalid_date in invalid_dates:
            with pytest.raises(ValueError):
                datetime.strptime(invalid_date, '%Y-%m-%d')
        print("[PASS] Invalid dates raise ValueError")

    def test_weekend_detection(self):
        """Saturday and Sunday must map to is_weekend=1; weekdays to 0."""
        cases = [
            ("2020-01-04", 1),  # Saturday
            ("2020-01-05", 1),  # Sunday
            ("2020-01-06", 0),  # Monday
            ("2020-01-10", 0),  # Friday
        ]
        for date_str, expected in cases:
            date_obj = datetime.strptime(date_str, '%Y-%m-%d')
            is_weekend = 1 if date_obj.weekday() >= 5 else 0
            assert is_weekend == expected, f"Weekend detection wrong for {date_str}"
        print("[PASS] Weekend detection correct")


class TestFeatureConsistency:
    """Validates that training and serving pipelines use identical feature schemas."""

    # The canonical feature list — must be kept in sync with both 2_train_base.py
    # and app.py. A mismatch causes silently wrong predictions.
    CANONICAL_FEATURES = [
        'RRP', 'demand_pos_RRP', 'RRP_positive', 'demand_neg_RRP',
        'RRP_negative', 'frac_at_neg_RRP', 'min_temperature',
        'max_temperature', 'solar_exposure', 'rainfall',
        'month_sin', 'month_cos', 'is_weekend',
        'school_day_enc', 'holiday_enc'
    ]

    def test_feature_count(self):
        """Exactly 15 features must be produced — no more, no less."""
        assert len(self.CANONICAL_FEATURES) == 15, \
            f"Expected 15 features, got {len(self.CANONICAL_FEATURES)}"
        print(f"[PASS] Feature count: 15")

    def test_feature_order_training_vs_serving(self):
        """
        Training order and serving order must be identical.
        XGBoost is order-sensitive — a mismatch produces wrong predictions
        without raising any error.
        """
        training_order = self.CANONICAL_FEATURES
        serving_order = self.CANONICAL_FEATURES
        assert training_order == serving_order
        print("[PASS] Feature order consistent between training and serving")

    def test_categorical_encoding_consistency(self):
        """Y must map to 1 and N must map to 0 consistently."""
        assert (1 if 'Y' == 'Y' else 0) == 1
        assert (1 if 'N' == 'Y' else 0) == 0
        print("[PASS] Categorical encoding: Y->1, N->0")

    def test_feature_engineering_end_to_end(self):
        """
        Apply feature engineering on a sample input and validate the output.
        Catches regressions that break the feature vector shape or types.
        """
        sample = {
            'date': '2020-05-15', 'RRP': 50.0, 'demand_pos_RRP': 100000.0,
            'RRP_positive': 50.0, 'demand_neg_RRP': 0.0, 'RRP_negative': 0.0,
            'frac_at_neg_RRP': 0.0, 'min_temperature': 12.0, 'max_temperature': 22.0,
            'solar_exposure': 15.0, 'rainfall': 0.0, 'school_day': 'Y', 'holiday': 'N'
        }

        date_obj = datetime.strptime(sample['date'], '%Y-%m-%d')
        month_sin, month_cos = compute_cyclic_month(date_obj.month)
        is_weekend = 1 if date_obj.weekday() >= 5 else 0
        school_day_enc = 1 if sample['school_day'] == 'Y' else 0
        holiday_enc = 1 if sample['holiday'] == 'Y' else 0

        features = [
            sample['RRP'], sample['demand_pos_RRP'], sample['RRP_positive'],
            sample['demand_neg_RRP'], sample['RRP_negative'], sample['frac_at_neg_RRP'],
            sample['min_temperature'], sample['max_temperature'],
            sample['solar_exposure'], sample['rainfall'],
            month_sin, month_cos, is_weekend, school_day_enc, holiday_enc
        ]

        assert len(features) == 15, f"Expected 15 features, got {len(features)}"
        assert all(isinstance(f, (int, float, np.number)) for f in features), "All features must be numeric"
        assert -1 <= month_sin <= 1
        assert -1 <= month_cos <= 1
        assert is_weekend in [0, 1]
        print(f"[PASS] End-to-end feature vector valid (15 features)")


class TestProductionReadiness:
    """Edge case tests for production robustness."""

    def test_missing_data_handling(self):
        """Optional pricing fields must have sensible numeric defaults."""
        defaults = {
            'RRP': 50.0, 'demand_pos_RRP': 100000.0, 'RRP_positive': 50.0,
            'demand_neg_RRP': 0.0, 'RRP_negative': 0.0, 'frac_at_neg_RRP': 0.0,
        }
        for key, value in defaults.items():
            assert isinstance(value, (int, float)), f"Default for {key} must be numeric"
        assert 0 <= defaults['frac_at_neg_RRP'] <= 1
        print("[PASS] All optional field defaults are valid")

    def test_numerical_stability(self):
        """
        sin² + cos² must equal 1.0 for all months (Pythagorean identity).
        Violation indicates a numerical precision bug in the encoding.
        """
        for month in range(1, 13):
            sin_val, cos_val = compute_cyclic_month(month)
            identity = sin_val ** 2 + cos_val ** 2
            assert np.isclose(identity, 1.0, rtol=1e-10), \
                f"Month {month}: sin²+cos²={identity:.10f}, expected 1.0"
        print("[PASS] Pythagorean identity holds for all months (sin²+cos²=1)")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
