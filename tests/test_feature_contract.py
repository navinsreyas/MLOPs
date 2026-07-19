"""Tests that exercise the production feature module and API adapter."""

import numpy as np
import pandas as pd
import pytest

from src.api.app import PredictionRequest, request_to_feature_array
from src.features import (
    LEAKAGE_COLUMNS,
    MODEL_FEATURE_COUNT,
    MODEL_FEATURE_NAMES,
    PERMITTED_SOURCE_INPUTS,
    build_feature_frame,
)


def test_leakage_columns_are_excluded_from_model_inputs(source_frame):
    output = build_feature_frame(source_frame, include_target=True)
    assert set(LEAKAGE_COLUMNS).isdisjoint(output.columns)
    assert "demand" in output.columns


def test_canonical_feature_names_order_and_count(source_frame):
    output = build_feature_frame(source_frame)
    assert output.columns.tolist() == list(MODEL_FEATURE_NAMES)
    assert output.shape[1] == MODEL_FEATURE_COUNT == 13


@pytest.mark.parametrize(
    ("date", "expected_weekend"),
    [("2020-01-04", 1), ("2020-01-05", 1), ("2020-01-06", 0)],
)
def test_cyclic_and_weekend_encoding(source_row, date, expected_weekend):
    source_row["date"] = date
    output = build_feature_frame(pd.DataFrame([source_row])).iloc[0]
    assert np.isclose(output["month_sin"] ** 2 + output["month_cos"] ** 2, 1.0)
    assert output["is_weekend"] == expected_weekend


def test_training_and_api_feature_vectors_are_identical(source_row):
    training_vector = build_feature_frame(pd.DataFrame([source_row])).to_numpy()[0]
    request_data = {key: source_row[key] for key in PERMITTED_SOURCE_INPUTS}
    request_data["date"] = source_row["date"]
    serving_vector = request_to_feature_array(PredictionRequest(**request_data))
    np.testing.assert_allclose(serving_vector, training_vector)


def test_feature_validation_rejects_invalid_binary_flag(source_row):
    source_row["school_day"] = "MAYBE"
    with pytest.raises(ValueError, match="school_day"):
        build_feature_frame(pd.DataFrame([source_row]))
