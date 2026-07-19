"""Shared production-shaped inputs for the regression suite."""

import pandas as pd
import pytest


@pytest.fixture
def source_row() -> dict:
    return {
        "date": "2020-05-15",
        "demand": 120000.0,
        "RRP": 45.0,
        "demand_pos_RRP": 119500.0,
        "RRP_positive": 45.0,
        "demand_neg_RRP": 500.0,
        "RRP_negative": -2.0,
        "frac_at_neg_RRP": 0.02,
        "min_temperature": 12.0,
        "max_temperature": 22.0,
        "solar_exposure": 15.0,
        "rainfall": 0.0,
        "school_day": "Y",
        "holiday": "N",
    }


@pytest.fixture
def source_frame(source_row) -> pd.DataFrame:
    return pd.DataFrame([source_row])
