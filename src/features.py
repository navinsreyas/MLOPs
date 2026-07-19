"""Production feature contract shared by training, monitoring, and serving.

The source dataset contains two analytical demand decomposition columns whose
sum reconstructs the prediction target. They remain available in source and
processed data for auditability, but this module never emits them as model or
drift inputs.
"""

from typing import Mapping

import numpy as np
import pandas as pd


DATE_COLUMN = "date"
TARGET_COLUMN = "demand"

LEAKAGE_COLUMNS = ("demand_pos_RRP", "demand_neg_RRP")

EXCLUDED_FEATURE_REASONS: Mapping[str, str] = {
    "demand_pos_RRP": (
        "Analytical-only target component; demand_pos_RRP + demand_neg_RRP "
        "reconstructs demand and is unavailable before the target is observed."
    ),
    "demand_neg_RRP": (
        "Analytical-only target component; demand_pos_RRP + demand_neg_RRP "
        "reconstructs demand and is unavailable before the target is observed."
    ),
}

NUMERIC_SOURCE_INPUTS = (
    "RRP",
    "RRP_positive",
    "RRP_negative",
    "frac_at_neg_RRP",
    "min_temperature",
    "max_temperature",
    "solar_exposure",
    "rainfall",
)

CATEGORICAL_SOURCE_INPUTS = ("school_day", "holiday")
PERMITTED_SOURCE_INPUTS = NUMERIC_SOURCE_INPUTS + CATEGORICAL_SOURCE_INPUTS

ENGINEERED_FEATURES = (
    "month_sin",
    "month_cos",
    "is_weekend",
    "school_day_enc",
    "holiday_enc",
)

MODEL_FEATURE_NAMES = NUMERIC_SOURCE_INPUTS + ENGINEERED_FEATURES
MODEL_FEATURE_COUNT = len(MODEL_FEATURE_NAMES)

RAW_DATA_COLUMNS = (
    DATE_COLUMN,
    TARGET_COLUMN,
    "RRP",
    "demand_pos_RRP",
    "RRP_positive",
    "demand_neg_RRP",
    "RRP_negative",
    "frac_at_neg_RRP",
    "min_temperature",
    "max_temperature",
    "solar_exposure",
    "rainfall",
    "school_day",
    "holiday",
)


def _validated_source_frame(
    frame: pd.DataFrame,
    *,
    require_target: bool,
) -> pd.DataFrame:
    """Return a validated copy containing only prediction-time source fields."""

    required = {DATE_COLUMN, *PERMITTED_SOURCE_INPUTS}
    if require_target:
        required.add(TARGET_COLUMN)

    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    validated = frame.copy()
    validated[DATE_COLUMN] = pd.to_datetime(validated[DATE_COLUMN], errors="raise")
    if validated[DATE_COLUMN].isna().any():
        raise ValueError("Date values must not be missing")

    for column in NUMERIC_SOURCE_INPUTS:
        validated[column] = pd.to_numeric(validated[column], errors="raise")
        if validated[column].isna().any() or not np.isfinite(validated[column]).all():
            raise ValueError(f"{column} must contain finite numeric values")

    if require_target:
        validated[TARGET_COLUMN] = pd.to_numeric(validated[TARGET_COLUMN], errors="raise")
        if validated[TARGET_COLUMN].isna().any() or not np.isfinite(validated[TARGET_COLUMN]).all():
            raise ValueError(f"{TARGET_COLUMN} must contain finite numeric values")

    for column in CATEGORICAL_SOURCE_INPUTS:
        invalid = sorted(set(validated[column].dropna().unique()) - {"Y", "N"})
        if validated[column].isna().any() or invalid:
            raise ValueError(f"{column} must contain only 'Y' or 'N'; invalid={invalid}")

    if (validated["min_temperature"] > validated["max_temperature"]).any():
        raise ValueError("min_temperature must not exceed max_temperature")

    return validated


def build_feature_frame(
    frame: pd.DataFrame,
    *,
    include_target: bool = False,
    include_date: bool = False,
) -> pd.DataFrame:
    """Build the canonical leakage-free feature frame in a fixed order.

    Extra source columns are intentionally ignored. This enforcement boundary
    keeps analytical-only leakage columns out of model and drift inputs even
    when those columns are present in the source CSV.
    """

    source = _validated_source_frame(frame, require_target=include_target)
    result = source.loc[:, list(NUMERIC_SOURCE_INPUTS)].copy()

    month = source[DATE_COLUMN].dt.month
    result["month_sin"] = np.sin(2 * np.pi * month / 12)
    result["month_cos"] = np.cos(2 * np.pi * month / 12)
    result["is_weekend"] = (source[DATE_COLUMN].dt.weekday >= 5).astype(int)
    result["school_day_enc"] = (source["school_day"] == "Y").astype(int)
    result["holiday_enc"] = (source["holiday"] == "Y").astype(int)
    result = result.loc[:, list(MODEL_FEATURE_NAMES)]

    if include_target:
        result.insert(0, TARGET_COLUMN, source[TARGET_COLUMN].to_numpy())
    if include_date:
        result.insert(0, DATE_COLUMN, source[DATE_COLUMN].to_numpy())

    return result
