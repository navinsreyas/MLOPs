import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Tuple


BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_PATH = DATA_DIR / 'raw' / 'complete_dataset.csv'
REFERENCE_DIR = DATA_DIR / 'reference'
CURRENT_DIR = DATA_DIR / 'current'
LOGS_DIR = BASE_DIR / 'logs'

REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
CURRENT_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# COVID lockdowns define our drift boundary: pre-2020 is normal, 2020+ is drifted
DRIFT_START_DATE = '2020-01-01'

EXPECTED_COLUMNS = [
    'date', 'demand', 'RRP', 'demand_pos_RRP', 'RRP_positive',
    'demand_neg_RRP', 'RRP_negative', 'frac_at_neg_RRP',
    'min_temperature', 'max_temperature', 'solar_exposure',
    'rainfall', 'school_day', 'holiday'
]

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / 'pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_data(data_path: Path) -> pd.DataFrame:
    """
    Load raw CSV with schema validation.

    Raises:
        FileNotFoundError: If the data file does not exist.
        ValueError: If expected columns are missing.
    """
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


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply domain-aware imputation and sort chronologically.

    Forward-fill is used for min_temperature rather than mean imputation because
    yesterday's temperature is the best proxy for a missing reading. Backfill
    would introduce future leakage; mean imputation distorts the distribution.
    """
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


def validate_split(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> None:
    """
    Assert that the two splits are non-overlapping and internally consistent.

    Raises:
        AssertionError: If any validation check fails.
    """
    ref_max = reference_df['date'].max()
    curr_min = current_df['date'].min()

    assert ref_max < curr_min, f"Date overlap: reference max={ref_max}, current min={curr_min}"
    assert reference_df['date'].is_monotonic_increasing, "Reference data not chronological"
    assert current_df['date'].is_monotonic_increasing, "Current data not chronological"
    assert not reference_df['date'].duplicated().any(), "Duplicate dates in reference"
    assert not current_df['date'].duplicated().any(), "Duplicate dates in current"
    assert set(reference_df.columns) == set(current_df.columns), "Column schema mismatch"

    logger.info("[PASS] Split validation passed")
    logger.info(f"  Reference: {reference_df['date'].min()} to {ref_max} ({len(reference_df)} rows)")
    logger.info(f"  Current:   {curr_min} to {current_df['date'].max()} ({len(current_df)} rows)")


def split_by_time(df: pd.DataFrame, split_date: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split at a fixed date boundary — never randomly.

    Random splitting would allow future data into the training set, inflating
    validation metrics and producing a model that cannot generalize forward in time.
    """
    split_ts = pd.to_datetime(split_date)
    reference_df = df[df['date'] <= split_ts].copy()
    current_df = df[df['date'] > split_ts].copy()

    logger.info(f"Split at {split_date}: {len(reference_df)} reference, {len(current_df)} current rows")
    return reference_df, current_df


def save_datasets(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> None:
    reference_path = REFERENCE_DIR / 'train_base.csv'
    current_path = CURRENT_DIR / 'production_stream.csv'
    reference_df.to_csv(reference_path, index=False)
    current_df.to_csv(current_path, index=False)
    logger.info(f"Saved reference -> {reference_path}")
    logger.info(f"Saved current   -> {current_path}")


def save_metadata(reference_df: pd.DataFrame, current_df: pd.DataFrame, imputed_count: int) -> None:
    metadata = {
        "processed_timestamp": datetime.now().isoformat(),
        "reference_samples": int(len(reference_df)),
        "current_samples": int(len(current_df)),
        "reference_date_range": {
            "start": str(reference_df['date'].min()),
            "end": str(reference_df['date'].max())
        },
        "current_date_range": {
            "start": str(current_df['date'].min()),
            "end": str(current_df['date'].max())
        },
        "imputed_values": int(imputed_count),
        "total_samples": int(len(reference_df) + len(current_df)),
        "split_date": DRIFT_START_DATE
    }
    metadata_path = DATA_DIR / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved metadata -> {metadata_path}")


def main():
    logger.info("=" * 60)
    logger.info("STARTING DATA PROCESSING PIPELINE")
    logger.info("=" * 60)

    try:
        logger.info("[1/5] Loading raw data...")
        df = load_data(RAW_DATA_PATH)

        logger.info("[2/5] Cleaning data...")
        initial_missing = df['min_temperature'].isnull().sum()
        df_clean = clean_data(df)

        logger.info("[3/5] Splitting by time...")
        reference_df, current_df = split_by_time(df_clean, DRIFT_START_DATE)

        logger.info("[4/5] Validating splits...")
        validate_split(reference_df, current_df)

        logger.info("[5/5] Saving datasets...")
        save_datasets(reference_df, current_df)
        save_metadata(reference_df, current_df, initial_missing)

        logger.info("DATA PROCESSING COMPLETED SUCCESSFULLY")

    except Exception as e:
        logger.error(f"PIPELINE FAILED: {str(e)}")
        raise


if __name__ == "__main__":
    main()
