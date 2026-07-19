"""Canonical filesystem locations for the Smart Grid MLOps repository.

All runtime code derives paths from this module so execution is independent of
the caller's current working directory and of any developer-specific location.
"""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
REFERENCE_DATA_DIR = DATA_DIR / "reference"
CURRENT_DATA_DIR = DATA_DIR / "current"

RAW_DATA_PATH = RAW_DATA_DIR / "complete_dataset.csv"
REFERENCE_DATA_PATH = REFERENCE_DATA_DIR / "train_base.csv"
CURRENT_DATA_PATH = CURRENT_DATA_DIR / "production_stream.csv"
DATA_METADATA_PATH = DATA_DIR / "metadata.json"

MODELS_DIR = REPO_ROOT / "models"
BASE_MODEL_PATH = MODELS_DIR / "base_model.json"
CHILD_MODEL_PATH = MODELS_DIR / "child_model.json"
PRODUCTION_MODEL_PATH = MODELS_DIR / "production_model.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
PRODUCTION_METADATA_PATH = MODELS_DIR / "production_metadata.json"

REPORTS_DIR = REPO_ROOT / "reports"
LOGS_DIR = REPO_ROOT / "logs"
MLRUNS_DIR = REPO_ROOT / "mlruns"
DRIFT_STATUS_PATH = REPO_ROOT / "drift_status.json"

MLFLOW_TRACKING_URI = MLRUNS_DIR.as_uri()


def ensure_runtime_directories() -> None:
    """Create runtime output directories without depending on the CWD."""

    for directory in (
        RAW_DATA_DIR,
        REFERENCE_DATA_DIR,
        CURRENT_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        LOGS_DIR,
        MLRUNS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
