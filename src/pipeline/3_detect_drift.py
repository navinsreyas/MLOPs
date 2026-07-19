import pandas as pd
import json
import logging
from datetime import datetime
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Evidently moved its public API to the legacy namespace in v0.7.x
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset, TargetDriftPreset, DataQualityPreset
from evidently.legacy.utils.data_preprocessing import ColumnMapping

from src.features import TARGET_COLUMN, build_feature_frame
from src.paths import (
    CURRENT_DATA_PATH,
    DRIFT_STATUS_PATH,
    LOGS_DIR,
    REFERENCE_DATA_PATH,
    REPORTS_DIR,
    ensure_runtime_directories,
)

ensure_runtime_directories()

# GREEN: model is stable, monitor only
# YELLOW: notable shift detected, schedule retraining
# RED: significant shift + target drift, immediate retraining required
DRIFT_THRESHOLD_GREEN = 2
DRIFT_THRESHOLD_RED = 5

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / 'pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_and_prepare_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load reference and current datasets with feature engineering applied."""
    logger.info(f"Loading reference data from {REFERENCE_DATA_PATH}")
    reference_df = pd.read_csv(REFERENCE_DATA_PATH, parse_dates=['date'])
    logger.info(f"Reference: {len(reference_df)} samples ({reference_df['date'].min()} to {reference_df['date'].max()})")

    logger.info(f"Loading current data from {CURRENT_DATA_PATH}")
    current_df = pd.read_csv(CURRENT_DATA_PATH, parse_dates=['date'])
    logger.info(f"Current: {len(current_df)} samples ({current_df['date'].min()} to {current_df['date'].max()})")

    reference_df = build_feature_frame(reference_df, include_target=True, include_date=True)
    current_df = build_feature_frame(current_df, include_target=True, include_date=True)

    return reference_df, current_df


def generate_drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> Report:
    """
    Run Evidently drift analysis across all feature and target distributions.

    KS test is used for numerical features (non-parametric, no distribution
    assumptions). Chi-squared is used for categorical features. Target drift
    is tracked separately because feature drift without target drift may not
    degrade model performance, but target drift almost always will.
    """
    logger.info("Generating Evidently drift report...")

    report = Report(metrics=[
        DataDriftPreset(),
        TargetDriftPreset(),
        DataQualityPreset()
    ])

    ref_data = reference_df.drop(columns=['date'], errors='ignore')
    curr_data = current_df.drop(columns=['date'], errors='ignore')

    # ColumnMapping must be a typed object — passing a plain dict raises AttributeError
    column_mapping = ColumnMapping(target=TARGET_COLUMN)

    report.run(reference_data=ref_data, current_data=curr_data, column_mapping=column_mapping)
    logger.info("Drift report generated")
    return report


def extract_drift_metrics(report: Report) -> Dict:
    """Extract drift metrics by identity rather than list position."""
    report_dict = report.as_dict()

    metrics = report_dict.get('metrics', [])
    data_metrics = [
        metric for metric in metrics
        if metric.get('metric') == 'DatasetDriftMetric'
    ]
    target_metrics = [
        metric for metric in metrics
        if metric.get('metric') == 'ColumnDriftMetric'
        and metric.get('result', {}).get('column_name') == TARGET_COLUMN
    ]

    if len(data_metrics) != 1:
        raise ValueError(
            f"Expected exactly one DatasetDriftMetric, found {len(data_metrics)}"
        )
    if len(target_metrics) != 1:
        raise ValueError(
            f"Expected exactly one ColumnDriftMetric for {TARGET_COLUMN}, "
            f"found {len(target_metrics)}"
        )

    data_drift = data_metrics[0]['result']
    target_drift = target_metrics[0]['result']
    if 'drift_detected' not in target_drift:
        raise ValueError("Target ColumnDriftMetric has no drift_detected result")

    drift_info = {
        'dataset_drift': data_drift.get('dataset_drift', False),
        'n_drifted_features': data_drift.get('number_of_drifted_columns', 0),
        'share_drifted_features': data_drift.get('share_of_drifted_columns', 0.0),
        'target_drift_detected': bool(target_drift['drift_detected']),
        'target_drift_score': target_drift.get('drift_score'),
        'target_stattest_name': target_drift.get('stattest_name'),
        'target_stattest_threshold': target_drift.get('stattest_threshold')
    }

    logger.info(f"Dataset drift: {drift_info['dataset_drift']}")
    logger.info(f"Drifted features: {drift_info['n_drifted_features']} ({drift_info['share_drifted_features']*100:.1f}%)")
    logger.info(f"Target drift: {drift_info['target_drift_detected']}")

    return drift_info


def determine_drift_severity(n_drifted_features: int, target_drift: bool) -> Tuple[str, bool]:
    """
    Classify drift severity and decide whether retraining is required.

    The multi-level system prevents overreaction to noise — a single
    feature drifting slightly does not justify immediate retraining.
    """
    if n_drifted_features <= DRIFT_THRESHOLD_GREEN and not target_drift:
        severity, retrain_required = "GREEN", False
        logger.info("Severity: GREEN — no action required")
    elif n_drifted_features > DRIFT_THRESHOLD_RED and target_drift:
        severity, retrain_required = "RED", True
        logger.warning("Severity: RED — immediate retraining required")
    else:
        severity, retrain_required = "YELLOW", True
        logger.info("Severity: YELLOW — schedule retraining")

    return severity, retrain_required


def save_reports(report: Report, drift_info: Dict, severity: str, retrain_required: bool) -> None:
    """Save HTML report for humans and JSON status file for pipeline automation."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    html_path = REPORTS_DIR / f'drift_report_{timestamp}.html'
    json_path = REPORTS_DIR / f'drift_report_{timestamp}.json'
    report.save_html(str(html_path))
    report.save_json(str(json_path))
    logger.info(f"HTML report -> {html_path}")
    logger.info(f"JSON report -> {json_path}")

    drift_status = {
        "timestamp": datetime.now().isoformat(),
        "drift_detected": drift_info['dataset_drift'],
        "severity": severity,
        "n_drifted_features": drift_info['n_drifted_features'],
        "share_drifted_features": drift_info['share_drifted_features'],
        "target_drift": drift_info['target_drift_detected'],
        "target_drift_score": drift_info['target_drift_score'],
        "target_stattest_name": drift_info['target_stattest_name'],
        "target_stattest_threshold": drift_info['target_stattest_threshold'],
        "retrain_required": retrain_required,
        "html_report_path": str(html_path),
        "json_report_path": str(json_path)
    }
    with open(DRIFT_STATUS_PATH, 'w') as f:
        json.dump(drift_status, f, indent=2)
    logger.info(f"Drift status -> {DRIFT_STATUS_PATH}")


def main():
    logger.info("=" * 60)
    logger.info("STARTING DRIFT DETECTION PIPELINE")
    logger.info("=" * 60)

    try:
        logger.info("[1/4] Loading and preparing data...")
        reference_df, current_df = load_and_prepare_data()

        logger.info("[2/4] Generating drift report...")
        report = generate_drift_report(reference_df, current_df)

        logger.info("[3/4] Analyzing drift metrics...")
        drift_info = extract_drift_metrics(report)
        severity, retrain_required = determine_drift_severity(
            drift_info['n_drifted_features'],
            drift_info['target_drift_detected']
        )

        logger.info("[4/4] Saving reports...")
        save_reports(report, drift_info, severity, retrain_required)

        logger.info("DRIFT DETECTION COMPLETED SUCCESSFULLY")
        logger.info(f"  Severity: {severity}")
        logger.info(f"  Drifted Features: {drift_info['n_drifted_features']}")
        logger.info(f"  Target Drift: {drift_info['target_drift_detected']}")
        logger.info(f"  Retrain Required: {retrain_required}")

    except Exception as e:
        logger.error(f"DRIFT DETECTION FAILED: {str(e)}")
        raise


if __name__ == "__main__":
    main()
