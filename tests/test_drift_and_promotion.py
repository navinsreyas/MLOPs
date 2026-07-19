"""Regression tests for Evidently interpretation and model promotion."""

import importlib
import json

import pytest

from src.paths import REPO_ROOT


drift = importlib.import_module("src.pipeline.3_detect_drift")
retrain = importlib.import_module("src.pipeline.4_retrain")


class SavedReport:
    def __init__(self, report_dict):
        self.report_dict = report_dict

    def as_dict(self):
        return self.report_dict


def test_committed_evidently_report_extracts_target_drift_true():
    report_path = REPO_ROOT / "reports" / "drift_report_20260720_004220.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = drift.extract_drift_metrics(SavedReport(report))
    assert metrics["n_drifted_features"] == 11
    assert metrics["share_drifted_features"] == pytest.approx(11 / 13)
    assert "demand" not in metrics["drifted_feature_names"]
    assert metrics["target_drift_detected"] is True
    assert metrics["target_stattest_name"] == "Wasserstein distance (normed)"
    assert metrics["target_drift_score"] == pytest.approx(0.2434599423848401)
    assert metrics["target_stattest_threshold"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("feature_count", "target_drift", "expected"),
    [
        (2, False, ("GREEN", False)),
        (2, True, ("YELLOW", True)),
        (6, False, ("YELLOW", True)),
        (6, True, ("RED", True)),
    ],
)
def test_drift_severity_policy(feature_count, target_drift, expected):
    assert drift.determine_drift_severity(feature_count, target_drift) == expected


def test_exactly_five_percent_improvement_promotes_child():
    selected, improvement, deployed = retrain.compare_and_select(
        {"mae": 100.0}, {"mae": 95.0}
    )
    assert improvement == pytest.approx(5.0)
    assert (selected, deployed) == ("CHILD", True)


def test_2_84_percent_improvement_retains_parent():
    selected, improvement, deployed = retrain.compare_and_select(
        {"mae": 1006.15}, {"mae": 977.62}
    )
    assert improvement == pytest.approx(2.835561298016)
    assert round(improvement, 2) == 2.84
    assert (selected, deployed) == ("PARENT", False)
