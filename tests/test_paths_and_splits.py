"""Regression tests for canonical paths and time-boundary semantics."""

import importlib
from pathlib import Path

import pandas as pd

from src.paths import REPO_ROOT


process = importlib.import_module("src.pipeline.1_process_data")


def test_repository_root_is_canonical_and_cwd_independent(monkeypatch):
    expected = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(expected / "tests")
    assert REPO_ROOT == expected
    assert process.RAW_DATA_PATH == expected / "data" / "raw" / "complete_dataset.csv"


def test_split_is_chronological():
    frame = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2019-12-31", "2020-01-01"])})
    reference, current = process.split_by_time(frame.sort_values("date"), "2020-01-01")
    assert reference["date"].is_monotonic_increasing
    assert current["date"].is_monotonic_increasing


def test_split_boundary_assigns_2020_01_01_to_current():
    frame = pd.DataFrame({"date": pd.to_datetime(["2019-12-31", "2020-01-01", "2020-01-02"])})
    reference, current = process.split_by_time(frame, "2020-01-01")
    assert reference["date"].max() == pd.Timestamp("2019-12-31")
    assert current["date"].min() == pd.Timestamp("2020-01-01")


def test_split_has_no_row_or_date_overlap():
    frame = pd.DataFrame({"date": pd.date_range("2019-12-29", periods=6, freq="D")})
    reference, current = process.split_by_time(frame, "2020-01-01")
    assert set(reference.index).isdisjoint(current.index)
    assert set(reference["date"]).isdisjoint(current["date"])
    assert len(reference) + len(current) == len(frame)
