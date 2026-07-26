"""Run the analyst queries in sql/queries.sql against sql/warehouse.duckdb and
print, for each one, which committed artifact (if any) its numbers reconcile to.

Additive only - read-only against the warehouse built by build_warehouse.py.
Run `python sql/build_warehouse.py` first if sql/warehouse.duckdb doesn't exist yet.
"""

import json
from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE_PATH = Path(__file__).resolve().parent / "warehouse.duckdb"
METADATA_PATH = REPO_ROOT / "data" / "metadata.json"
METRICS_SUMMARY_PATH = REPO_ROOT / "models" / "metrics_summary.json"
DRIFT_STATUS_PATH = REPO_ROOT / "drift_status.json"

# Mirrors sql/queries.sql - kept as Python string literals so each query's result
# can be captured and checked individually. See sql/queries.sql for the
# human-reference copy with full comments.

QUERY_1_MONTHLY_TREND = """
    SELECT
        dd.year,
        dd.month,
        COUNT(*)              AS n_days,
        AVG(f.actual_demand)   AS avg_demand
    FROM fact_daily_demand f
    JOIN dim_date dd ON f.date = dd.date
    GROUP BY dd.year, dd.month
    ORDER BY dd.year, dd.month
"""

QUERY_2_REFERENCE_VS_CURRENT = """
    SELECT
        dd.period_label,
        COUNT(*)              AS n_rows,
        AVG(f.actual_demand)   AS avg_demand,
        MIN(f.date)            AS period_start,
        MAX(f.date)            AS period_end
    FROM fact_daily_demand f
    JOIN dim_date dd ON f.date = dd.date
    GROUP BY dd.period_label
    ORDER BY dd.period_label
"""

QUERY_4_DRIFT_PERIOD_SLICE = """
    SELECT
        dd.period_label,
        COUNT(*)                AS n_rows,
        AVG(f.actual_demand)     AS mean_demand,
        MEDIAN(f.actual_demand)  AS median_demand,
        STDDEV(f.actual_demand)  AS stddev_demand,
        MIN(f.actual_demand)     AS min_demand,
        MAX(f.actual_demand)     AS max_demand
    FROM fact_daily_demand f
    JOIN dim_date dd ON f.date = dd.date
    GROUP BY dd.period_label
    ORDER BY dd.period_label
"""

QUERY_5_WEEKEND_VS_WEEKDAY = """
    SELECT
        CASE WHEN dd.is_weekend = 1 THEN 'weekend' ELSE 'weekday' END AS day_type,
        COUNT(*)              AS n_rows,
        AVG(f.actual_demand)   AS avg_demand
    FROM fact_daily_demand f
    JOIN dim_date dd ON f.date = dd.date
    GROUP BY day_type
    ORDER BY day_type
"""


def print_df(df, title):
    print(f"\n--- {title} ---")
    print(df.to_string(index=False))


def main():
    if not WAREHOUSE_PATH.exists():
        raise SystemExit(
            f"{WAREHOUSE_PATH} does not exist. Run `python sql/build_warehouse.py` first."
        )

    metadata = json.loads(METADATA_PATH.read_text())
    metrics_summary = json.loads(METRICS_SUMMARY_PATH.read_text())
    drift_status = json.loads(DRIFT_STATUS_PATH.read_text())

    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    flags = []

    try:
        # Query 1
        q1 = con.execute(QUERY_1_MONTHLY_TREND).fetchdf()
        print_df(q1, "Query 1: Monthly average actual demand")
        q1_total_rows = int(q1["n_days"].sum())
        expected_total = metadata["reference_samples"] + metadata["current_samples"]
        print(
            f"Reconciliation: sum of n_days across all months = {q1_total_rows}; "
            f"reconciles to data/metadata.json total_samples = {expected_total} "
            f"({'MATCH' if q1_total_rows == expected_total else 'MISMATCH'}). "
            "The monthly averages themselves are new descriptive analysis with no "
            "pre-existing committed figure to check against - not claimed to reconcile."
        )
        if q1_total_rows != expected_total:
            flags.append(f"Query 1 total row count {q1_total_rows} != expected {expected_total}")

        # Query 2
        q2 = con.execute(QUERY_2_REFERENCE_VS_CURRENT).fetchdf()
        print_df(q2, "Query 2: Reference vs current period")
        row_by_period = dict(zip(q2["period_label"], q2["n_rows"]))
        ref_actual = int(row_by_period.get("reference", -1))
        cur_actual = int(row_by_period.get("current", -1))
        ref_expected = metadata["reference_samples"]
        cur_expected = metadata["current_samples"]
        print(
            f"Reconciliation: reference n_rows={ref_actual} (expected {ref_expected}, "
            f"{'MATCH' if ref_actual == ref_expected else 'MISMATCH'}); "
            f"current n_rows={cur_actual} (expected {cur_expected}, "
            f"{'MATCH' if cur_actual == cur_expected else 'MISMATCH'}). "
            "Source: data/metadata.json."
        )
        if ref_actual != ref_expected:
            flags.append(f"Query 2 reference row count {ref_actual} != expected {ref_expected}")
        if cur_actual != cur_expected:
            flags.append(f"Query 2 current row count {cur_actual} != expected {cur_expected}")

        # Query 3 - explicitly skipped, no per-row forecast column in committed data.
        print("\n--- Query 3: Forecast accuracy by period - SKIPPED ---")
        print(
            "No per-row forecast/error column exists in data/reference/train_base.csv or "
            "data/current/production_stream.csv, so a per-row MAE cannot be computed without "
            "fabricating a column. The real (hold-out, not per-row) forecast-accuracy numbers "
            "are read directly from models/metrics_summary.json instead:"
        )
        retrain = metrics_summary["retrain"]
        print(f"  parent_holdout_mae = {retrain['parent_holdout_mae_rounded']}")
        print(f"  child_holdout_mae  = {retrain['child_holdout_mae_rounded']}")
        print(f"  improvement_pct    = {retrain['improvement_pct_rounded']}")
        print(f"  deployed_model     = {retrain['deployed_model']!r}")
        print(
            "Reconciliation: read directly from models/metrics_summary.json "
            "(sourced from documents/PHASE2_CRITICAL_REPAIR.md) - MATCH by construction."
        )

        # Query 4
        q4 = con.execute(QUERY_4_DRIFT_PERIOD_SLICE).fetchdf()
        print_df(q4, "Query 4: Drift-period slice (demand distribution)")
        row_by_period_q4 = dict(zip(q4["period_label"], q4["n_rows"]))
        ref_actual_q4 = int(row_by_period_q4.get("reference", -1))
        cur_actual_q4 = int(row_by_period_q4.get("current", -1))
        print(
            f"Reconciliation: reference n_rows={ref_actual_q4} (expected {ref_expected}, "
            f"{'MATCH' if ref_actual_q4 == ref_expected else 'MISMATCH'}); "
            f"current n_rows={cur_actual_q4} (expected {cur_expected}, "
            f"{'MATCH' if cur_actual_q4 == cur_expected else 'MISMATCH'}). "
            f"drift_status.json confirms target_drift_detected={drift_status['target_drift']}, "
            f"severity={drift_status['severity']}, n_drifted_features={drift_status['n_drifted_features']} "
            "- this query illustrates that shift descriptively, it does not re-derive Evidently's "
            "Wasserstein statistic."
        )
        if ref_actual_q4 != ref_expected:
            flags.append(f"Query 4 reference row count {ref_actual_q4} != expected {ref_expected}")
        if cur_actual_q4 != cur_expected:
            flags.append(f"Query 4 current row count {cur_actual_q4} != expected {cur_expected}")

        # Query 5
        q5 = con.execute(QUERY_5_WEEKEND_VS_WEEKDAY).fetchdf()
        print_df(q5, "Query 5: Weekend vs weekday average demand")
        q5_total_rows = int(q5["n_rows"].sum())
        print(
            f"Reconciliation: sum of n_rows across weekend+weekday = {q5_total_rows}; "
            f"reconciles to data/metadata.json total_samples = {expected_total} "
            f"({'MATCH' if q5_total_rows == expected_total else 'MISMATCH'}). "
            "The weekend/weekday average itself is new descriptive analysis with no "
            "pre-existing committed figure to check against - not claimed to reconcile."
        )
        if q5_total_rows != expected_total:
            flags.append(f"Query 5 total row count {q5_total_rows} != expected {expected_total}")

    finally:
        con.close()

    print("\n=== Reconciliation summary ===")
    if flags:
        print(f"FLAGGED ({len(flags)}):")
        for flag in flags:
            print(f"  - {flag}")
    else:
        print("All row-count reconciliation checks passed. No flags.")


if __name__ == "__main__":
    main()
