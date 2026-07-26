"""Smart Grid MLOps — presentation dashboard.

Additive only. Reads exclusively from `sql/warehouse.duckdb` (built by
`sql/build_warehouse.py` from the already-processed, committed data) and from three
committed JSON artifacts: `data/metadata.json`, `models/metrics_summary.json`, and
`drift_status.json`. Does not import, call, or modify any pipeline module, test, or
model artifact.

Every number shown comes from one of those four sources — there are no hardcoded
or invented figures in this file. Run with:

    streamlit run dashboard/app.py
"""

import json
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE_PATH = REPO_ROOT / "sql" / "warehouse.duckdb"
METADATA_PATH = REPO_ROOT / "data" / "metadata.json"
METRICS_SUMMARY_PATH = REPO_ROOT / "models" / "metrics_summary.json"
DRIFT_STATUS_PATH = REPO_ROOT / "drift_status.json"
PRODUCTION_METADATA_PATH = REPO_ROOT / "models" / "production_metadata.json"


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


@st.cache_data
def load_monthly_trend() -> pd.DataFrame:
    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    try:
        df = con.execute(
            """
            SELECT
                dd.period_label,
                make_date(dd.year, dd.month, 1) AS month_start,
                AVG(f.actual_demand) AS avg_demand
            FROM fact_daily_demand f
            JOIN dim_date dd ON f.date = dd.date
            GROUP BY dd.period_label, dd.year, dd.month
            ORDER BY month_start
            """
        ).fetchdf()
    finally:
        con.close()
    return df


@st.cache_data
def load_overview_stats() -> dict:
    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    try:
        row = con.execute(
            "SELECT COUNT(*), MIN(date), MAX(date), AVG(actual_demand) FROM fact_daily_demand"
        ).fetchone()
    finally:
        con.close()
    return {
        "total_rows": row[0],
        "date_start": row[1],
        "date_end": row[2],
        "avg_demand": row[3],
    }


def main():
    st.set_page_config(page_title="Smart Grid MLOps Dashboard", layout="wide")
    st.title("Smart Grid MLOps — Demand Forecasting Dashboard")
    st.caption(
        "Every number on this page is read from sql/warehouse.duckdb (built from the "
        "committed processed data) or from a committed JSON artifact — nothing here is "
        "hardcoded."
    )

    if not WAREHOUSE_PATH.exists():
        st.error(
            f"{WAREHOUSE_PATH} not found. Run `python sql/build_warehouse.py` first, "
            "then reload this page."
        )
        st.stop()

    metadata = load_json(METADATA_PATH)
    metrics_summary = load_json(METRICS_SUMMARY_PATH)
    drift_status = load_json(DRIFT_STATUS_PATH)
    production_metadata = load_json(PRODUCTION_METADATA_PATH)

    tab_overview, tab_forecast, tab_drift = st.tabs(
        ["Demand Overview", "Forecast Accuracy", "Drift & Governance"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Demand Overview
    # ------------------------------------------------------------------
    with tab_overview:
        st.subheader("Demand Overview")

        stats = load_overview_stats()
        expected_total = metadata["reference_samples"] + metadata["current_samples"]
        if stats["total_rows"] != expected_total:
            st.warning(
                f"Warehouse total rows ({stats['total_rows']}) does not match "
                f"data/metadata.json ({expected_total}). Re-run sql/build_warehouse.py."
            )

        col1, col2, col3 = st.columns(3)
        col1.metric("Total rows", f"{stats['total_rows']:,}")
        col2.metric(
            "Date range",
            f"{pd.Timestamp(stats['date_start']).date()} -> {pd.Timestamp(stats['date_end']).date()}",
        )
        col3.metric("Avg demand (full period)", f"{stats['avg_demand']:,.2f}")

        st.caption(
            f"Row count and date range are read live from sql/warehouse.duckdb; they "
            f"reconcile to data/metadata.json (reference_samples="
            f"{metadata['reference_samples']} + current_samples={metadata['current_samples']} "
            f"= {expected_total}, split_contract: {metadata['split_contract']})."
        )

        st.markdown("**Monthly average demand — reference vs current period**")
        trend = load_monthly_trend()
        pivoted = trend.pivot(index="month_start", columns="period_label", values="avg_demand")
        st.line_chart(pivoted)
        st.caption(
            "Two series, colored by period_label (reference = pre-2020, current = "
            "2020-01-01 onward), using the exact split_contract recorded in "
            "data/metadata.json."
        )

    # ------------------------------------------------------------------
    # Tab 2: Forecast Accuracy
    # ------------------------------------------------------------------
    with tab_forecast:
        st.subheader("Forecast Accuracy")
        st.info(
            "The committed processed data (data/reference/train_base.csv, "
            "data/current/production_stream.csv) does not include a per-row forecast "
            "or error column, so a per-row actual-vs-predicted chart cannot be built "
            "without fabricating data. The numbers below are the committed **hold-out "
            "evaluation metrics** from models/metrics_summary.json (sourced from "
            "documents/PHASE2_CRITICAL_REPAIR.md) — they summarize model performance on a held-out "
            "period, not a per-row prediction log."
        )

        retrain = metrics_summary["retrain"]
        base_model = metrics_summary["base_model"]

        col1, col2, col3 = st.columns(3)
        col1.metric("Parent hold-out MAE", f"{retrain['parent_holdout_mae_rounded']:,.2f}")
        col2.metric("Child hold-out MAE", f"{retrain['child_holdout_mae_rounded']:,.2f}")
        col3.metric("Improvement", f"{retrain['improvement_pct_rounded']:.2f}%")

        st.bar_chart(
            pd.DataFrame(
                {
                    "MAE": [
                        retrain["parent_holdout_mae_rounded"],
                        retrain["child_holdout_mae_rounded"],
                    ]
                },
                index=["Parent", "Child"],
            )
        )

        st.markdown("**Base model validation metrics** (models/metrics_summary.json)")
        col1, col2, col3 = st.columns(3)
        col1.metric("Val MAE", f"{base_model['val_mae_rounded']:,.2f}")
        col2.metric("Val R2", f"{base_model['val_r2_rounded']:.4f}")
        col3.metric("Best iteration", base_model["best_iteration"])

        st.caption(
            f"Deployed model: **{retrain['deployed_model']}** "
            f"(version {retrain['model_version']}), promoted at "
            f"{retrain['improvement_pct_rounded']:.2f}% improvement against the "
            f">= {retrain['promotion_threshold_pct']}% gate. "
            "Source: models/metrics_summary.json."
        )

    # ------------------------------------------------------------------
    # Tab 3: Drift & Governance
    # ------------------------------------------------------------------
    with tab_drift:
        st.subheader("Drift & Governance")

        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Drifted features",
            f"{drift_status['n_drifted_features']} / {metadata['model_feature_count']}",
        )
        col2.metric("Target drift detected", str(drift_status["target_drift"]))
        col3.metric("Severity", drift_status["severity"])

        st.caption(
            f"Source: drift_status.json (share_drifted_features="
            f"{drift_status['share_drifted_features']:.4f}, target_stattest_name="
            f"{drift_status['target_stattest_name']!r}, target_drift_score="
            f"{drift_status['target_drift_score']:.4f}, threshold="
            f"{drift_status['target_stattest_threshold']})."
        )

        st.markdown("**Promotion decision**")
        col1, col2 = st.columns(2)
        col1.metric("Deployed model", production_metadata["deployed_model"])
        col2.metric("Model version", production_metadata["model_version"])

        st.caption(
            "Source: models/production_metadata.json. The parent/child hold-out MAE and "
            "improvement % that drove this decision are shown on the Forecast Accuracy tab "
            "(models/metrics_summary.json)."
        )

        with st.expander("Per-feature drift detail (drift_status.json)"):
            feature_rows = [
                {
                    "feature": name,
                    "drift_detected": details["drift_detected"],
                    "stattest_name": details["stattest_name"],
                    "drift_score": details["drift_score"],
                    "threshold": details["stattest_threshold"],
                }
                for name, details in drift_status["feature_drift_details"].items()
            ]
            st.dataframe(pd.DataFrame(feature_rows), use_container_width=True)


if __name__ == "__main__":
    main()
