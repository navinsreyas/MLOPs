-- Analyst queries against sql/warehouse.duckdb.
-- Additive only — read-only queries over the star schema built by build_warehouse.py.
--
-- Reconciliation policy (see sql/run_queries.py for the automated check):
--   Every row count and split-boundary number below must reconcile to
--   data/metadata.json, models/metrics_summary.json, or drift_status.json /
--   reports/drift_report_20260720_004220.json. Aggregates that are genuinely new
--   analysis (e.g. a monthly average, a weekend-vs-weekday average) are NOT claimed
--   to reconcile to a pre-existing committed number — none exists for them, and
--   inventing one to "reconcile" would be exactly the fabrication this rule exists
--   to prevent. run_queries.py labels each query's reconciliation status
--   explicitly rather than papering over the difference.


-- =====================================================================
-- Query 1: Demand trend — monthly average actual demand, full 2015-2020 period.
-- Reconciliation: no single committed headline number for a monthly trend series;
-- the row count underlying it (2,106) reconciles to data/metadata.json total_samples.
-- =====================================================================
SELECT
    dd.year,
    dd.month,
    COUNT(*)              AS n_days,
    AVG(f.actual_demand)   AS avg_demand
FROM fact_daily_demand f
JOIN dim_date dd ON f.date = dd.date
GROUP BY dd.year, dd.month
ORDER BY dd.year, dd.month;


-- =====================================================================
-- Query 2: Reference vs current period — row count and average demand per period.
-- Reconciliation: n_rows MUST equal data/metadata.json's reference_samples (1826)
-- and current_samples (280); period boundary uses the same split_contract
-- ("reference < split_date; current >= split_date") recorded there.
-- =====================================================================
SELECT
    dd.period_label,
    COUNT(*)              AS n_rows,
    AVG(f.actual_demand)   AS avg_demand,
    MIN(f.date)            AS period_start,
    MAX(f.date)            AS period_end
FROM fact_daily_demand f
JOIN dim_date dd ON f.date = dd.date
GROUP BY dd.period_label
ORDER BY dd.period_label;


-- =====================================================================
-- Query 3: Forecast accuracy (MAE by period) — SKIPPED.
-- The committed processed data (data/reference/train_base.csv,
-- data/current/production_stream.csv) carries only source/engineered feature
-- columns and the actual demand — there is no stored per-row prediction or
-- error column to compute a per-row MAE from. Fabricating one here would
-- violate the "no invented fields" and "no invented headline metric" rules.
-- The real forecast-accuracy numbers are hold-out evaluation metrics (not
-- per-row), already committed in models/metrics_summary.json:
--   parent_holdout_mae = 5789.13, child_holdout_mae = 4006.91,
--   improvement_pct = 30.79, deployed_model = "child".
-- sql/run_queries.py prints these directly from that file instead of running
-- a SQL query against data that doesn't exist.
-- =====================================================================


-- =====================================================================
-- Query 4: Drift-period slice — demand distribution, current (2020/COVID) vs
-- reference period, supporting the drift narrative in drift_status.json.
-- Reconciliation: n_rows per period reconciles to data/metadata.json (1826/280),
-- same as Query 2. The distribution statistics themselves (mean/median/stddev)
-- are new descriptive analysis, not a re-derivation of Evidently's Wasserstein
-- statistic — they are not claimed to reconcile to reports/drift_report_*.json's
-- drift score, only to illustrate the same reference-vs-current shift that
-- report's target_drift_detected=true/severity=RED already establish.
-- =====================================================================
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
ORDER BY dd.period_label;


-- =====================================================================
-- Query 5: Weekend vs weekday average demand (day_of_week is available in dim_date).
-- Reconciliation: total row count across both groups (2,106) reconciles to
-- data/metadata.json total_samples; the weekend/weekday average itself is new
-- descriptive analysis with no pre-existing committed figure to check against.
-- =====================================================================
SELECT
    CASE WHEN dd.is_weekend = 1 THEN 'weekend' ELSE 'weekday' END AS day_type,
    COUNT(*)              AS n_rows,
    AVG(f.actual_demand)   AS avg_demand
FROM fact_daily_demand f
JOIN dim_date dd ON f.date = dd.date
GROUP BY day_type
ORDER BY day_type;
