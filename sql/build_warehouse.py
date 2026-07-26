"""Build a DuckDB analytics warehouse from the committed, already-processed pipeline data.

Additive only. Reads the same two files `data/metadata.json` already describes —
`data/reference/train_base.csv` and `data/current/production_stream.csv` — plus
`data/metadata.json` itself for the split-date rule. Does not import, call, or modify
any pipeline module, test, or model artifact.

Idempotent: every table is dropped and recreated on each run, so re-running this
script is always safe.

Star schema (only columns that actually exist in the source CSVs are included —
nothing here is invented):

- fact_daily_demand(date, actual_demand)
  There is no per-row forecast or error column in the committed processed data
  (`data/reference/train_base.csv` / `data/current/production_stream.csv` only carry
  the raw/engineered source columns, not a stored prediction). Rather than fabricate
  one, this fact table carries only the actual demand. The committed hold-out
  evaluation metrics (parent/child MAE, improvement %) live in
  `models/metrics_summary.json` instead — see `sql/queries.sql` query 3 for how the
  two relate.
- dim_date(date, year, month, day_of_week, is_weekend, period_label, school_day, holiday)
  `period_label` ('reference' / 'current') is derived with the exact same rule
  recorded in `data/metadata.json`'s `split_contract`: reference < split_date;
  current >= split_date.
- dim_weather(date, min_temperature, max_temperature, solar_exposure, rainfall)
  The four weather columns present in the source data. No weather-band/bucket
  column exists in the source, so none is invented here.
"""

import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_CSV = REPO_ROOT / "data" / "reference" / "train_base.csv"
CURRENT_CSV = REPO_ROOT / "data" / "current" / "production_stream.csv"
METADATA_PATH = REPO_ROOT / "data" / "metadata.json"
WAREHOUSE_PATH = Path(__file__).resolve().parent / "warehouse.duckdb"


def load_source_frames() -> tuple[pd.DataFrame, dict]:
    """Load the two committed processed CSVs and tag each row with its period label."""

    metadata = json.loads(METADATA_PATH.read_text())

    reference_df = pd.read_csv(REFERENCE_CSV, parse_dates=["date"])
    current_df = pd.read_csv(CURRENT_CSV, parse_dates=["date"])

    reference_df["period_label"] = "reference"
    current_df["period_label"] = "current"

    combined = pd.concat([reference_df, current_df], ignore_index=True)
    return combined, metadata


def build_dim_date(combined: pd.DataFrame) -> pd.DataFrame:
    dim = combined[["date", "period_label", "school_day", "holiday"]].copy()
    dim["year"] = dim["date"].dt.year
    dim["month"] = dim["date"].dt.month
    dim["day_of_week"] = dim["date"].dt.day_name()
    dim["is_weekend"] = (dim["date"].dt.weekday >= 5).astype(int)
    return dim[
        ["date", "year", "month", "day_of_week", "is_weekend", "period_label", "school_day", "holiday"]
    ]


def build_dim_weather(combined: pd.DataFrame) -> pd.DataFrame:
    return combined[["date", "min_temperature", "max_temperature", "solar_exposure", "rainfall"]].copy()


def build_fact_daily_demand(combined: pd.DataFrame) -> pd.DataFrame:
    return combined[["date", "demand"]].rename(columns={"demand": "actual_demand"})


def main() -> None:
    combined, metadata = load_source_frames()

    dim_date_df = build_dim_date(combined)
    dim_weather_df = build_dim_weather(combined)
    fact_df = build_fact_daily_demand(combined)

    con = duckdb.connect(str(WAREHOUSE_PATH))
    try:
        con.execute("DROP TABLE IF EXISTS fact_daily_demand")
        con.execute("DROP TABLE IF EXISTS dim_date")
        con.execute("DROP TABLE IF EXISTS dim_weather")

        con.register("fact_df", fact_df)
        con.execute("CREATE TABLE fact_daily_demand AS SELECT * FROM fact_df")

        con.register("dim_date_df", dim_date_df)
        con.execute("CREATE TABLE dim_date AS SELECT * FROM dim_date_df")

        con.register("dim_weather_df", dim_weather_df)
        con.execute("CREATE TABLE dim_weather AS SELECT * FROM dim_weather_df")

        counts = {
            table: con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("fact_daily_demand", "dim_date", "dim_weather")
        }
        schema_rows = con.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_name IN ('fact_daily_demand', 'dim_date', 'dim_weather') "
            "ORDER BY table_name, ordinal_position"
        ).fetchall()
    finally:
        con.close()

    expected_total = metadata["reference_samples"] + metadata["current_samples"]

    print("=== Warehouse build complete ===")
    print(f"Warehouse file: {WAREHOUSE_PATH}")
    print()
    print("Schema:")
    current_table = None
    for table_name, column_name, data_type in schema_rows:
        if table_name != current_table:
            print(f"  {table_name}")
            current_table = table_name
        print(f"    {column_name}: {data_type}")
    print()
    print("Row counts:")
    for table, count in counts.items():
        print(f"  {table}: {count} rows")

    if counts["fact_daily_demand"] != expected_total:
        print(
            f"\nFLAG: fact_daily_demand row count {counts['fact_daily_demand']} != "
            f"expected {expected_total} (reference {metadata['reference_samples']} + "
            f"current {metadata['current_samples']} from data/metadata.json)"
        )
        sys.exit(1)

    print(
        f"\nOK: fact_daily_demand row count ({counts['fact_daily_demand']}) matches "
        f"data/metadata.json (reference {metadata['reference_samples']} + "
        f"current {metadata['current_samples']} = {expected_total})"
    )


if __name__ == "__main__":
    main()
