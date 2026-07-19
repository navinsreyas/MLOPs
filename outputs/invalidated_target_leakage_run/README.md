# Invalidated target-leakage run

This directory preserves the generated evidence that existed at audited baseline
commit `69ab4082419ce109f00c268e425dd8ea7f6d01cf`. It must not be used to assess
model quality or deployment readiness.

## Why the run is invalid

The old 15-feature contract trained, monitored, retrained, and served with
`demand_pos_RRP` and `demand_neg_RRP`. Across all 2,106 raw rows:

```text
demand_pos_RRP + demand_neg_RRP == demand
maximum absolute reconstruction error: 7.275957614183426e-11
```

Those fields are components of the target and are not available before demand
is observed. Consequently, all old model metrics, feature importance, model
selection results, drift feature counts, model binaries, and MLflow runs are
invalid as evidence of forecasting performance.

The raw source data is not invalid and remains at `data/raw/complete_dataset.csv`.
Its audited SHA-256 is
`6DF62E45D66C44EFF2DD6BE180EE7F5061581912F885C9F386100EDBAE5F66BA`.

## Preserved contents

- `data/`: the old processed reference/current splits and metadata
- `models/`: the old leaked-feature model binaries and metadata
- `reports/`: the old plots and Evidently HTML/JSON reports
- `mlruns/`: the complete old local MLflow tracking history
- `drift_status.json`: the old automation status derived from the wrong target metric

The working runtime locations are regenerated only after this archive is made.
