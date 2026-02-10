# FluSight Data Profile

Source: [cdcepi/FluSight-forecast-hub](https://github.com/cdcepi/FluSight-forecast-hub)

CDC FluSight Forecast Hub ground truth and vintaged data for competition-aligned forecasting experiments.

## Files

### `target-hospital-admissions.csv` (ground truth)

[GitHub: target-data/](https://github.com/cdcepi/FluSight-forecast-hub/tree/main/target-data) — [README](https://github.com/cdcepi/FluSight-forecast-hub/blob/main/target-data/README.md)

- **Rows:** 11,024
- **Columns:** 5
- **Date range:** 2022-02-05 to 2026-01-24 (~208 weeks)
- **Frequency:** Weekly
- **Locations:** 53 (US national + 50 states + DC + Puerto Rico)
- **~208 data points per location** across ~4 flu seasons

**Columns:**

- **date** (date) — Week end date.
- **location** (string) — FIPS code (e.g. "53" for Washington, "US" for national).
- **location_name** (string) — State/territory name.
- **value** (integer) — Weekly confirmed influenza hospital admissions count.
- **weekly_rate** (float) — Admissions per 100k population.

This is finalized/revised ground truth, cleaner than the preliminary data available at actual forecast time. All forecasts are scored against this file, matching the official competition evaluation.

### `time-series.csv` (vintaged/real-time data)

[GitHub: target-data/time-series.csv](https://github.com/cdcepi/FluSight-forecast-hub/blob/main/target-data/time-series.csv)

- **Size:** >10MB
- **Format:** Hubverse-formatted, includes an `as_of` column that records when each data point was released. Before 2025-07-05 this is the reference_date; after that it's the actual release date (typically Wednesday after reference_date).

This is the vintaged data — it captures what forecasters actually saw at each prediction point, before subsequent revisions. All models receive vintaged input from this file and are scored against finalized values from `target-hospital-admissions.csv`, replicating live forecasting conditions.

### `locations.csv` (reference)

[GitHub: auxiliary-data/](https://github.com/cdcepi/FluSight-forecast-hub/tree/main/auxiliary-data)

- **Rows:** 53
- **Columns:** 12

**Columns:**

- **abbreviation** — State abbreviation (e.g. "WA").
- **location** — FIPS code.
- **location_name** — Full state/territory name.
- **population** — Population count.
- **count_rate*** — Pre-computed admission count thresholds at various rates per 100k (0.3, 0.5, 0.7, 1.0, 1.7, 3.0, 4.0, 5.0). Used for the rate-change category target.

### `competition/` (competitor submissions)

Weekly submission files from FluSight-ensemble, UMass-flusion, and other teams. Used for head-to-head comparison in plots.

[GitHub: model-output/](https://github.com/cdcepi/FluSight-forecast-hub/tree/main/model-output)
