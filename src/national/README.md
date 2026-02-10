# National Competition-Aligned Benchmark

## Description

US national FluSight forecasting benchmark aligned to the 2025-2026 competition schedule. Predictions use backfill-corrected vintaged data at each competition Wednesday deadline. Scoring uses log-transformed WIS against the vintaged FluSight flatline baseline.

## Configuration

- **Location:** US national
- **Models:** chronos (chronos-2), tabpfn-ts, timesfm, moirai2, moirai_moe
- **Horizon:** 4 weeks (competition h0-h3: nowcast through 3-week ahead)
- **Competition origins:** 10 (ref dates 2025-11-22 to 2026-01-31)
- **Scoring:** log-transformed WIS (ln(x+1)), vintaged FluSight baseline rWIS
- **Backfill correction:** additive mean from pre-season vintages only
- **Quantile levels:** 23

## Results

### Mean rWIS (lower is better, <1 beats baseline)

- **tabpfn-ts:** 0.296
- **moirai_moe:** 0.357
- **moirai2:** 0.395
- **timesfm:** 0.444
- **chronos (chronos-2):** 0.457

### Ensembles

Median and inverse-confidence-weighted ensembles built from all 2-to-5-model combinations. Top 5 ensembles (all beat the best individual model, tabpfn-ts at 0.297):

- **median(moirai_moe + tabpfn-ts):** 0.274
- **inv_conf(moirai_moe + tabpfn-ts):** 0.275
- **median(tabpfn-ts + timesfm):** 0.296
- **inv_conf(tabpfn-ts + timesfm):** 0.305
- **median(moirai2 + tabpfn-ts):** 0.306

Full results in `summary_with_ensembles.csv`.

## Artifacts

- `results.csv` — all forecast outputs
- `metrics.csv` — per-model, per-horizon metrics
- `summary.csv` — aggregate metrics per model
- `results_with_ensembles.csv` — ensemble forecast outputs
- `metrics_with_ensembles.csv` — per-ensemble, per-horizon metrics
- `summary_with_ensembles.csv` — aggregate metrics per ensemble (sorted by rWIS)
