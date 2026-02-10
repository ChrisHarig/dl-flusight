# State-Level Competition-Aligned Benchmark

## Description

State-level FluSight forecasting benchmark aligned to the 2025-2026 competition schedule. Predictions use backfill-corrected vintaged data at each competition Wednesday deadline. Scoring uses log-transformed WIS against the vintaged FluSight flatline baseline (predict from raw vintage, score against gold standard), matching the official competition evaluation methodology.

## Configuration

- **Locations:** 52 (all non-US)
- **Models:** chronos (chronos-2), tabpfn-ts, timesfm, moirai2, moirai_moe
- **Horizon:** 4 weeks (competition h0-h3: nowcast through 3-week ahead)
- **Competition origins:** 10 (ref dates 2025-11-22 to 2026-01-31)
- **Scoring:** log-transformed WIS (ln(x+1)), vintaged FluSight baseline rWIS
- **Aggregation:** geometric mean of per-state rWIS
- **Backfill correction:** additive mean, per-state, from pre-season vintages only
- **Quantile levels:** 23
- **NaN handling:** off-season gaps filled with 0 (all 52 states scored)

## Results

### Geo mean rWIS across states (lower is better, <1 beats baseline)

- **moirai_moe:** 0.534
- **timesfm:** 0.554
- **moirai2:** 0.564
- **tabpfn-ts:** 0.572
- **chronos (chronos-2):** 0.587

### Ensembles

Median and inverse-confidence-weighted ensembles built from all 2-to-5-model combinations (45 states scored). Top ensembles that beat the best individual model (moirai_moe, 0.525):

- **median(tabpfn-ts + timesfm):** 0.481
- **median(moirai_moe + tabpfn-ts):** 0.488
- **inv_conf(moirai_moe + tabpfn-ts + timesfm):** 0.492
- **inv_conf(tabpfn-ts + timesfm):** 0.494
- **inv_conf(moirai_moe + tabpfn-ts):** 0.501

Full results in `summary_with_ensembles.csv`.

## Artifacts

- `results.csv` — all per-state forecast outputs with location column
- `metrics.csv` — per-state, per-model, per-horizon metrics
- `summary.csv` — aggregate geometric mean rWIS per model
- `per_state_rwis.csv` — rWIS for each (model, state) pair
- `results_with_ensembles.csv` — ensemble per-state forecast outputs
- `summary_with_ensembles.csv` — aggregate geometric mean rWIS per ensemble (sorted by rWIS)
