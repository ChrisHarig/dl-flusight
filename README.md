# Deep Learning Models on FluSight

Zero-shot foundation time-series models are competitive with the best submissions to the CDC FluSight influenza hospitalization forecasting challenge. This repo reproduces that result end to end.

The [CDC FluSight Forecast Hub](https://github.com/cdcepi/FluSight-forecast-hub) is a collaborative forecasting challenge where teams submit weekly probabilistic nowcasts and 1–3 week ahead forecasts of state-level influenza hospital admissions. Models are scored using the Weighted Interval Score (WIS) on log-transformed values, then compared to a baseline via relative WIS (rWIS). An rWIS below 1.0 means the model outperforms the baseline. The [FluSight-ensemble](https://github.com/cdcepi/FluSight-forecast-hub), which combines all participating models, is typically the top performer each season.

We evaluate five foundation models — **Chronos-2** (Amazon), **TabPFN-TS** (Prior Labs), **TimesFM** (Google), **Moirai 2.0** (Salesforce), and **Moirai-MoE** (Salesforce) — using the exact data and scoring methodology of the 2025–2026 competition.

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure TabPFN API key
cp config.py.example config.py
# Edit config.py with your key from https://ux.priorlabs.ai

# 3. Download data (see Data section below) into data/

# 4. Run experiments
python -m src.national.run
python -m src.state.run

# 5. Generate plots (interactive HTML, embeddable)
python -m src.plots

# 6. Ensemble analysis
python -m src.national.ensemble_analysis
python -m src.state.ensemble_analysis
```

## Data

All data comes from the [CDC FluSight Forecast Hub](https://github.com/cdcepi/FluSight-forecast-hub) and should be placed in `data/`.

**Vintaged data** (`time-series.csv`) — What forecasters actually see at each weekly deadline. Each row records a hospitalization count tagged with an `as_of` date indicating when it was released. Early releases are preliminary and get revised upward over the following weeks. This is the input to all models — no model ever sees future revisions.

**Gold standard targets** (`target-hospital-admissions.csv`) — The CDC's finalized hospitalization counts after all revisions are complete. This is what all forecasts are scored against, matching the official competition evaluation.

**Competition submissions** (`competition/`, optional) — Weekly submission files from FluSight-ensemble and other teams, used for head-to-head comparison.

Source links:
- Vintaged + target data: [cdcepi/FluSight-forecast-hub/target-data/](https://github.com/cdcepi/FluSight-forecast-hub/tree/main/target-data)
- Competition submissions: [cdcepi/FluSight-forecast-hub/model-output/](https://github.com/cdcepi/FluSight-forecast-hub/tree/main/model-output)

## Transform

The raw vintaged CSV is reshaped into per-location, per-deadline time series that replicate what a forecaster would have available at each competition Wednesday.

1. **Vintage filtering** — Only `as_of` dates matching FluSight Wednesday 11pm ET deadlines (starting 2025-11-19) are kept for the test period. Pre-season vintages (before 2025-11-01) are loaded separately for backfill calibration.
2. **NaN gap filling** — States with summer off-season reporting gaps (MA, MN, WV) have their weekly series reindexed to complete Saturday dates and filled with zeros, since NaN here means no reported hospitalizations.
3. **Backfill correction** — Preliminary vintage counts systematically undercount actual admissions. Additive offsets are computed from pre-season historical data only (no gold-standard leakage) and applied to the test vintages before forecasting.

The transform code lives in `src/state/transform.py` and `src/national/transform.py`.

## Experiments

Both experiments use the same pipeline: load vintaged data, apply backfill correction, forecast with each model, score against gold standard targets using the vintaged FluSight baseline as the rWIS denominator.

**National** (`src/national/run.py`) — US national aggregate. Single location, all competition weeks.

**State-level** (`src/state/run.py`) — All 52 non-US locations (50 states + DC + Puerto Rico). Per-state rWIS is aggregated via geometric mean, matching FluSight evaluation convention. This is the primary result.

Configuration shared by both:
- **Horizons:** 4 weeks (competition h0 nowcast through h3 three-week ahead)
- **Quantile levels:** 23 (matching CDC submission format)
- **Scoring:** log-transformed WIS with ln(x+1), vintaged baseline rWIS
- **Models:** Chronos-2 (local), TabPFN-TS (cloud API), TimesFM (local), Moirai 2.0 (local), Moirai-MoE (local)

The ensemble analysis creates combined predictions from the foundation models using median and inverse-confidence-weighted methods across all 2-to-5-model combinations.

## Results

Across the 2025–2026 season, the foundation models achieve geometric mean state-level rWIS comparable to or better than the top model from this years competition thus far: UMass-Flusion. Detailed per-state and per-week breakdowns are generated by the experiment runners.
