"""State-level competition-aligned benchmark with backfill correction.

Aligns our forecasting pipeline to the FluSight 2025-2026 competition:

- Origins restricted to Wednesday as_of dates matching competition deadlines
  (starting Nov 19, 2025).  Our horizon_step 1-4 maps to competition
  horizon 0-3 (nowcast through 3-week ahead).
- Backfill offsets computed from pre-season historical vintages only
  (as_of < 2025-11-01) to avoid gold-standard leakage.
- rWIS denominator uses vintaged FluSight baseline (predict from raw
  vintage, score against gold standard) matching the competition flow.
- NaN gaps filled with 0 in vintage series (recovers MA, MN, WV).

Models: chronos, tabpfn, timesfm, moirai2, moirai_moe.
Metrics: per-state log-rWIS, geometric mean rWIS, 50% and 95% coverage.

Usage:
    python -m src.state.run                          # all models
    python -m src.state.run --models chronos,tabpfn  # subset
"""

import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import gmean

from src.state.transform import (
    get_competition_as_of_dates,
    get_all_state_vintages,
    get_all_state_targets,
)
from src.analysis import (
    QUANTILE_LEVELS_23,
    compute_metrics,
    competition_baseline_wis_scale,
)
from src.backtest import (
    compute_backfill_offsets,
    apply_backfill_offsets,
    run_vintaged_backtest,
)

HERE = Path(__file__).parent

# Competition horizon labels: our h1-h4 = competition h0-h3
HORIZON_LABELS = {1: "h0 (nowcast)", 2: "h1", 3: "h2", 4: "h3"}

ALL_EXPERIMENT_MODELS = ["chronos", "tabpfn", "timesfm", "moirai2", "moirai_moe"]


def run(models: list[str] | None = None):
    # --- Determine competition-matching origin dates ---
    comp_dates = get_competition_as_of_dates()
    print(f"Competition-matching as_of dates: {len(comp_dates)}")
    for d in comp_dates:
        ref_sat = d + pd.Timedelta(days=3)
        print(f"  {d.strftime('%Y-%m-%d')} (Wed) → ref {ref_sat.strftime('%Y-%m-%d')} (Sat)")

    # --- Load data ---
    print("\nLoading state-level data...")

    # Historical vintages for backfill: pre-season only (no leakage)
    print("  Historical vintages (pre-season, for backfill offsets)...")
    historical_vintages = get_all_state_vintages(
        start="2023-09-01", end="2025-11-01",
    )

    # Test vintages: competition Wednesdays only
    print("  Test vintages (competition dates)...")
    test_vintages = get_all_state_vintages(
        start="2025-11-19", as_of_filter=comp_dates,
    )

    # Gold standard targets
    all_targets = get_all_state_targets()

    locations = sorted(test_vintages.keys())
    print(f"Loaded {len(locations)} locations for testing")

    if models is None:
        models = ALL_EXPERIMENT_MODELS
    all_results = []
    state_rwis = {}  # {model: {location: mean_rwis}}

    for i, loc in enumerate(locations):
        vintages = test_vintages[loc]
        target = all_targets[loc]
        print(f"\n[{i+1}/{len(locations)}] Location {loc} "
              f"({len(vintages)} origins, target {len(target)} weeks)")

        # --- Backfill correction from pre-season data ---
        hist = historical_vintages.get(loc)
        if hist is None or len(hist) == 0:
            print(f"  no historical vintages for {loc}, skipping backfill")
            corrected = vintages
        else:
            offsets = compute_backfill_offsets(
                hist, target,
                months=(11, 12, 1, 2, 3, 4, 5),
                max_lag=8,
            )
            corrected = apply_backfill_offsets(vintages, offsets)
            nonzero = {k: f"{v:.1f}" for k, v in offsets.items() if abs(v) > 0.01}
            print(f"  backfill offsets (pre-season): {nonzero}")

        # --- Run backtest with corrected vintages ---
        results = run_vintaged_backtest(
            corrected, target,
            models=models,
            horizon=4,
            quantile_levels=QUANTILE_LEVELS_23,
            preflight=(i == 0),  # only preflight on first state
        )

        if len(results) == 0:
            print(f"  no results for {loc}, skipping")
            continue

        results["location"] = loc
        all_results.append(results)

        # --- Competition baseline ---
        baseline_wis = competition_baseline_wis_scale(
            target, loc,
            horizons=[1, 2, 3, 4],
            wis_transform="log",
        )

        # --- Per-state model metrics ---
        metrics = compute_metrics(
            results, by_horizon=True,
            naive_wis_scale=baseline_wis,
            coverage_levels=[50, 95],
            wis_transform="log",
        )

        for model in metrics["model"].unique():
            m = metrics[metrics["model"] == model]
            mean_rwis = m["rwis"].mean()
            if model not in state_rwis:
                state_rwis[model] = {}
            if not np.isnan(mean_rwis):
                state_rwis[model][loc] = mean_rwis

    if not all_results:
        print("No results across any state!")
        return

    # --- Combine all state results ---
    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(HERE / "results" / "results.csv", index=False)

    # --- Aggregate: geometric mean of per-state rWIS ---
    print("\n" + "=" * 60)
    print("AGGREGATE RESULTS (geometric mean of per-state rWIS)")
    print(f"Baseline: FluSight competition baseline (scored against gold standard)")
    print(f"Scoring: log-transformed WIS, 23 quantile levels")
    print("=" * 60)

    summary_rows = []
    for model in models:
        if model not in state_rwis or len(state_rwis[model]) == 0:
            # Try matching by model name prefix
            model_names = combined[combined["model"].str.contains(model, case=False)]["model"].unique()
            for mn in model_names:
                if mn in state_rwis and len(state_rwis[mn]) > 0:
                    model = mn
                    break

        if model not in state_rwis or len(state_rwis[model]) == 0:
            continue

        rwis_values = list(state_rwis[model].values())
        geo_mean = gmean(rwis_values)
        arith_mean = np.mean(rwis_values)
        median_rwis = np.median(rwis_values)
        n_states = len(rwis_values)

        print(f"\n{model}:")
        print(f"  States scored: {n_states}")
        print(f"  Geometric mean rWIS: {geo_mean:.3f}")
        print(f"  Arithmetic mean rWIS: {arith_mean:.3f}")
        print(f"  Median rWIS: {median_rwis:.3f}")
        print(f"  Min: {min(rwis_values):.3f}, Max: {max(rwis_values):.3f}")

        summary_rows.append({
            "model": model,
            "geo_mean_rwis": geo_mean,
            "arith_mean_rwis": arith_mean,
            "median_rwis": median_rwis,
            "min_rwis": min(rwis_values),
            "max_rwis": max(rwis_values),
            "n_states": n_states,
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(HERE / "results" / "summary.csv", index=False)

    # --- Per-state rWIS detail ---
    detail_rows = []
    for model, locs in state_rwis.items():
        for loc, rwis in locs.items():
            detail_rows.append({
                "model": model,
                "location": loc,
                "rwis": rwis,
            })
    detail = pd.DataFrame(detail_rows)
    detail.to_csv(HERE / "results" / "per_state_rwis.csv", index=False)

    # --- Per-state metrics (all horizons) ---
    all_metrics = []
    for loc in locations:
        loc_results = combined[combined["location"] == loc]
        if len(loc_results) == 0:
            continue
        target = all_targets[loc]
        baseline_wis = competition_baseline_wis_scale(
            target, loc, horizons=[1, 2, 3, 4], wis_transform="log",
        )
        m = compute_metrics(
            loc_results, by_horizon=True,
            naive_wis_scale=baseline_wis,
            coverage_levels=[50, 95],
            wis_transform="log",
        )
        m["location"] = loc
        all_metrics.append(m)

    if all_metrics:
        metrics_combined = pd.concat(all_metrics, ignore_index=True)
        metrics_combined.to_csv(HERE / "results" / "metrics.csv", index=False)

    # --- Origins summary ---
    origin_dates = sorted(combined["origin_date"].unique())
    print(f"\n--- Origins ---")
    print(f"Total origins in results: {len(origin_dates)}")
    for od in origin_dates:
        od_ts = pd.Timestamp(od)
        as_of_wed = od_ts + pd.Timedelta(days=4)
        ref_sat = as_of_wed + pd.Timedelta(days=3)
        print(f"  origin {od_ts.strftime('%Y-%m-%d')} (Sat) "
              f"→ as_of {as_of_wed.strftime('%Y-%m-%d')} (Wed) "
              f"→ ref {ref_sat.strftime('%Y-%m-%d')} (Sat)")

    # --- Write README ---
    _write_readme(summary, detail, combined, comp_dates)
    print(f"\nExperiment saved to {HERE}/")


def _write_readme(summary, detail, results, comp_dates):
    n_origins = results["origin_date"].nunique()
    origin_min = pd.Timestamp(results["origin_date"].min())
    origin_max = pd.Timestamp(results["origin_date"].max())
    ref_min = (origin_min + pd.Timedelta(days=4+3)).strftime("%Y-%m-%d")
    ref_max = (origin_max + pd.Timedelta(days=4+3)).strftime("%Y-%m-%d")

    lines = [
        "# State-Level Competition-Aligned Benchmark",
        "",
        f"*Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        "",
        "## Description",
        "",
        "State-level FluSight forecasting benchmark aligned to the 2025-2026 "
        "competition schedule. Predictions use backfill-corrected vintaged data "
        "at each competition Wednesday deadline. Scoring uses log-transformed WIS "
        "against the vintaged FluSight flatline baseline (predict from raw vintage, "
        "score against gold standard), matching the official competition evaluation "
        "methodology.",
        "",
        "## Configuration",
        "",
        f"- **Locations:** {len(results['location'].unique())} (all non-US)",
        f"- **Models:** {', '.join(summary['model'])}",
        "- **Horizon:** 4 weeks (competition h0-h3: nowcast through 3-week ahead)",
        f"- **Competition origins:** {n_origins} (ref dates {ref_min} to {ref_max})",
        "- **Scoring:** log-transformed WIS (ln(x+1)), vintaged FluSight baseline rWIS",
        "- **Aggregation:** geometric mean of per-state rWIS",
        "- **Backfill correction:** additive mean, per-state, from pre-season vintages only",
        "- **Quantile levels:** 23",
        "- **NaN handling:** off-season gaps filled with 0 (all 52 states scored)",
        "",
        "## Competition Alignment",
        "",
        "- Origins match FluSight Wednesday 11pm ET deadlines",
        "- Our h1-h4 = competition h0-h3 (nowcast, 1-week, 2-week, 3-week ahead)",
        "- No data advantage: models see exactly the data available at each deadline",
        "- Baseline uses raw (uncorrected) vintage data, matching competition baseline",
        "- Backfill offsets computed from pre-season data only (no gold-standard leakage)",
        "",
        "## Results",
        "",
        "### Geometric mean rWIS across states (lower is better, <1 beats baseline)",
        "",
    ]

    for _, row in summary.iterrows():
        lines.append(
            f"- **{row['model']}**: {row['geo_mean_rwis']:.3f} "
            f"(median {row['median_rwis']:.3f}, "
            f"range {row['min_rwis']:.3f}-{row['max_rwis']:.3f}, "
            f"n={int(row['n_states'])} states)"
        )

    lines += [
        "",
        "## Artifacts",
        "",
        "- `results.csv` — all per-state forecast outputs with location column",
        "- `metrics.csv` — per-state, per-model, per-horizon metrics",
        "- `summary.csv` — aggregate geometric mean rWIS per model",
        "- `per_state_rwis.csv` — rWIS for each (model, state) pair",
        "",
    ]

    (HERE / "results" / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", type=str, default=None,
        help="Comma-separated model names to run (default: all)",
    )
    args = parser.parse_args()
    model_list = args.models.split(",") if args.models else None
    run(models=model_list)
