"""National competition-aligned benchmark with backfill correction.

Same methodology as state but for US national aggregate only:

- Origins restricted to Wednesday as_of dates matching competition deadlines
  (starting Nov 19, 2025).  Our horizon_step 1-4 maps to competition
  horizon 0-3 (nowcast through 3-week ahead).
- Backfill offsets computed from pre-season historical vintages only
  (as_of < 2025-11-01) to avoid gold-standard leakage.
- rWIS denominator uses vintaged FluSight baseline (predict from raw
  vintage, score against gold standard) matching the competition flow.

Models: chronos, tabpfn, timesfm, moirai2, moirai_moe.
Metrics: log-rWIS, 50% and 95% coverage.

Usage:
    python -m src.national.run                          # all models
    python -m src.national.run --models chronos,tabpfn  # subset
"""

import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import gmean

from src.national.transform import (
    get_competition_as_of_dates,
    get_us_vintages,
    get_us_target,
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
    print("\nLoading US national data...")

    # Historical vintages for backfill: pre-season only (no leakage)
    print("  Historical vintages (pre-season, for backfill offsets)...")
    historical_vintages = get_us_vintages(
        start="2023-09-01", end="2025-11-01",
    )

    # Test vintages: competition Wednesdays only
    print("  Test vintages (competition dates)...")
    test_vintages = get_us_vintages(
        start="2025-11-19", as_of_filter=comp_dates,
    )

    # Gold standard target
    target = get_us_target()

    print(f"Loaded {len(test_vintages)} test vintages, target {len(target)} weeks")

    if models is None:
        models = ALL_EXPERIMENT_MODELS

    # --- Backfill correction from pre-season data ---
    if len(historical_vintages) == 0:
        print("  No historical vintages, skipping backfill correction")
        corrected = test_vintages
    else:
        offsets = compute_backfill_offsets(
            historical_vintages, target,
            months=(11, 12, 1, 2, 3, 4, 5),
            max_lag=8,
        )
        corrected = apply_backfill_offsets(test_vintages, offsets)
        nonzero = {k: f"{v:.1f}" for k, v in offsets.items() if abs(v) > 0.01}
        print(f"  Backfill offsets (pre-season): {nonzero}")

    # --- Run backtest with corrected vintages ---
    print("\nRunning backtest...")
    results = run_vintaged_backtest(
        corrected, target,
        models=models,
        horizon=4,
        quantile_levels=QUANTILE_LEVELS_23,
        preflight=True,
    )

    if len(results) == 0:
        print("No results!")
        return

    results["location"] = "US"
    results.to_csv(HERE / "results" / "results.csv", index=False)

    # --- Competition baseline ---
    baseline_wis = competition_baseline_wis_scale(
        target, "US",
        horizons=[1, 2, 3, 4],
        wis_transform="log",
    )

    # --- Metrics ---
    metrics = compute_metrics(
        results, by_horizon=True,
        naive_wis_scale=baseline_wis,
        coverage_levels=[50, 95],
        wis_transform="log",
    )
    metrics["location"] = "US"
    metrics.to_csv(HERE / "results" / "metrics.csv", index=False)

    # --- Summary ---
    print("\n" + "=" * 60)
    print("RESULTS — US NATIONAL (competition-aligned)")
    print(f"Baseline: FluSight competition baseline (scored against gold standard)")
    print(f"Scoring: log-transformed WIS, 23 quantile levels")
    print("=" * 60)

    summary_rows = []
    for model in metrics["model"].unique():
        m = metrics[metrics["model"] == model]
        rwis_valid = m["rwis"].dropna()
        mean_rwis = gmean(rwis_valid) if len(rwis_valid) > 0 else np.nan
        wis_valid = m["wis"].dropna()
        mean_wis = gmean(wis_valid) if len(wis_valid) > 0 else np.nan
        cov50 = m["coverage_50"].mean() if "coverage_50" in m.columns else np.nan
        cov95 = m["coverage_95"].mean() if "coverage_95" in m.columns else np.nan

        print(f"\n{model}:")
        print(f"  Mean rWIS: {mean_rwis:.3f}")
        print(f"  Mean WIS: {mean_wis:.3f}")
        print(f"  Coverage 50%: {cov50:.1%}" if not np.isnan(cov50) else "  Coverage 50%: N/A")
        print(f"  Coverage 95%: {cov95:.1%}" if not np.isnan(cov95) else "  Coverage 95%: N/A")

        summary_rows.append({
            "model": model,
            "mean_rwis": mean_rwis,
            "mean_wis": mean_wis,
            "coverage_50": cov50,
            "coverage_95": cov95,
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(HERE / "results" / "summary.csv", index=False)

    # --- Per-horizon breakdown ---
    print("\n--- Per-horizon rWIS ---")
    for h in sorted(metrics["horizon_step"].unique()):
        h_label = HORIZON_LABELS.get(h, f"h{h}")
        print(f"\n{h_label}:")
        for model in metrics["model"].unique():
            m = metrics[(metrics["model"] == model) & (metrics["horizon_step"] == h)]
            if len(m) > 0:
                print(f"  {model}: {m['rwis'].values[0]:.3f}")

    # --- Origins summary ---
    origin_dates = sorted(results["origin_date"].unique())
    print(f"\n--- Origins ---")
    print(f"Total origins: {len(origin_dates)}")
    for od in origin_dates:
        od_ts = pd.Timestamp(od)
        as_of_wed = od_ts + pd.Timedelta(days=4)
        ref_sat = as_of_wed + pd.Timedelta(days=3)
        print(f"  origin {od_ts.strftime('%Y-%m-%d')} (Sat) "
              f"→ as_of {as_of_wed.strftime('%Y-%m-%d')} (Wed) "
              f"→ ref {ref_sat.strftime('%Y-%m-%d')} (Sat)")

    # --- Write README ---
    _write_readme(summary, metrics, results, comp_dates)
    print(f"\nExperiment saved to {HERE}/")


def _write_readme(summary, metrics, results, comp_dates):
    n_origins = results["origin_date"].nunique()
    origin_min = pd.Timestamp(results["origin_date"].min())
    origin_max = pd.Timestamp(results["origin_date"].max())
    ref_min = (origin_min + pd.Timedelta(days=4+3)).strftime("%Y-%m-%d")
    ref_max = (origin_max + pd.Timedelta(days=4+3)).strftime("%Y-%m-%d")

    lines = [
        "# National Competition-Aligned Benchmark",
        "",
        f"*Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        "",
        "## Description",
        "",
        "US national FluSight forecasting benchmark aligned to the 2025-2026 "
        "competition schedule. Same methodology as state but for "
        "the single US national aggregate. Predictions use backfill-corrected "
        "vintaged data at each competition Wednesday deadline. Scoring uses "
        "log-transformed WIS against the vintaged FluSight flatline baseline.",
        "",
        "## Configuration",
        "",
        "- **Location:** US national",
        f"- **Models:** {', '.join(summary['model'])}",
        "- **Horizon:** 4 weeks (competition h0-h3: nowcast through 3-week ahead)",
        f"- **Competition origins:** {n_origins} (ref dates {ref_min} to {ref_max})",
        "- **Scoring:** log-transformed WIS (ln(x+1)), vintaged FluSight baseline rWIS",
        "- **Backfill correction:** additive mean from pre-season vintages only",
        "- **Quantile levels:** 23",
        "",
        "## Results",
        "",
        "### Mean rWIS (lower is better, <1 beats baseline)",
        "",
    ]

    for _, row in summary.iterrows():
        lines.append(f"- **{row['model']}**: {row['mean_rwis']:.3f}")

    lines += [
        "",
        "### Per-horizon rWIS",
        "",
    ]

    for h in sorted(metrics["horizon_step"].unique()):
        h_label = HORIZON_LABELS.get(h, f"h{h}")
        lines.append(f"**{h_label}:**")
        for model in metrics["model"].unique():
            m = metrics[(metrics["model"] == model) & (metrics["horizon_step"] == h)]
            if len(m) > 0:
                lines.append(f"- {model}: {m['rwis'].values[0]:.3f}")
        lines.append("")

    lines += [
        "## Artifacts",
        "",
        "- `results.csv` — all forecast outputs",
        "- `metrics.csv` — per-model, per-horizon metrics",
        "- `summary.csv` — aggregate metrics per model",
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
