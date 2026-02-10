"""Ensemble combinations for national experiment.

Iterates through every 2-to-5-model combination of the quantile-producing
models and builds both median and inverse-confidence-weighted ensembles
for each.  Results are scored against the
vintaged FluSight baseline.

Usage:
    python -m src.national.ensemble_analysis
"""

from itertools import combinations
from pathlib import Path

import pandas as pd
import numpy as np

from src.analysis import (
    compute_metrics,
    competition_baseline_wis_scale,
)

HERE = Path(__file__).parent


def load_results():
    """Load experiment results."""
    return pd.read_csv(HERE / "results" / "results.csv")


def _quantile_models(results: pd.DataFrame) -> list[str]:
    """Return model names that produce quantile forecasts."""
    return results["model"].unique().tolist()


def create_ensemble_median(results: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Create ensemble by taking median of quantiles across models."""
    subset = results[results["model"].isin(models)].copy()
    q_cols = [c for c in results.columns if c.startswith("q_")]

    grouped = subset.groupby(["origin_date", "horizon_step"])
    rows = []

    for (origin, step), group in grouped:
        if len(group) < len(models):
            continue

        row = {
            "origin_date": origin,
            "horizon_step": step,
            "target_date": group["target_date"].iloc[0],
            "actual": group["actual"].iloc[0],
            "location": group["location"].iloc[0],
            "model": f"ensemble_median({'+'.join(sorted(models))})",
        }

        for q in q_cols:
            row[q] = group[q].median()

        row["predicted"] = row.get("q_0.5", group["predicted"].median())
        row["median"] = row["predicted"]
        row["lower"] = row.get("q_0.1", group["lower"].median())
        row["upper"] = row.get("q_0.9", group["upper"].median())

        rows.append(row)

    return pd.DataFrame(rows)


def create_ensemble_inverse_confidence(results: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Create ensemble weighted by inverse prediction interval width."""
    subset = results[results["model"].isin(models)].copy()
    q_cols = [c for c in results.columns if c.startswith("q_")]

    grouped = subset.groupby(["origin_date", "horizon_step"])
    rows = []

    for (origin, step), group in grouped:
        if len(group) < len(models):
            continue

        widths = (group["upper"] - group["lower"]).values
        valid = ~np.isnan(widths) & (widths > 0)
        if valid.any():
            inv_w = np.where(valid, 1.0 / widths, 0.0)
            weights = inv_w / inv_w.sum()
        else:
            weights = np.ones(len(group)) / len(group)

        row = {
            "origin_date": origin,
            "horizon_step": step,
            "target_date": group["target_date"].iloc[0],
            "actual": group["actual"].iloc[0],
            "location": group["location"].iloc[0],
            "model": f"ensemble_inv_conf({'+'.join(sorted(models))})",
        }

        for q in q_cols:
            row[q] = np.dot(weights, group[q].values)

        row["predicted"] = np.dot(weights, group["predicted"].values)
        row["median"] = row["predicted"]
        row["lower"] = np.dot(weights, group["lower"].values)
        row["upper"] = np.dot(weights, group["upper"].values)

        rows.append(row)

    return pd.DataFrame(rows)


def run():
    print("Loading national experiment results...")
    results = load_results()

    quantile_models = _quantile_models(results)
    print(f"Quantile models ({len(quantile_models)}): {quantile_models}")

    # Build all 2-to-N combinations × 2 ensemble methods
    ensemble_dfs = []
    for k in range(2, len(quantile_models) + 1):
        for combo in combinations(quantile_models, k):
            combo_list = list(combo)
            ens_med = create_ensemble_median(results, combo_list)
            ens_inv = create_ensemble_inverse_confidence(results, combo_list)
            ensemble_dfs.append(ens_med)
            ensemble_dfs.append(ens_inv)
            print(f"  {'+'.join(sorted(combo_list))}: "
                  f"median={len(ens_med)}, inv_conf={len(ens_inv)}")

    print(f"\nTotal ensemble variants: {len(ensemble_dfs)}")

    # Combine original results + all ensembles
    combined = pd.concat([results] + ensemble_dfs, ignore_index=True)
    combined.to_csv(HERE / "results" / "results_with_ensembles.csv", index=False)

    # Score all models
    from src.national.transform import get_us_target
    target = get_us_target()

    baseline_wis = competition_baseline_wis_scale(
        target, "US", horizons=[1, 2, 3, 4], wis_transform="log",
    )

    print("\nComputing metrics...")
    metrics = compute_metrics(
        combined, by_horizon=True,
        naive_wis_scale=baseline_wis,
        coverage_levels=[50, 95],
        wis_transform="log",
    )
    metrics.to_csv(HERE / "results" / "metrics_with_ensembles.csv", index=False)

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS — US NATIONAL WITH ENSEMBLES")
    print("(mean rWIS across horizons, lower is better)")
    print("=" * 60)

    summary_rows = []
    for model in sorted(metrics["model"].unique()):
        m = metrics[metrics["model"] == model]
        mean_rwis = m["rwis"].mean()
        mean_wis = m["wis"].mean()

        summary_rows.append({
            "model": model,
            "mean_rwis": mean_rwis,
            "mean_wis": mean_wis,
        })

    summary = pd.DataFrame(summary_rows).sort_values("mean_rwis")
    summary.to_csv(HERE / "results" / "summary_with_ensembles.csv", index=False)

    print(f"\n{'Model':<65s}  {'Mean rWIS':>9s}  {'Mean WIS':>9s}")
    print("-" * 90)
    for _, row in summary.iterrows():
        print(f"{row['model']:<65s}  {row['mean_rwis']:9.3f}  {row['mean_wis']:9.3f}")

    print(f"\nResults saved to {HERE / 'results'}/")


if __name__ == "__main__":
    run()
