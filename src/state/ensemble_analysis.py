"""Ensemble combinations for state-level experiment.

Iterates through every 2-to-5-model combination of the quantile-producing
models and builds both median and inverse-confidence-weighted ensembles
for each.  Results are scored against the
vintaged FluSight baseline.

Usage:
    python -m src.state.ensemble_analysis
"""

from itertools import combinations
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import gmean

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

    grouped = subset.groupby(["origin_date", "horizon_step", "location"])
    rows = []

    for (origin, step, loc), group in grouped:
        if len(group) < len(models):
            continue

        row = {
            "origin_date": origin,
            "horizon_step": step,
            "target_date": group["target_date"].iloc[0],
            "actual": group["actual"].iloc[0],
            "location": loc,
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

    grouped = subset.groupby(["origin_date", "horizon_step", "location"])
    rows = []

    for (origin, step, loc), group in grouped:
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
            "location": loc,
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
    print("Loading state-level experiment results...")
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
    from src.state.transform import get_all_state_targets
    all_targets = get_all_state_targets()

    print("\nComputing per-state metrics...")
    locations = sorted(combined["location"].unique())
    all_model_names = sorted(combined["model"].unique())

    state_rwis = {}  # {model: {location: mean_rwis}}

    for loc in locations:
        loc_str = str(int(loc)).zfill(2) if isinstance(loc, (int, float)) else str(loc)
        target = all_targets.get(loc_str)
        if target is None:
            continue

        baseline_wis = competition_baseline_wis_scale(
            target, loc_str, horizons=[1, 2, 3, 4], wis_transform="log",
        )

        loc_results = combined[combined["location"] == loc]
        if len(loc_results) == 0:
            continue

        metrics = compute_metrics(
            loc_results, by_horizon=True,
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

    # Aggregate
    print("\n" + "=" * 60)
    print("RESULTS — STATE-LEVEL WITH ENSEMBLES")
    print("(geometric mean rWIS across states, lower is better)")
    print("=" * 60)

    summary_rows = []
    for model in all_model_names:
        if model not in state_rwis or len(state_rwis[model]) == 0:
            continue

        rwis_values = list(state_rwis[model].values())
        geo_mean = gmean(rwis_values)
        median_rwis = np.median(rwis_values)
        n_states = len(rwis_values)

        summary_rows.append({
            "model": model,
            "geo_mean_rwis": geo_mean,
            "median_rwis": median_rwis,
            "n_states": n_states,
        })

    summary = pd.DataFrame(summary_rows).sort_values("geo_mean_rwis")
    summary.to_csv(HERE / "results" / "summary_with_ensembles.csv", index=False)

    print(f"\n{'Model':<65s}  {'Geo rWIS':>8s}  {'Median':>8s}  {'N':>3s}")
    print("-" * 90)
    for _, row in summary.iterrows():
        print(f"{row['model']:<65s}  {row['geo_mean_rwis']:8.3f}  "
              f"{row['median_rwis']:8.3f}  {int(row['n_states']):3d}")

    print(f"\nResults saved to {HERE / 'results'}/")


if __name__ == "__main__":
    run()
