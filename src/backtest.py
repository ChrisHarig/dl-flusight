"""
Backtesting & backfill correction for FluSight experiments.
"""

import inspect
from collections import defaultdict

import numpy as np
import pandas as pd

from src.analysis import vintaged_rolling_forecast
from src.forecasters import ALL_MODELS, ALL_PINGS, preflight_model


def run_vintaged_backtest(
    vintages: dict[pd.Timestamp, pd.Series],
    target: pd.Series,
    models: list[str],
    horizon: int = 4,
    preflight: bool = True,
    preflight_timeout: int = 120,
    preflight_retries: int = 1,
    quantile_levels: list[float] | None = None,
) -> pd.DataFrame:
    """
    Run vintaged backtesting for each model and return combined results.

    Parameters
    ----------
    vintages : dict[pd.Timestamp, pd.Series]
        Mapping from origin date to the full historical series available at
        that origin.
    target : pd.Series
        Finalized ground-truth series indexed by datetime.
    models : list[str]
        Model names to evaluate (keys in ALL_MODELS).
    horizon : int
        Number of steps to forecast at each origin.
    preflight : bool
        If True, ping each model before running its backtest.
    preflight_timeout : int
        Per-model timeout in seconds for the preflight ping.
    preflight_retries : int
        Number of extra attempts after the first ping failure.
    quantile_levels : list[float] or None
        Quantile levels to request from each model.
    """
    all_results = []

    for name in models:
        fn = ALL_MODELS.get(name)
        if fn is None:
            print(f"  unknown model '{name}', skipping")
            continue

        if preflight:
            ping_fn = ALL_PINGS.get(name)
            if ping_fn is not None:
                status = preflight_model(
                    name, ping_fn,
                    timeout=preflight_timeout,
                    retries=preflight_retries,
                )
                if status == "skip":
                    continue

        print(f"  evaluating {name}...")
        kwargs = {}
        if quantile_levels is not None:
            sig = inspect.signature(fn)
            if "quantile_levels" in sig.parameters:
                kwargs["quantile_levels"] = quantile_levels
        results = vintaged_rolling_forecast(
            vintages, target, fn, horizon=horizon, **kwargs,
        )

        if len(results) == 0:
            print(f"  {name}: no results (all forecasts failed)")
            continue

        all_results.append(results)
        n_origins = results["origin_date"].nunique()
        print(f"  {name}: {n_origins} origins, {len(results)} forecast points")

    if not all_results:
        return pd.DataFrame()

    return pd.concat(all_results, ignore_index=True)


# ---------------------------------------------------------------------------
# Backfill correction
# ---------------------------------------------------------------------------

def compute_backfill_offsets(
    vintages: dict[pd.Timestamp, pd.Series],
    target: pd.Series,
    months: tuple[int, ...] = (11, 12, 1, 2, 3, 4, 5),
    max_lag: int = 8,
) -> dict[int, float]:
    """
    Compute average additive backfill offset per lag week.

    For each vintage, compares preliminary values to finalized ground truth
    at each lag (weeks between as_of release date and data week).

    Parameters
    ----------
    vintages : dict[pd.Timestamp, pd.Series]
        Mapping from as_of date to historical series.
    target : pd.Series
        Finalized ground-truth series indexed by datetime.
    months : tuple[int, ...]
        Calendar months to include when computing averages.
    max_lag : int
        Maximum lag in weeks to compute offsets for.

    Returns
    -------
    dict[int, float]
        Mapping from lag (weeks) to mean additive offset.
    """
    deficits: dict[int, list[float]] = defaultdict(list)

    for as_of, series in vintages.items():
        for date, value in series.items():
            if date.month not in months:
                continue
            lag = (as_of - date).days // 7
            if lag < 0 or lag > max_lag:
                continue
            if date not in target.index:
                continue
            finalized = target[date]
            if pd.notna(value) and pd.notna(finalized):
                deficits[lag].append(finalized - value)

    offsets = {}
    for lag in range(max_lag + 1):
        if deficits[lag]:
            offsets[lag] = float(np.mean(deficits[lag]))
        else:
            offsets[lag] = 0.0

    return offsets


def apply_backfill_offsets(
    vintages: dict[pd.Timestamp, pd.Series],
    offsets: dict[int, float],
) -> dict[pd.Timestamp, pd.Series]:
    """
    Apply precomputed backfill offsets to vintage series.

    For each data point in each vintage, adds the lag-appropriate offset
    to correct for systematic underreporting in preliminary data.

    Parameters
    ----------
    vintages : dict[pd.Timestamp, pd.Series]
        Original vintage series (not modified in place).
    offsets : dict[int, float]
        Lag -> additive offset from compute_backfill_offsets().

    Returns
    -------
    dict[pd.Timestamp, pd.Series]
        Corrected copies of the input vintages.
    """
    corrected = {}
    for as_of, series in vintages.items():
        adjusted = series.copy()
        for date in adjusted.index:
            lag = (as_of - date).days // 7
            if lag in offsets:
                adjusted[date] += offsets[lag]
        corrected[as_of] = adjusted

    return corrected
