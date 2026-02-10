"""
Metrics & scoring for FluSight forecasting benchmarks.

Provides WIS computation, rWIS scaling, and forecast output normalisation.
"""

import functools
import glob
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Quantile level presets
# ---------------------------------------------------------------------------

QUANTILE_LEVELS_23: list[float] = [
    0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99,
]


# ---------------------------------------------------------------------------
# Output normalisation — bridge between raw model dicts and evaluation
# ---------------------------------------------------------------------------

def _extract_forecast(fc: dict) -> dict:
    """
    Extract normalised forecast components from any model's output dict.

    Handles the different output schemas:
      - Chronos:        mean + quantiles array (horizon, n_quantiles)
      - TabPFN:         point_forecast + quantiles dict {float: array}
    Returns
    -------
    dict with keys:
        point     : np.ndarray             — model's native point forecast
        median    : np.ndarray | None       — 0.5 quantile
        lower     : np.ndarray | None       — 0.1 quantile
        upper     : np.ndarray | None       — 0.9 quantile
        quantiles : dict[float, np.ndarray] — all available quantile forecasts
    """
    point = None
    median = None
    lower = None
    upper = None
    quantiles: dict[float, np.ndarray] = {}

    # --- Chronos ---
    if "mean" in fc and "quantiles" in fc and isinstance(fc["quantiles"], np.ndarray):
        point = fc["mean"]
        q = fc["quantiles"]  # (horizon, n_quantiles)
        levels = fc.get("quantile_levels", [])
        if len(levels) > 0 and q.ndim == 2 and q.shape[1] > 0:
            levels_arr = np.array([float(l) for l in levels])
            # Build full quantiles dict
            for i, lev in enumerate(levels_arr):
                quantiles[round(float(lev), 3)] = q[:, i]
            # Extract specific quantiles
            idx_lo = np.argmin(np.abs(levels_arr - 0.1))
            idx_hi = np.argmin(np.abs(levels_arr - 0.9))
            idx_med = np.argmin(np.abs(levels_arr - 0.5))
            lower = q[:, idx_lo]
            upper = q[:, idx_hi]
            median = q[:, idx_med]

    # --- TabPFN ---
    elif "point_forecast" in fc:
        point = fc["point_forecast"]
        quantiles_dict = fc.get("quantiles", {})
        for lev, arr in quantiles_dict.items():
            quantiles[round(float(lev), 3)] = np.asarray(arr)
        if 0.1 in quantiles:
            lower = quantiles[0.1]
        if 0.9 in quantiles:
            upper = quantiles[0.9]
        if 0.5 in quantiles:
            median = quantiles[0.5]

    if point is None:
        raise ValueError(f"Cannot extract point forecast from keys: {list(fc.keys())}")

    return {
        "point": np.asarray(point),
        "median": np.asarray(median) if median is not None else None,
        "lower": lower,
        "upper": upper,
        "quantiles": quantiles,
    }


# ---------------------------------------------------------------------------
# Vintaged rolling-origin backtesting
# ---------------------------------------------------------------------------

def vintaged_rolling_forecast(
    vintages: dict[pd.Timestamp, pd.Series],
    target: pd.Series,
    model_fn: Callable,
    horizon: int = 4,
    **model_kwargs,
) -> pd.DataFrame:
    """
    Evaluate a model using pre-built vintaged series and separate ground truth.

    Unlike a simple rolling forecast which slides an expanding window over a
    single static series, this function accepts one series per origin
    (representing what a forecaster actually knew at that date) and evaluates
    predictions against a separate finalized target series.

    Parameters
    ----------
    vintages : dict[pd.Timestamp, pd.Series]
        Mapping from origin date to the full historical series available at
        that origin.
    target : pd.Series
        Finalized ground-truth series indexed by datetime.
    model_fn : callable
        Forecast function matching the forecasters.py signature.
    horizon : int
        Number of steps to forecast at each origin.
    **model_kwargs
        Additional keyword arguments passed to model_fn.

    Returns
    -------
    pd.DataFrame
        Columns: origin_date, horizon_step, target_date, actual, predicted,
        median, lower, upper, model, q_*.
    """
    results = []

    for origin_key in sorted(vintages.keys()):
        train = vintages[origin_key]
        if len(train) == 0:
            continue

        try:
            fc = model_fn(train, horizon, **model_kwargs)
        except Exception as e:
            print(f"  forecast failed at origin {origin_key.date()}: {e}")
            continue

        ex = _extract_forecast(fc)
        origin_date = train.index[-1]

        # Build target dates: horizon weeks after the last vintage date
        for h in range(horizon):
            target_date = origin_date + pd.Timedelta(weeks=h + 1)
            if target_date not in target.index:
                continue

            actual = target.loc[target_date]
            row = {
                "origin_date": origin_date,
                "horizon_step": h + 1,
                "target_date": target_date,
                "actual": actual,
                "predicted": ex["point"][h],
                "median": ex["median"][h] if ex["median"] is not None else np.nan,
                "lower": ex["lower"][h] if ex["lower"] is not None else np.nan,
                "upper": ex["upper"][h] if ex["upper"] is not None else np.nan,
                "model": fc["model"],
            }
            for lev, arr in ex["quantiles"].items():
                row[f"q_{lev}"] = arr[h]
            results.append(row)

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    results_df: pd.DataFrame,
    by_horizon: bool = False,
    naive_wis_scale: float | dict[int, float] | None = None,
    coverage_levels: list[int] | None = None,
    wis_transform: str | None = None,
) -> pd.DataFrame:
    """
    Compute forecast accuracy metrics from rolling_forecast output.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output of rolling_forecast() or vintaged_rolling_forecast().
    by_horizon : bool
        If True, compute metrics separately for each horizon step.
    naive_wis_scale : float, dict[int, float], or None
        WIS of a baseline forecast, used to compute rWIS.
    coverage_levels : list[int] or None
        Prediction interval coverage levels to compute, in percent.
        Defaults to [50, 80, 95].
    wis_transform : str or None
        Transform applied before WIS computation.  "log" applies ln(x + 1).

    Returns
    -------
    pd.DataFrame
        Columns: model, horizon_step (if by_horizon), wis, rwis,
        coverage_*, n.
    """
    if coverage_levels is None:
        coverage_levels = [50, 80, 95]
    # Identify quantile columns present in the DataFrame
    q_cols = sorted(
        [c for c in results_df.columns if c.startswith("q_")],
        key=lambda c: float(c.split("_")[1]),
    )

    # Pre-compute which coverage levels have matching quantile columns
    _cov_col_pairs: list[tuple[int, str | None, str | None]] = []
    for level in coverage_levels:
        lower_q = round((100 - level) / 200, 4)
        upper_q = round((100 + level) / 200, 4)
        lo_col = None
        hi_col = None
        for c in q_cols:
            c_level = float(c.split("_")[1])
            if abs(c_level - lower_q) < 1e-6:
                lo_col = c
            if abs(c_level - upper_q) < 1e-6:
                hi_col = c
        _cov_col_pairs.append((level, lo_col, hi_col))

    # Resolve naive_wis_scale into a callable that returns the right
    # denominator for each group (scalar or per-horizon).
    if isinstance(naive_wis_scale, dict):
        _wis_scale_mean = (
            np.mean(list(naive_wis_scale.values()))
            if naive_wis_scale else None
        )
        def _get_wis_denom(group):
            if by_horizon and "horizon_step" in group.columns:
                h = int(group["horizon_step"].iloc[0])
                return naive_wis_scale.get(h)
            return _wis_scale_mean
    elif naive_wis_scale is not None:
        def _get_wis_denom(group):
            return naive_wis_scale
    else:
        def _get_wis_denom(group):
            return None

    def _metrics(group):
        actual = group["actual"].values
        row = {}

        # WIS — Weighted Interval Score (Bracher et al., 2021)
        wis = np.nan
        if len(q_cols) >= 9:
            if wis_transform == "log":
                wis_actual = np.log1p(np.maximum(actual, 0))
                wis_group = group.copy()
                for c in q_cols:
                    wis_group[c] = np.log1p(np.maximum(wis_group[c], 0))
                wis = _compute_wis(wis_group, wis_actual, q_cols)
            else:
                wis = _compute_wis(group, actual, q_cols)
        row["wis"] = wis
        wis_denom = _get_wis_denom(group)
        if wis_denom is not None and wis_denom > 0:
            row["rwis"] = wis / wis_denom if not np.isnan(wis) else np.nan

        row["n"] = len(group)

        # Coverage at each requested level (from quantile columns)
        for level, lo_col, hi_col in _cov_col_pairs:
            cov = np.nan
            if lo_col is not None and hi_col is not None:
                lo_vals = group[lo_col].values
                hi_vals = group[hi_col].values
                if not (np.all(np.isnan(lo_vals)) or np.all(np.isnan(hi_vals))):
                    in_bounds = (actual >= lo_vals) & (actual <= hi_vals)
                    cov = in_bounds.mean() * 100
            row[f"coverage_{level}"] = cov

        return pd.Series(row)

    group_cols = ["model"]
    if by_horizon:
        group_cols.append("horizon_step")

    return results_df.groupby(group_cols).apply(_metrics).reset_index()


def _compute_wis(
    group: pd.DataFrame,
    actual: np.ndarray,
    q_cols: list[str],
) -> float:
    """
    Weighted Interval Score for a group of observations.

    Uses the symmetric central-interval decomposition from Bracher et al.
    (2021).
    """
    # Map column names to their quantile levels
    levels = {c: float(c.split("_")[1]) for c in q_cols}

    # Pair symmetric quantiles into central intervals
    intervals = []
    level_cols = sorted(levels.items(), key=lambda x: x[1])
    lo_cols = [(c, l) for c, l in level_cols if l < 0.5]
    hi_cols = [(c, l) for c, l in level_cols if l > 0.5]
    hi_lookup = {round(l, 2): c for c, l in hi_cols}

    for lo_col, lo_level in lo_cols:
        hi_level = round(1 - lo_level, 2)
        hi_col = hi_lookup.get(hi_level)
        if hi_col is not None:
            alpha = round(2 * lo_level, 2)
            intervals.append((alpha, lo_col, hi_col))

    # Median column
    med_col = None
    for c, l in level_cols:
        if abs(l - 0.5) < 1e-9:
            med_col = c
            break

    K = len(intervals)
    norm = K + 0.5

    total = 0.0
    n = len(actual)

    # Median absolute deviation component
    if med_col is not None:
        med = group[med_col].values
        total += 0.5 * np.sum(np.abs(actual - med))

    # Interval score components
    for alpha, lo_col, hi_col in intervals:
        lo = group[lo_col].values
        hi = group[hi_col].values
        width = hi - lo
        penalty_lo = (2 / alpha) * np.maximum(lo - actual, 0)
        penalty_hi = (2 / alpha) * np.maximum(actual - hi, 0)
        total += (alpha / 2) * np.sum(width + penalty_lo + penalty_hi)

    return total / (n * norm)


# ---------------------------------------------------------------------------
# Baseline WIS scales (for rWIS denominator)
# ---------------------------------------------------------------------------

_DEFAULT_COMP_DIR = str(Path(__file__).parent.parent / "data" / "competition")

# Horizon mapping: competition {0,1,2,3} → our horizon_step {1,2,3,4}
_COMP_HORIZON_TO_STEP = {0: 1, 1: 2, 2: 3, 3: 4}


@functools.lru_cache(maxsize=1)
def _load_competition_baseline(comp_dir: str | None = None) -> pd.DataFrame:
    """Read and cache all FluSight-baseline competition CSVs."""
    if comp_dir is None:
        comp_dir = _DEFAULT_COMP_DIR
    files = sorted(glob.glob(str(Path(comp_dir) / "*FluSight-baseline*.csv")))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df = df[
            (df["target"] == "wk inc flu hosp")
            & (df["output_type"] == "quantile")
            & (df["horizon"].isin([0, 1, 2, 3]))
        ]
        if len(df) > 0:
            dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    combined = pd.concat(dfs, ignore_index=True)
    combined["reference_date"] = pd.to_datetime(combined["reference_date"])
    combined["target_end_date"] = pd.to_datetime(combined["target_end_date"])
    combined["output_type_id"] = combined["output_type_id"].astype(float)
    combined["value"] = pd.to_numeric(combined["value"], errors="coerce")
    combined["location"] = combined["location"].astype(str).str.zfill(2)
    # Fix "US" being zero-padded to "US"
    combined.loc[combined["location"].str.startswith("U"), "location"] = "US"
    return combined


def competition_baseline_wis_scale(
    target: pd.Series,
    location: str,
    horizons: list[int] | None = None,
    wis_transform: str | None = None,
    comp_dir: str | None = None,
) -> dict[int, float]:
    """
    Per-horizon WIS of the official FluSight baseline from competition CSVs.

    Reads quantile forecasts from the FluSight-baseline submission files,
    scores each (reference_date, horizon) against the gold-standard target,
    and returns the mean WIS per horizon.

    Parameters
    ----------
    target : pd.Series
        Finalized gold-standard series indexed by Saturday datetime.
    location : str
        FIPS code (e.g., "01", "US").
    horizons : list[int] or None
        Our horizon steps (default [1, 2, 3, 4]).
    wis_transform : str or None
        "log" applies ln(x+1) before WIS scoring.
    comp_dir : str or None
        Override path to competition CSV directory.

    Returns
    -------
    dict[int, float]
        Mapping from horizon_step to mean WIS across all scorable origins.
    """
    if horizons is None:
        horizons = [1, 2, 3, 4]

    baseline_df = _load_competition_baseline(comp_dir)
    if baseline_df.empty:
        return {h: 1.0 for h in horizons}

    loc_df = baseline_df[baseline_df["location"] == location]
    if loc_df.empty:
        return {h: 1.0 for h in horizons}

    # Precompute interval pairing from quantile levels
    levels_sorted = sorted(QUANTILE_LEVELS_23)
    lo_levels = [q for q in levels_sorted if q < 0.5]
    hi_lookup = {round(q, 2): q for q in levels_sorted if q > 0.5}
    intervals = []
    for lo_q in lo_levels:
        hi_q = hi_lookup.get(round(1 - lo_q, 2))
        if hi_q is not None:
            alpha = round(2 * lo_q, 2)
            intervals.append((alpha, lo_q, hi_q))
    K = len(intervals)
    norm_factor = K + 0.5

    horizon_wis_sums: dict[int, float] = {h: 0.0 for h in horizons}
    horizon_counts: dict[int, int] = {h: 0 for h in horizons}

    for (ref_date, h_comp), grp in loc_df.groupby(["reference_date", "horizon"]):
        h_step = _COMP_HORIZON_TO_STEP[int(h_comp)]
        if h_step not in horizon_wis_sums:
            continue

        target_date = grp["target_end_date"].iloc[0]
        if target_date not in target.index:
            continue

        actual = target.loc[target_date]
        if pd.isna(actual):
            continue

        q_dict = dict(zip(grp["output_type_id"], grp["value"]))

        # Apply transform
        if wis_transform == "log":
            score_actual = np.log1p(max(actual, 0))
            score_q = {k: np.log1p(max(v, 0)) for k, v in q_dict.items()}
        else:
            score_actual = actual
            score_q = q_dict

        # WIS: median AE + interval scores
        step_score = 0.0
        med_val = score_q.get(0.5)
        if med_val is not None:
            step_score += 0.5 * abs(score_actual - med_val)
        for alpha, lo_q, hi_q in intervals:
            lo_val = score_q.get(lo_q)
            hi_val = score_q.get(hi_q)
            if lo_val is None or hi_val is None:
                continue
            width = hi_val - lo_val
            penalty_lo = (2 / alpha) * max(lo_val - score_actual, 0)
            penalty_hi = (2 / alpha) * max(score_actual - hi_val, 0)
            step_score += (alpha / 2) * (width + penalty_lo + penalty_hi)

        horizon_wis_sums[h_step] += step_score / norm_factor
        horizon_counts[h_step] += 1

    return {
        h: (horizon_wis_sums[h] / horizon_counts[h] if horizon_counts[h] > 0 else 1.0)
        for h in horizons
    }


def flusight_baseline_wis_scale(
    series: pd.Series,
    horizons: list[int] | None = None,
    quantile_levels: list[float] | None = None,
    nsim: int = 100_000,
    symmetrize: bool = True,
    nonneg: bool = True,
    seed: int = 42,
    wis_transform: str | None = None,
) -> dict[int, float]:
    """
    Per-horizon WIS of the CDC FluSight flatline baseline (for rWIS denominator).

    Implements the same algorithm used by the official CDC FluSight baseline.

    Parameters
    ----------
    series : pd.Series
        Full historical series (NaN-dropped internally).
    horizons : list[int] or None
        Forecast horizons to compute (default [1, 2, 3, 4]).
    quantile_levels : list[float] or None
        Quantile levels for the WIS computation.  Defaults to QUANTILE_LEVELS_23.
    nsim : int
        Number of deterministic quantile samples (default 100,000).
    symmetrize : bool
        Mirror residuals around zero (default True, matching CDC config).
    nonneg : bool
        Clamp samples at zero (default True, matching CDC config).
    seed : int
        Random seed for the per-horizon shuffle step.
    wis_transform : str or None
        Transform applied before WIS scoring.  "log" applies ln(x + 1).

    Returns
    -------
    dict[int, float]
        Mapping from horizon step to mean WIS of the flatline baseline.
    """
    if horizons is None:
        horizons = [1, 2, 3, 4]
    if quantile_levels is None:
        quantile_levels = QUANTILE_LEVELS_23

    values = series.dropna().values
    if len(values) < 3:
        return {h: 1.0 for h in horizons}

    # Step 1: flatline residuals (first differences)
    residuals = np.diff(values)

    # Step 2: symmetrize
    if symmetrize:
        residuals = np.concatenate([residuals, -residuals])

    # Step 3: deterministic quantile samples from empirical CDF
    probs = np.linspace(0, 1, nsim)
    samp = np.quantile(residuals, probs, method="linear")

    # Pair quantile levels into central intervals for WIS scoring
    levels_sorted = sorted(quantile_levels)
    lo_levels = [q for q in levels_sorted if q < 0.5]
    hi_lookup = {round(q, 2): q for q in levels_sorted if q > 0.5}
    intervals = []
    for lo_q in lo_levels:
        hi_q = hi_lookup.get(round(1 - lo_q, 2))
        if hi_q is not None:
            alpha = round(2 * lo_q, 2)
            intervals.append((alpha, lo_q, hi_q))
    has_median = any(abs(q - 0.5) < 1e-9 for q in levels_sorted)
    K = len(intervals)
    norm_factor = K + 0.5

    max_h = max(horizons)
    rng = np.random.RandomState(seed)

    # Accumulate WIS per horizon across all scorable origins
    horizon_wis_sums = {h: 0.0 for h in horizons}
    horizon_counts = {h: 0 for h in horizons}

    min_origin = 2
    for origin in range(min_origin, len(values) - max_h):
        point_pred = values[origin - 1]

        step_samp = samp.copy()
        raw = step_samp + point_pred
        if nonneg:
            raw = np.maximum(0, raw)

        for h in range(1, max_h + 1):
            if h > 1:
                rng.shuffle(step_samp)
                raw = raw + step_samp
                if symmetrize:
                    raw = raw - (np.median(raw) - point_pred)
                if nonneg:
                    raw = np.maximum(0, raw)

            if h not in horizon_wis_sums:
                continue

            actual = values[origin - 1 + h]
            q_forecasts = np.quantile(raw, levels_sorted, method="linear")
            q_dict = dict(zip(levels_sorted, q_forecasts))

            if wis_transform == "log":
                score_actual = np.log1p(actual)
                score_q = {k: np.log1p(v) for k, v in q_dict.items()}
            else:
                score_actual = actual
                score_q = q_dict

            step_score = 0.0
            if has_median:
                score_med = score_q.get(0.5, np.log1p(point_pred) if wis_transform == "log" else point_pred)
                step_score += 0.5 * abs(score_actual - score_med)
            for alpha, lo_q, hi_q in intervals:
                lo_val = score_q[lo_q]
                hi_val = score_q[hi_q]
                width = hi_val - lo_val
                penalty_lo = (2 / alpha) * max(lo_val - score_actual, 0)
                penalty_hi = (2 / alpha) * max(score_actual - hi_val, 0)
                step_score += (alpha / 2) * (width + penalty_lo + penalty_hi)

            horizon_wis_sums[h] += step_score / norm_factor
            horizon_counts[h] += 1

    result = {}
    for h in horizons:
        if horizon_counts[h] > 0:
            result[h] = horizon_wis_sums[h] / horizon_counts[h]
        else:
            result[h] = 1.0

    return result


def vintaged_baseline_wis_scale(
    vintages: dict[pd.Timestamp, pd.Series],
    target: pd.Series,
    horizons: list[int] | None = None,
    quantile_levels: list[float] | None = None,
    nsim: int = 100_000,
    symmetrize: bool = True,
    nonneg: bool = True,
    seed: int = 42,
    wis_transform: str | None = None,
) -> dict[int, float]:
    """
    Per-horizon WIS of the FluSight flatline baseline on vintaged data.

    Competition-matching variant of flusight_baseline_wis_scale.  Instead
    of deriving residuals and point predictions from a single gold-standard
    series, this function uses the preliminary vintaged series available at
    each forecast origin.  Predictions are scored against the finalized
    target series, the gold-standard.

    Parameters
    ----------
    vintages : dict[pd.Timestamp, pd.Series]
        Mapping from origin date to the historical series available at that
        point in time.
    target : pd.Series
        Finalized gold-standard series indexed by datetime.
    horizons : list[int] or None
        Forecast horizons to compute (default [1, 2, 3, 4]).
    quantile_levels : list[float] or None
        Quantile levels for the WIS computation.  Defaults to QUANTILE_LEVELS_23.
    nsim : int
        Number of deterministic quantile samples (default 100,000).
    symmetrize : bool
        Mirror residuals around zero (default True, matching CDC config).
    nonneg : bool
        Clamp samples at zero (default True, matching CDC config).
    seed : int
        Random seed for the per-horizon shuffle step.
    wis_transform : str or None
        Transform applied before WIS scoring.  "log" applies ln(x + 1).

    Returns
    -------
    dict[int, float]
        Mapping from horizon step to mean WIS of the flatline baseline.
    """
    if horizons is None:
        horizons = [1, 2, 3, 4]
    if quantile_levels is None:
        quantile_levels = QUANTILE_LEVELS_23

    # Pair quantile levels into central intervals for WIS scoring
    levels_sorted = sorted(quantile_levels)
    lo_levels = [q for q in levels_sorted if q < 0.5]
    hi_lookup = {round(q, 2): q for q in levels_sorted if q > 0.5}
    intervals = []
    for lo_q in lo_levels:
        hi_q = hi_lookup.get(round(1 - lo_q, 2))
        if hi_q is not None:
            alpha = round(2 * lo_q, 2)
            intervals.append((alpha, lo_q, hi_q))
    has_median = any(abs(q - 0.5) < 1e-9 for q in levels_sorted)
    K = len(intervals)
    norm_factor = K + 0.5

    max_h = max(horizons)

    horizon_wis_sums = {h: 0.0 for h in horizons}
    horizon_counts = {h: 0 for h in horizons}

    for as_of in sorted(vintages.keys()):
        series = vintages[as_of]
        values = series.dropna().values
        if len(values) < 3:
            continue

        # Residuals and samples from *this vintage's* data
        residuals = np.diff(values)
        if symmetrize:
            residuals = np.concatenate([residuals, -residuals])

        probs = np.linspace(0, 1, nsim)
        samp = np.quantile(residuals, probs, method="linear")

        # Flatline point = last value in this vintage
        origin_date = series.index[-1]
        point_pred = values[-1]

        rng = np.random.RandomState(seed)
        step_samp = samp.copy()
        raw = step_samp + point_pred
        if nonneg:
            raw = np.maximum(0, raw)

        for h in range(1, max_h + 1):
            if h > 1:
                rng.shuffle(step_samp)
                raw = raw + step_samp
                if symmetrize:
                    raw = raw - (np.median(raw) - point_pred)
                if nonneg:
                    raw = np.maximum(0, raw)

            if h not in horizon_wis_sums:
                continue

            target_date = origin_date + pd.Timedelta(weeks=h)
            if target_date not in target.index:
                continue

            actual = target.loc[target_date]
            q_forecasts = np.quantile(raw, levels_sorted, method="linear")
            q_dict = dict(zip(levels_sorted, q_forecasts))

            if wis_transform == "log":
                score_actual = np.log1p(max(actual, 0))
                score_q = {k: np.log1p(max(v, 0)) for k, v in q_dict.items()}
            else:
                score_actual = actual
                score_q = q_dict

            step_score = 0.0
            if has_median:
                score_med = score_q.get(
                    0.5,
                    np.log1p(max(point_pred, 0)) if wis_transform == "log" else point_pred,
                )
                step_score += 0.5 * abs(score_actual - score_med)
            for alpha, lo_q, hi_q in intervals:
                lo_val = score_q[lo_q]
                hi_val = score_q[hi_q]
                width = hi_val - lo_val
                penalty_lo = (2 / alpha) * max(lo_val - score_actual, 0)
                penalty_hi = (2 / alpha) * max(score_actual - hi_val, 0)
                step_score += (alpha / 2) * (width + penalty_lo + penalty_hi)

            horizon_wis_sums[h] += step_score / norm_factor
            horizon_counts[h] += 1

    result = {}
    for h in horizons:
        if horizon_counts[h] > 0:
            result[h] = horizon_wis_sums[h] / horizon_counts[h]
        else:
            result[h] = 1.0

    return result
