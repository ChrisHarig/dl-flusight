"""
Model adapters for time-series forecasting.

Each function exposes the full input/output surface of its underlying model.
All parameters are optional with None defaults — pass only what you need.
All outputs are returned in a dict with every artifact the model produces.

Models: chronos, tabpfn, timesfm, moirai2, moirai_moe.
"""

import signal
import sys
import time

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Ping helpers — shared across per-model ping functions
# ---------------------------------------------------------------------------

class _PingTimeout(Exception):
    pass


def _ping_timeout_handler(signum, frame):
    raise _PingTimeout("timed out")


def _ping_series(n: int = 30) -> pd.Series:
    """Tiny weekly series for ping tests."""
    dates = pd.date_range("2024-01-07", periods=n, freq="W")
    rng = np.random.default_rng(0)
    values = 100 + 10 * np.sin(2 * np.pi * np.arange(n) / 52) + rng.normal(0, 2, n)
    return pd.Series(values, index=dates, name="ping_test")


_PING_HORIZON = 2


def _future_index(series: pd.Series, horizon: int) -> pd.DatetimeIndex:
    """Infer frequency from series and generate future date index."""
    freq = pd.infer_freq(series.index)
    if freq is None:
        freq = "W"
    return pd.date_range(start=series.index[-1], periods=horizon + 1, freq=freq)[1:]


# ---------------------------------------------------------------------------
# Chronos-2 (Amazon)
# ---------------------------------------------------------------------------

def forecast_chronos(
    series: pd.Series,
    horizon: int,
    model_name: str = "amazon/chronos-2",
    device: str = "cpu",
    torch_dtype: str = "float32",
    past_covariates: dict[str, np.ndarray] | None = None,
    future_covariates: dict[str, np.ndarray] | None = None,
    batch_size: int = 256,
    context_length: int | None = None,
    cross_learning: bool = False,
    quantile_levels: list[float] | None = None,
) -> dict:
    """
    Forecast using Amazon Chronos-2.

    Parameters
    ----------
    series : pd.Series
        Historical values indexed by datetime.
    horizon : int
        Number of steps to forecast.
    model_name : str
        HuggingFace model ID. Default is Chronos-2 (120M).
    device : str
        "cpu" or "cuda".
    torch_dtype : str
        "float32" or "bfloat16".
    past_covariates : dict or None
        Mapping of {name: np.ndarray} for past-only covariates.
    future_covariates : dict or None
        Mapping of {name: np.ndarray} for known future covariates.
    batch_size : int
        Batch size for inference.
    context_length : int or None
        Override max context window. None uses model default.
    cross_learning : bool
        Enable cross-learning across batch items.
    quantile_levels : list of float or None
        Custom quantile levels for predict_quantiles(). Default [0.1..0.9].

    Returns
    -------
    dict
        model, elapsed, index, predictions_df, quantiles, mean, quantile_levels.
    """
    import torch
    from chronos import BaseChronosPipeline

    t0 = time.perf_counter()

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16}
    pipeline = BaseChronosPipeline.from_pretrained(
        model_name,
        device_map=device,
        torch_dtype=dtype_map.get(torch_dtype, torch.float32),
    )

    if quantile_levels is None:
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    # Build context DataFrame for predict_df
    context_df = pd.DataFrame({
        "id": "series_0",
        "timestamp": series.index,
        "target": series.values,
    })
    if past_covariates is not None:
        for k, v in past_covariates.items():
            context_df[k] = v

    # Build future covariates DataFrame if provided
    future_df = None
    if future_covariates is not None:
        future_dates = _future_index(series, horizon)
        future_df = pd.DataFrame({
            "id": "series_0",
            "timestamp": future_dates,
        })
        for k, v in future_covariates.items():
            future_df[k] = v

    predict_kwargs = {
        "prediction_length": horizon,
        "quantile_levels": quantile_levels,
        "id_column": "id",
        "timestamp_column": "timestamp",
        "target": "target",
    }
    if future_df is not None:
        predict_kwargs["future_df"] = future_df
    if context_length is not None:
        predict_kwargs["context_length"] = context_length

    pred_df = pipeline.predict_df(context_df, **predict_kwargs)

    # Drop id level if present
    if isinstance(pred_df.index, pd.MultiIndex) and "id" in pred_df.index.names:
        pred_df = pred_df.droplevel("id")

    # Extract quantiles array
    quantile_cols = []
    for c in pred_df.columns:
        if isinstance(c, float):
            quantile_cols.append(c)
        elif isinstance(c, str):
            try:
                float(c)
                quantile_cols.append(c)
            except ValueError:
                pass
    quantile_cols = sorted(quantile_cols, key=float)
    quantiles_np = pred_df[quantile_cols].values[:horizon] if quantile_cols else np.empty((horizon, 0))

    # Extract mean
    if "predictions" in pred_df.columns:
        mean_np = pred_df["predictions"].values[:horizon]
    elif "mean" in pred_df.columns:
        mean_np = pred_df["mean"].values[:horizon]
    else:
        mid = "0.5" if "0.5" in pred_df.columns else 0.5
        if mid in pred_df.columns:
            mean_np = pred_df[mid].values[:horizon]
        else:
            mean_np = quantiles_np.mean(axis=1) if quantiles_np.shape[1] > 0 else np.zeros(horizon)

    elapsed = time.perf_counter() - t0

    return {
        "model": f"chronos ({model_name.split('/')[-1]})",
        "elapsed": elapsed,
        "index": _future_index(series, horizon),
        "predictions_df": pred_df,
        "quantiles": quantiles_np,
        "mean": mean_np,
        "quantile_levels": quantile_levels,
    }


def ping_chronos(timeout: int = 120) -> dict:
    """Test Chronos reachability: HuggingFace model load + inference."""
    old_handler = signal.signal(signal.SIGALRM, _ping_timeout_handler)
    signal.alarm(timeout)
    t0 = time.perf_counter()
    try:
        import torch
        from chronos import BaseChronosPipeline

        series = _ping_series()

        t_load = time.perf_counter()
        pipeline = BaseChronosPipeline.from_pretrained(
            "amazon/chronos-2",
            device_map="cpu",
            torch_dtype=torch.float32,
        )
        load_elapsed = time.perf_counter() - t_load

        t_infer = time.perf_counter()
        context_df = pd.DataFrame({
            "id": "s0", "timestamp": series.index, "target": series.values,
        })
        pipeline.predict_df(
            context_df,
            prediction_length=_PING_HORIZON,
            quantile_levels=[0.5],
            id_column="id",
            timestamp_column="timestamp",
            target="target",
        )
        infer_elapsed = time.perf_counter() - t_infer

        signal.alarm(0)
        return {
            "model": "chronos",
            "status": "ok",
            "elapsed": time.perf_counter() - t0,
            "load_time": load_elapsed,
            "infer_time": infer_elapsed,
        }
    except _PingTimeout:
        signal.alarm(0)
        return {
            "model": "chronos",
            "status": "timeout",
            "elapsed": time.perf_counter() - t0,
            "error": f"exceeded {timeout}s timeout",
        }
    except Exception as e:
        signal.alarm(0)
        return {
            "model": "chronos",
            "status": "error",
            "elapsed": time.perf_counter() - t0,
            "error": str(e),
        }
    finally:
        signal.signal(signal.SIGALRM, old_handler)


# ---------------------------------------------------------------------------
# TabPFN-TS (Prior Labs)
# ---------------------------------------------------------------------------

def forecast_tabpfn(
    series: pd.Series,
    horizon: int,
    api_key: str | None = None,
    mode: str = "client",
    output_selection: str = "median",
    features: list | None = None,
    covariates: pd.DataFrame | None = None,
    quantile_levels: list[float] | None = None,
) -> dict:
    """
    Forecast using TabPFN-TS.

    Parameters
    ----------
    series : pd.Series
        Historical values indexed by datetime.
    horizon : int
        Number of steps to forecast.
    api_key : str or None
        TabPFN API key. If None, imports from config.
    mode : str
        "client" (cloud API, free) or "local" (GPU required).
    output_selection : str
        "median" or "mean" for the point forecast.
    features : list or None
        List of feature generators.
    covariates : pd.DataFrame or None
        Covariate data indexed by datetime.
    quantile_levels : list of float or None
        Quantile levels for probabilistic output. Default [0.1..0.9].

    Returns
    -------
    dict
        model, elapsed, index, predictions_df, point_forecast, quantiles,
        quantile_levels.
    """
    import tabpfn_client
    from tabpfn_time_series import (
        TimeSeriesDataFrame,
        FeatureTransformer,
        TabPFNTimeSeriesPredictor,
        TabPFNMode,
    )
    from tabpfn_time_series.data_preparation import generate_test_X
    from tabpfn_time_series.features import (
        RunningIndexFeature,
        CalendarFeature,
        AutoSeasonalFeature,
    )

    if api_key is None:
        from config import TABPFN_API_KEY
        api_key = TABPFN_API_KEY

    if quantile_levels is None:
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    if features is None:
        features = [RunningIndexFeature(), CalendarFeature(), AutoSeasonalFeature()]

    t0 = time.perf_counter()

    tabpfn_client.set_access_token(api_key)

    # Build TimeSeriesDataFrame
    data = {
        "timestamp": series.index,
        "target": series.values,
        "item_id": "series_0",
    }

    # Add covariates if provided — historical portion
    if covariates is not None:
        hist_covariates = covariates.iloc[:len(series)]
        for col in hist_covariates.columns:
            data[col] = hist_covariates[col].values

    df = pd.DataFrame(data).set_index(["item_id", "timestamp"])
    tsdf = TimeSeriesDataFrame(df)

    tabpfn_mode = TabPFNMode.CLIENT if mode == "client" else TabPFNMode.LOCAL
    test = generate_test_X(tsdf, horizon)

    # Add future covariate values to test if provided
    if covariates is not None:
        future_covariates = covariates.iloc[len(series):len(series) + horizon]
        for col in future_covariates.columns:
            test[col] = future_covariates[col].values

    train, test = FeatureTransformer(features).transform(tsdf, test)

    predictor = TabPFNTimeSeriesPredictor(
        tabpfn_mode=tabpfn_mode,
        tabpfn_output_selection=output_selection,
    )
    preds = predictor.predict(train, test, quantiles=quantile_levels)

    elapsed = time.perf_counter() - t0

    # Extract structured outputs
    preds_flat = preds.droplevel("item_id") if "item_id" in preds.index.names else preds
    point_forecast = preds_flat["target"].values[:horizon]

    quantiles_dict = {}
    for q in quantile_levels:
        if q in preds_flat.columns:
            quantiles_dict[q] = preds_flat[q].values[:horizon]

    return {
        "model": "tabpfn-ts",
        "elapsed": elapsed,
        "index": _future_index(series, horizon),
        "predictions_df": preds_flat,
        "point_forecast": np.asarray(point_forecast),
        "quantiles": quantiles_dict,
        "quantile_levels": quantile_levels,
    }


def ping_tabpfn(timeout: int = 120) -> dict:
    """Test TabPFN reachability: API key auth + cloud API round-trip."""
    old_handler = signal.signal(signal.SIGALRM, _ping_timeout_handler)
    signal.alarm(timeout)
    t0 = time.perf_counter()
    try:
        import tabpfn_client
        from tabpfn_time_series import (
            TimeSeriesDataFrame,
            FeatureTransformer,
            TabPFNTimeSeriesPredictor,
            TabPFNMode,
        )
        from tabpfn_time_series.data_preparation import generate_test_X
        from tabpfn_time_series.features import RunningIndexFeature
        from config import TABPFN_API_KEY

        series = _ping_series()

        t_load = time.perf_counter()
        tabpfn_client.set_access_token(TABPFN_API_KEY)
        load_elapsed = time.perf_counter() - t_load

        t_infer = time.perf_counter()
        df = pd.DataFrame({
            "timestamp": series.index,
            "target": series.values,
            "item_id": "s0",
        }).set_index(["item_id", "timestamp"])
        tsdf = TimeSeriesDataFrame(df)

        test = generate_test_X(tsdf, _PING_HORIZON)
        train, test = FeatureTransformer([RunningIndexFeature()]).transform(tsdf, test)

        predictor = TabPFNTimeSeriesPredictor(tabpfn_mode=TabPFNMode.CLIENT)
        predictor.predict(train, test)
        infer_elapsed = time.perf_counter() - t_infer

        signal.alarm(0)
        return {
            "model": "tabpfn",
            "status": "ok",
            "elapsed": time.perf_counter() - t0,
            "load_time": load_elapsed,
            "infer_time": infer_elapsed,
        }
    except _PingTimeout:
        signal.alarm(0)
        return {
            "model": "tabpfn",
            "status": "timeout",
            "elapsed": time.perf_counter() - t0,
            "error": f"exceeded {timeout}s timeout",
        }
    except Exception as e:
        signal.alarm(0)
        return {
            "model": "tabpfn",
            "status": "error",
            "elapsed": time.perf_counter() - t0,
            "error": str(e),
        }
    finally:
        signal.signal(signal.SIGALRM, old_handler)


# ---------------------------------------------------------------------------
# TimesFM v2.5 (Google) — quantile forecasting, frequency-aware
# ---------------------------------------------------------------------------

def forecast_timesfm(
    series: pd.Series,
    horizon: int,
    max_context: int = 192,
    freq: int | None = None,
    window_size: int | None = None,
    truncate_negative: bool = False,
    quantile_levels: list[float] | None = None,
) -> dict:
    """
    Forecast using Google TimesFM v2.5.

    Parameters
    ----------
    series : pd.Series
        Historical values indexed by datetime.
    horizon : int
        Number of steps to forecast.
    max_context : int
        Maximum context window length (up to 512).
    freq : int or None
        Frequency hint: 0=high (daily/weekly), 1=medium (monthly),
        2=low (quarterly/yearly). None defaults to 0.
    window_size : int or None
        If set, applies moving-average trend/residual decomposition.
    truncate_negative : bool
        Clip negative forecasts to 0 if all inputs are non-negative.
    quantile_levels : list of float or None
        Quantile levels for probabilistic output. Default [0.1..0.9].
        Levels outside the native range [0.1, 0.9] are linearly
        extrapolated from the nearest native quantiles.

    Returns
    -------
    dict
        model, elapsed, index, point_forecast, quantiles, quantile_levels.
    """
    from timesfm import TimesFM_2p5_200M_torch, ForecastConfig

    t0 = time.perf_counter()

    if quantile_levels is None:
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    tfm = TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch"
    )
    config_kwargs = {
        "max_context": max_context,
        "max_horizon": horizon,
    }
    if truncate_negative:
        config_kwargs["infer_is_positive"] = True
    tfm.compile(ForecastConfig(**config_kwargs))

    point_forecast, quantile_forecast = tfm.forecast(
        horizon=horizon,
        inputs=[series.values.astype(np.float32)],
    )

    mean_preds = point_forecast[0]
    full_preds = quantile_forecast[0]

    native_levels = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    native_quantiles = full_preds[:, 1:]

    quantiles_dict = {}
    for q in quantile_levels:
        interp_vals = np.array([
            np.interp(q, native_levels, native_quantiles[h])
            for h in range(len(mean_preds))
        ])
        quantiles_dict[q] = interp_vals

    point = quantiles_dict.get(0.5, mean_preds)

    elapsed = time.perf_counter() - t0

    return {
        "model": "timesfm",
        "elapsed": elapsed,
        "index": _future_index(series, horizon),
        "point_forecast": np.asarray(point),
        "quantiles": quantiles_dict,
        "quantile_levels": quantile_levels,
    }


def ping_timesfm(timeout: int = 120) -> dict:
    """Test TimesFM reachability: HuggingFace model load + compile + inference."""
    old_handler = signal.signal(signal.SIGALRM, _ping_timeout_handler)
    signal.alarm(timeout)
    t0 = time.perf_counter()
    try:
        from timesfm import TimesFM_2p5_200M_torch, ForecastConfig

        series = _ping_series()

        t_load = time.perf_counter()
        tfm = TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        tfm.compile(ForecastConfig(max_context=30, max_horizon=_PING_HORIZON))
        load_elapsed = time.perf_counter() - t_load

        t_infer = time.perf_counter()
        tfm.forecast(
            horizon=_PING_HORIZON,
            inputs=[series.values.astype(np.float32)],
        )
        infer_elapsed = time.perf_counter() - t_infer

        signal.alarm(0)
        return {
            "model": "timesfm",
            "status": "ok",
            "elapsed": time.perf_counter() - t0,
            "load_time": load_elapsed,
            "infer_time": infer_elapsed,
        }
    except _PingTimeout:
        signal.alarm(0)
        return {
            "model": "timesfm",
            "status": "timeout",
            "elapsed": time.perf_counter() - t0,
            "error": f"exceeded {timeout}s timeout",
        }
    except Exception as e:
        signal.alarm(0)
        return {
            "model": "timesfm",
            "status": "error",
            "elapsed": time.perf_counter() - t0,
            "error": str(e),
        }
    finally:
        signal.signal(signal.SIGALRM, old_handler)


# ---------------------------------------------------------------------------
# Moirai (Salesforce) — Moirai 2.0 and Moirai-MoE
# ---------------------------------------------------------------------------

def _ensure_mps_fallback():
    """Set MPS fallback env var on macOS (needed for Moirai sampling ops)."""
    import os
    import platform
    if platform.system() == "Darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def forecast_moirai2(
    series: pd.Series,
    horizon: int,
    model_name: str = "Salesforce/moirai-2.0-R-small",
    quantile_levels: list[float] | None = None,
) -> dict:
    """
    Forecast using Salesforce Moirai 2.0.

    Moirai 2.0 outputs quantiles directly (not samples). The model's
    built-in quantile levels are [0.1..0.9]; requested levels are
    interpolated from these.

    Parameters
    ----------
    series : pd.Series
        Historical values indexed by datetime.
    horizon : int
        Number of steps to forecast.
    model_name : str
        HuggingFace model ID.
    quantile_levels : list of float or None
        Quantile levels for probabilistic output. Default [0.1..0.9].

    Returns
    -------
    dict
        model, elapsed, index, point_forecast, quantiles, quantile_levels.
    """
    _ensure_mps_fallback()
    from gluonts.dataset.pandas import PandasDataset
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

    t0 = time.perf_counter()

    if quantile_levels is None:
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    module = Moirai2Module.from_pretrained(model_name)
    model = Moirai2Forecast(
        module=module,
        prediction_length=horizon,
        context_length=len(series),
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    )
    predictor = model.create_predictor(batch_size=1)

    ts = pd.Series(
        series.values.astype(np.float64),
        index=series.index,
        name="target",
    )
    ds = PandasDataset(pd.DataFrame({"target": ts}), target="target", freq="W")

    forecasts = list(predictor.predict(ds))
    fc = forecasts[0]

    quantiles_dict = {}
    for q in quantile_levels:
        quantiles_dict[q] = fc.quantile(q)

    point = quantiles_dict.get(0.5, fc.median)

    elapsed = time.perf_counter() - t0

    return {
        "model": "moirai2",
        "elapsed": elapsed,
        "index": _future_index(series, horizon),
        "point_forecast": np.asarray(point),
        "quantiles": quantiles_dict,
        "quantile_levels": quantile_levels,
    }


def _forecast_moirai_base(
    series: pd.Series,
    horizon: int,
    model_cls,
    module_cls,
    model_name: str,
    model_label: str,
    num_samples: int = 2000,
    quantile_levels: list[float] | None = None,
    **extra_model_kwargs,
) -> dict:
    """Shared logic for sample-based Moirai forecasting (Moirai-MoE)."""
    _ensure_mps_fallback()
    from gluonts.dataset.pandas import PandasDataset

    t0 = time.perf_counter()

    if quantile_levels is None:
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    module = module_cls.from_pretrained(model_name)
    model = model_cls(
        module=module,
        prediction_length=horizon,
        context_length=len(series),
        num_samples=num_samples,
        **extra_model_kwargs,
    )
    predictor = model.create_predictor(batch_size=1)

    ts = pd.Series(
        series.values.astype(np.float64),
        index=series.index,
        name="target",
    )
    ds = PandasDataset(pd.DataFrame({"target": ts}), target="target", freq="W")

    forecasts = list(predictor.predict(ds))
    fc = forecasts[0]

    samples = fc.samples

    quantiles_dict = {}
    for q in quantile_levels:
        quantiles_dict[q] = np.quantile(samples, q, axis=0)

    point = quantiles_dict.get(0.5, np.median(samples, axis=0))

    elapsed = time.perf_counter() - t0

    return {
        "model": model_label,
        "elapsed": elapsed,
        "index": _future_index(series, horizon),
        "point_forecast": np.asarray(point),
        "quantiles": quantiles_dict,
        "quantile_levels": quantile_levels,
    }


def forecast_moirai_moe(
    series: pd.Series,
    horizon: int,
    model_name: str = "Salesforce/moirai-moe-1.0-R-small",
    num_samples: int = 2000,
    quantile_levels: list[float] | None = None,
) -> dict:
    """
    Forecast using Salesforce Moirai-MoE (Mixture of Experts).

    Parameters
    ----------
    series : pd.Series
        Historical values indexed by datetime.
    horizon : int
        Number of steps to forecast.
    model_name : str
        HuggingFace model ID.
    num_samples : int
        Number of samples to draw for quantile estimation (default 2000).
    quantile_levels : list of float or None
        Quantile levels for probabilistic output. Default [0.1..0.9].

    Returns
    -------
    dict
        model, elapsed, index, point_forecast, quantiles, quantile_levels.
    """
    from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
    return _forecast_moirai_base(
        series, horizon,
        model_cls=MoiraiMoEForecast,
        module_cls=MoiraiMoEModule,
        model_name=model_name,
        model_label="moirai_moe",
        num_samples=num_samples,
        quantile_levels=quantile_levels,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
        patch_size=16,
    )


def _ping_moirai(model_label, module_cls, model_cls, model_name, timeout, **extra_kwargs):
    """Shared ping logic for Moirai models."""
    _ensure_mps_fallback()
    old_handler = signal.signal(signal.SIGALRM, _ping_timeout_handler)
    signal.alarm(timeout)
    t0 = time.perf_counter()
    try:
        from gluonts.dataset.pandas import PandasDataset

        series = _ping_series()

        t_load = time.perf_counter()
        module = module_cls.from_pretrained(model_name)
        model = model_cls(
            module=module,
            prediction_length=_PING_HORIZON,
            context_length=len(series),
            num_samples=10,
            **extra_kwargs,
        )
        predictor = model.create_predictor(batch_size=1)
        load_elapsed = time.perf_counter() - t_load

        t_infer = time.perf_counter()
        ts = pd.Series(
            series.values.astype(np.float64),
            index=series.index,
            name="target",
        )
        ds = PandasDataset(pd.DataFrame({"target": ts}), target="target", freq="W")
        list(predictor.predict(ds))
        infer_elapsed = time.perf_counter() - t_infer

        signal.alarm(0)
        return {
            "model": model_label,
            "status": "ok",
            "elapsed": time.perf_counter() - t0,
            "load_time": load_elapsed,
            "infer_time": infer_elapsed,
        }
    except _PingTimeout:
        signal.alarm(0)
        return {
            "model": model_label,
            "status": "timeout",
            "elapsed": time.perf_counter() - t0,
            "error": f"exceeded {timeout}s timeout",
        }
    except Exception as e:
        signal.alarm(0)
        return {
            "model": model_label,
            "status": "error",
            "elapsed": time.perf_counter() - t0,
            "error": str(e),
        }
    finally:
        signal.signal(signal.SIGALRM, old_handler)


def ping_moirai2(timeout: int = 120) -> dict:
    """Test Moirai 2.0 reachability: model load + inference."""
    _ensure_mps_fallback()
    old_handler = signal.signal(signal.SIGALRM, _ping_timeout_handler)
    signal.alarm(timeout)
    t0 = time.perf_counter()
    try:
        from gluonts.dataset.pandas import PandasDataset
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

        series = _ping_series()

        t_load = time.perf_counter()
        module = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
        model = Moirai2Forecast(
            module=module,
            prediction_length=_PING_HORIZON,
            context_length=len(series),
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )
        predictor = model.create_predictor(batch_size=1)
        load_elapsed = time.perf_counter() - t_load

        t_infer = time.perf_counter()
        ts = pd.Series(series.values.astype(np.float64), index=series.index, name="target")
        ds = PandasDataset(pd.DataFrame({"target": ts}), target="target", freq="W")
        list(predictor.predict(ds))
        infer_elapsed = time.perf_counter() - t_infer

        signal.alarm(0)
        return {
            "model": "moirai2",
            "status": "ok",
            "elapsed": time.perf_counter() - t0,
            "load_time": load_elapsed,
            "infer_time": infer_elapsed,
        }
    except _PingTimeout:
        signal.alarm(0)
        return {
            "model": "moirai2",
            "status": "timeout",
            "elapsed": time.perf_counter() - t0,
            "error": f"exceeded {timeout}s timeout",
        }
    except Exception as e:
        signal.alarm(0)
        return {
            "model": "moirai2",
            "status": "error",
            "elapsed": time.perf_counter() - t0,
            "error": str(e),
        }
    finally:
        signal.signal(signal.SIGALRM, old_handler)


def ping_moirai_moe(timeout: int = 120) -> dict:
    """Test Moirai-MoE reachability: model load + inference."""
    from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
    return _ping_moirai(
        "moirai_moe", MoiraiMoEModule, MoiraiMoEForecast,
        "Salesforce/moirai-moe-1.0-R-small", timeout,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
        patch_size=16,
    )


# ---------------------------------------------------------------------------
# Preflight check
# ---------------------------------------------------------------------------

def preflight_model(
    name: str,
    ping_fn,
    timeout: int = 120,
    retries: int = 1,
) -> str:
    """
    Ping a model with retries. On final failure, prompt user to skip or exit.

    Returns
    -------
    str
        "ok" if the model is healthy, "skip" if the user chose to skip.
        Calls sys.exit(1) if the user chose to exit.
    """
    max_attempts = 1 + retries

    for attempt in range(1, max_attempts + 1):
        print(f"  preflight {name} (attempt {attempt}/{max_attempts})...")
        result = ping_fn(timeout=timeout)

        if result["status"] == "ok":
            load = result.get("load_time", 0)
            infer = result.get("infer_time", 0)
            print(f"  preflight {name}: ok "
                  f"(load={load:.1f}s, infer={infer:.1f}s)")
            return "ok"

        error = result.get("error", "unknown error")
        print(f"  preflight {name}: {result['status']} — {error}")

    # All attempts exhausted — prompt user
    print(f"\n  WARNING: {name} failed preflight after "
          f"{max_attempts} attempt(s) — {error}")

    while True:
        choice = input("  [s]kip this model / [e]xit experiment? ").strip().lower()
        if choice in ("s", "skip"):
            print(f"  skipping {name}")
            return "skip"
        if choice in ("e", "exit"):
            print("  exiting experiment")
            sys.exit(1)
        print("  please enter 's' or 'e'")


# ---------------------------------------------------------------------------
# Model registries
# ---------------------------------------------------------------------------

ALL_MODELS = {
    "chronos": forecast_chronos,
    "tabpfn": forecast_tabpfn,
    "timesfm": forecast_timesfm,
    "moirai2": forecast_moirai2,
    "moirai_moe": forecast_moirai_moe,
}

ALL_PINGS = {
    "chronos": ping_chronos,
    "tabpfn": ping_tabpfn,
    "timesfm": ping_timesfm,
    "moirai2": ping_moirai2,
    "moirai_moe": ping_moirai_moe,
}
