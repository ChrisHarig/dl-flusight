"""Interactive Plotly charts for FluSight forecasting results.

Generates self-contained HTML files in plots/ that can be embedded
in a blog post. Each file loads plotly.js from CDN.

Usage:
    python -m src.plots
"""

import glob
import sys
from pathlib import Path

# Ensure project root is on sys.path so `src` imports work
# when running this script directly.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import gmean
import plotly.graph_objects as go

from src.analysis import compute_metrics, competition_baseline_wis_scale

# ---- Paths ----

ROOT = _ROOT
DATA_DIR = ROOT / "data"
COMP_DIR = DATA_DIR / "competition"
STATE_DIR = Path(__file__).resolve().parent / "state"
NATIONAL_DIR = Path(__file__).resolve().parent / "national"
PLOTS_DIR = ROOT / "plots"  # overridden per run function

# ---- Styling ----

COLORS = {
    "Chronos-2": "#3498db",
    "TabPFN-TS": "#2980b9",
    "TimesFM": "#e67e22",
    "Moirai 2.0": "#1abc9c",
    "Moirai-MoE": "#16a085",
    "Median Ensemble": "#9b59b6",
    "Best Ensemble (National)": "#8e44ad",
    "Best Ensemble (State)": "#8e44ad",
    "UMass-flusion": "#e74c3c",
}

MODEL_ORDER = [
    "Chronos-2", "TabPFN-TS", "TimesFM", "Moirai 2.0", "Moirai-MoE",
    "Median Ensemble", "Best Ensemble (National)", "Best Ensemble (State)",
    "UMass-flusion",
]
ACTUAL_COLOR = "#1a1a2e"

# Competition horizon labels: our h1-h4 = competition h0-h3
HORIZON_LABELS = {1: "h0", 2: "h1", 3: "h2", 4: "h3"}


def _display(raw):
    """Map raw model name to display name."""
    # Check ensemble names FIRST (before substring matches)
    if raw == "ensemble_median(moirai_moe+tabpfn-ts)":
        return "Best Ensemble (National)"
    if raw == "ensemble_median(tabpfn-ts+timesfm)":
        return "Best Ensemble (State)"
    if raw == "Median Ensemble":
        return raw
    if raw == "Best Ensemble (National)":
        return raw
    if raw == "Best Ensemble (State)":
        return raw
    if raw == "UMass-flusion":
        return raw

    # Then check substrings
    low = raw.lower()
    if "chronos" in low:
        return "Chronos-2"
    if "tabpfn" in low:
        return "TabPFN-TS"
    if low == "timesfm":
        return "TimesFM"
    if low == "moirai2":
        return "Moirai 2.0"
    if low == "moirai_moe":
        return "Moirai-MoE"
    return raw


def _fips(loc):
    """Normalize location to zero-padded FIPS string."""
    try:
        return str(int(float(loc))).zfill(2)
    except (ValueError, TypeError):
        return str(loc)


def _layout(**kw):
    base = dict(
        font=dict(family="Inter, system-ui, sans-serif", size=13),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(gridcolor="#f0f0f0", linecolor="#e0e0e0", showgrid=True),
        yaxis=dict(gridcolor="#f0f0f0", linecolor="#e0e0e0", showgrid=True),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1, bgcolor="rgba(255,255,255,0.8)",
        ),
        margin=dict(l=60, r=20, t=80, b=60),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    base.update(kw)
    return base


def _save(fig, name):
    path = PLOTS_DIR / name
    fig.write_html(str(path), include_plotlyjs="cdn", full_html=True)
    print(f"  {name}")


# ---- Data loading ----

def _load_competition_model(model_name="UMass-flusion", for_us=False):
    """Load a competition model's submissions into our results format."""
    if not COMP_DIR.exists():
        return pd.DataFrame()

    files = sorted(glob.glob(str(COMP_DIR / f"*{model_name}*.csv")))
    if not files:
        return pd.DataFrame()

    # Target lookup for actuals
    tgt = pd.read_csv(DATA_DIR / "target-hospital-admissions.csv")
    if for_us:
        tgt = tgt[tgt["location"] == "US"]
    else:
        tgt = tgt[tgt["location"] != "US"]
    tgt["date"] = pd.to_datetime(tgt["date"])
    tgt["value"] = pd.to_numeric(tgt["value"], errors="coerce")

    if for_us:
        lookup = {row["date"]: row["value"] for _, row in tgt.iterrows()}
    else:
        lookup = {
            (_fips(row["location"]), row["date"]): row["value"]
            for _, row in tgt.iterrows()
        }

    rows = []
    for f in files:
        df = pd.read_csv(f)
        mask = (
            (df["target"] == "wk inc flu hosp")
            & (df["output_type"] == "quantile")
            & (df["horizon"].isin([0, 1, 2, 3]))
        )
        if for_us:
            mask = mask & (df["location"] == "US")
        else:
            mask = mask & (df["location"] != "US")
        df = df[mask].copy()
        if df.empty:
            continue

        df["reference_date"] = pd.to_datetime(df["reference_date"])
        df["target_end_date"] = pd.to_datetime(df["target_end_date"])
        df["output_type_id"] = df["output_type_id"].astype(float)
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        gcols = ["reference_date", "horizon"]
        if not for_us:
            df["location"] = df["location"].apply(_fips)
            gcols = ["reference_date", "location", "horizon"]

        for key, grp in df.groupby(gcols):
            if for_us:
                ref, h = key
                loc = None
            else:
                ref, loc, h = key

            h_step = int(h) + 1  # competition h0-h3 → our h1-h4
            origin = ref - pd.Timedelta(days=7)
            target_date = grp["target_end_date"].iloc[0]

            if for_us:
                actual = lookup.get(target_date)
            else:
                actual = lookup.get((loc, target_date))
            if actual is None or pd.isna(actual):
                continue

            q = dict(zip(grp["output_type_id"], grp["value"]))
            row = {
                "origin_date": origin,
                "horizon_step": h_step,
                "target_date": target_date,
                "actual": actual,
                "predicted": q.get(0.5, np.nan),
                "median": q.get(0.5, np.nan),
                "lower": q.get(0.1, np.nan),
                "upper": q.get(0.9, np.nan),
                "model": model_name,
            }
            if loc is not None:
                row["location"] = loc
            for ql, qv in q.items():
                row[f"q_{ql}"] = qv
            rows.append(row)

    return pd.DataFrame(rows)


# ---- Plot builders ----

def _plot_predictions(series_by_model, show_models, title, filename):
    """Time series: actual vs selected models.

    Parameters
    ----------
    series_by_model : dict[str, pd.Series]
        Mapping from display name (or "Actual") to time series.
    show_models : list[str]
        Display names of models to plot (besides "Actual", which is
        always shown when present).  Pass any subset of the available
        models to customise the chart.
    """
    fig = go.Figure()

    _hover = "<b>%{x|%b %d, %Y}</b><br>%{y:,.0f}<extra></extra>"

    if "Actual" in series_by_model:
        s = series_by_model["Actual"]
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values,
            name="Actual", mode="lines+markers",
            line=dict(color=ACTUAL_COLOR, width=2.5),
            marker=dict(size=6),
            hovertemplate=_hover,
        ))

    for model in show_models:
        if model not in series_by_model:
            continue
        s = series_by_model[model]
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values,
            name=model, mode="lines+markers",
            line=dict(color=COLORS.get(model, "#999"), width=2),
            marker=dict(size=5),
            hovertemplate=_hover,
        ))

    fig.update_layout(**_layout(
        title=dict(text=title, font_size=16),
        xaxis_title="Target Week",
        yaxis_title="Hospitalizations",
    ))
    _save(fig, filename)


def _plot_rwis_heatmap(metrics_df, title, filename):
    """Annotated heatmap: models (rows) × horizons (columns), colored by rWIS."""
    m = metrics_df.copy()
    m["dn"] = m["model"].apply(_display)

    models = [dn for dn in MODEL_ORDER if dn in m["dn"].values]
    horizons = sorted(m["horizon_step"].unique())
    h_labels = [HORIZON_LABELS.get(h, f"h{h}") for h in horizons]

    # Build rWIS matrix (models × horizons)
    z = []
    text = []
    for model in models:
        row_z = []
        row_t = []
        for h in horizons:
            val = m[(m["dn"] == model) & (m["horizon_step"] == h)]["rwis"]
            v = val.values[0] if len(val) > 0 else np.nan
            row_z.append(v)
            row_t.append(f"{v:.3f}" if not np.isnan(v) else "—")
        z.append(row_z)
        text.append(row_t)

    # Color by actual data range so values spread across the full scale.
    # Place 1.0 (baseline) on the scale if it falls within range; otherwise
    # use a sequential palette over [zmin, zmax].
    all_vals = [v for row in z for v in row if not np.isnan(v)]
    zmin = min(all_vals)
    zmax = max(all_vals)

    if zmin >= 1.0:
        # All worse than baseline — red shades
        colorscale = [[0, "#e74c3c"], [1, "#7b241c"]]
        text_color = "white"
    elif zmax <= 1.0:
        # All better than baseline — green (best) to red (worst)
        colorscale = [[0, "#1a7a3a"], [0.5, "#f5f5f5"], [1, "#c0392b"]]
        text_color = "#333"
    else:
        # Straddles 1.0 — green→white→red with 1.0 pinned
        mid = (1.0 - zmin) / (zmax - zmin)
        colorscale = [[0, "#1a7a3a"], [mid, "#f5f5f5"], [1, "#c0392b"]]
        text_color = "#333"

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=h_labels,
        y=models,
        text=text,
        texttemplate="%{text}",
        textfont=dict(size=14, color=text_color),
        colorscale=colorscale,
        zmin=zmin,
        zmax=zmax,
        colorbar=dict(title="rWIS"),
        hoverinfo="skip",
    ))

    fig.update_layout(
        font=dict(family="Inter, system-ui, sans-serif", size=13),
        plot_bgcolor="white",
        paper_bgcolor="white",
        title=dict(text=title, font_size=16),
        xaxis=dict(title="Forecast Horizon", side="bottom"),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=120, r=80, t=80, b=60),
    )
    _save(fig, filename)


HORIZON_COLORS = {1: "#52be80", 2: "#27ae60", 3: "#1e8449", 4: "#145a32"}


def _plot_coverage_by_horizon(metrics_df, ci_level, title, filename):
    """Grouped bar chart: one CI level, bars per horizon for each model.

    metrics_df must have columns: dn, horizon_step, coverage_{ci_level}.
    """
    col = f"coverage_{ci_level}"
    models = [m for m in MODEL_ORDER if m in metrics_df["dn"].values]
    horizons = sorted(metrics_df["horizon_step"].unique())

    fig = go.Figure()
    for h in horizons:
        label = HORIZON_LABELS.get(h, f"h{h}")
        vals = []
        for model in models:
            row = metrics_df[(metrics_df["dn"] == model) & (metrics_df["horizon_step"] == h)]
            v = row[col].values[0] if len(row) > 0 and row[col].notna().any() else 0
            vals.append(v)
        fig.add_trace(go.Bar(
            name=label, x=models, y=vals,
            marker_color=HORIZON_COLORS.get(h, "#999"),
            text=[f"{v:.0f}%" for v in vals], textposition="outside",
            hovertemplate="<b>%{x}</b><br>%{y:.1f}%<br>" + label + "<extra></extra>",
        ))

    fig.add_hline(y=ci_level, line_dash="dot", line_color="#555", line_width=1.5,
                  annotation_text=f"{ci_level}% nominal",
                  annotation_font_color="#555")
    fig.update_layout(**_layout(
        title=dict(text=title, font_size=16),
        yaxis_title="Coverage (%)",
        barmode="group",
        yaxis_range=[0, 115],
    ))
    _save(fig, filename)


# ---- National ----

def run_national(show_models: list[str] | None = None, horizons: list[int] | str = "all"):
    """Generate national plots.

    Parameters
    ----------
    show_models : list[str] or None
        Display names to include in prediction line charts (e.g.
        ``["TabPFN-TS", "Best Ensemble (National)", "UMass-flusion"]``).
        Defaults to the best individual model + best ensemble + UMass-flusion.
        Actuals are always shown.  All models appear in the heatmap and
        coverage charts regardless of this setting.
    horizons : list[int] or "all"
        Which horizons to generate line charts for. Defaults to "all" (h1-h4).
        Pass specific horizon steps like [1] for just h0.
    """
    global PLOTS_DIR
    PLOTS_DIR = NATIONAL_DIR / "results"
    PLOTS_DIR.mkdir(exist_ok=True)
    print("\n=== National ===")

    f_ens = NATIONAL_DIR / "results" / "results_with_ensembles.csv"
    f = NATIONAL_DIR / "results" / "results.csv"

    # Prefer results_with_ensembles if it exists, fallback to results.csv
    if f_ens.exists():
        results = pd.read_csv(f_ens)
        print("  Loading from results_with_ensembles.csv")
    elif f.exists():
        results = pd.read_csv(f)
        print("  Loading from results.csv")
    else:
        print("  results.csv not found — run src.national.run first")
        return

    results["origin_date"] = pd.to_datetime(results["origin_date"])
    results["target_date"] = pd.to_datetime(results["target_date"])

    # Separate individual models, ensembles, and competition
    ours = results[
        ~results["model"].str.contains("FluSight|UMass|ensemble", case=False, na=False)
    ].copy()

    # Get best ensemble (already in results_with_ensembles.csv)
    ens_rows = results[results["model"] == "ensemble_median(moirai_moe+tabpfn-ts)"].copy()

    print("  Loading UMass-flusion...")
    comp = _load_competition_model("UMass-flusion", for_us=True)
    if not comp.empty:
        comp["origin_date"] = pd.to_datetime(comp["origin_date"])
        comp["target_date"] = pd.to_datetime(comp["target_date"])

    # Restrict to overlapping origins for fair comparison
    origins = set(ours["origin_date"])
    if not comp.empty:
        origins &= set(comp["origin_date"])
    ours = ours[ours["origin_date"].isin(origins)]
    if not ens_rows.empty:
        ens_rows["origin_date"] = pd.to_datetime(ens_rows["origin_date"])
        ens_rows = ens_rows[ens_rows["origin_date"].isin(origins)]
    if not comp.empty:
        comp = comp[comp["origin_date"].isin(origins)]

    combined = pd.concat(
        [d for d in [ours, ens_rows, comp] if not d.empty], ignore_index=True,
    )

    # ---- Metrics (by horizon for heatmap) ----
    print("  Computing metrics...")
    from src.national.transform import get_us_target
    target = get_us_target()

    baseline = competition_baseline_wis_scale(
        target, "US", horizons=[1, 2, 3, 4], wis_transform="log",
    )

    metrics = compute_metrics(
        combined, by_horizon=True,
        naive_wis_scale=baseline,
        coverage_levels=[50, 95],
        wis_transform="log",
    )
    metrics["dn"] = metrics["model"].apply(_display)

    # ---- Predictions vs actual (one plot per horizon) ----
    # Find best individual model (excluding ensembles and competition)
    m = metrics.copy()
    m["dn"] = m["model"].apply(_display)
    exclude_from_best = {"UMass-flusion", "Best Ensemble (National)", "Best Ensemble (State)", "Median Ensemble"}
    m_ind = m[~m["dn"].isin(exclude_from_best)]
    agg = m_ind.groupby("dn")["rwis"].mean()
    best = agg.idxmin() if len(agg) > 0 else None

    best_ens = "Best Ensemble (National)" if "Best Ensemble (National)" in metrics["dn"].values else None
    print(f"  Best individual model: {best}")
    print(f"  Best ensemble: {best_ens}")

    if show_models is None:
        show_models = [m for m in [best, best_ens, "UMass-flusion"] if m]
    print(f"  Line chart models: {show_models}")

    # Determine which horizons to plot
    all_horizons = sorted(combined["horizon_step"].unique())
    if horizons == "all":
        plot_horizons = all_horizons
    else:
        plot_horizons = [h for h in horizons if h in all_horizons]

    for h in plot_horizons:
        h_label = HORIZON_LABELS.get(h, f"h{h}")
        hdf = combined[combined["horizon_step"] == h].copy()
        series = {
            "Actual": hdf.drop_duplicates("target_date")
                        .set_index("target_date")["actual"].sort_index(),
        }
        for raw_name in sorted(hdf["model"].unique()):
            dn = _display(raw_name)
            if dn not in COLORS:
                continue
            series[dn] = (
                hdf[hdf["model"] == raw_name]
                .set_index("target_date")["median"].sort_index()
            )
        _plot_predictions(series, show_models,
                          f"Predictions vs Actual — {h_label} (National)",
                          f"national_predictions_{h_label}.html")

    # ---- rWIS heatmap ----
    _plot_rwis_heatmap(metrics,
                       "rWIS by Model and Horizon (National)",
                       "national_rwis.html")

    # ---- Coverage (per CI level, horizons grouped per model) ----
    _plot_coverage_by_horizon(metrics, 50,
                              "50% CI Coverage by Horizon (National)",
                              "national_coverage_50.html")
    _plot_coverage_by_horizon(metrics, 95,
                              "95% CI Coverage by Horizon (National)",
                              "national_coverage_95.html")


# ---- State-level ----

def run_state(show_models: list[str] | None = None, horizons: list[int] | str = "all"):
    """Generate state-level plots.

    Parameters
    ----------
    show_models : list[str] or None
        Display names to include in prediction line charts.
        Defaults to the best individual model + best ensemble + UMass-flusion.
        Actuals are always shown.
    horizons : list[int] or "all"
        Which horizons to generate line charts for. Defaults to "all" (h1-h4).
        Pass specific horizon steps like [1] for just h0.
    """
    global PLOTS_DIR
    PLOTS_DIR = STATE_DIR / "results"
    PLOTS_DIR.mkdir(exist_ok=True)
    print("\n=== State-level ===")

    f_ens = STATE_DIR / "results" / "results_with_ensembles.csv"
    f = STATE_DIR / "results" / "results.csv"

    # Prefer results_with_ensembles if it exists
    if f_ens.exists():
        results = pd.read_csv(f_ens)
        print("  Loading from results_with_ensembles.csv")
    elif f.exists():
        results = pd.read_csv(f)
        print("  Loading from results.csv")
    else:
        print("  results.csv not found — run src.state.run first")
        return

    results["origin_date"] = pd.to_datetime(results["origin_date"])
    results["target_date"] = pd.to_datetime(results["target_date"])
    results["location"] = results["location"].apply(_fips)

    # Separate individual models, ensembles, competition
    ours = results[
        ~results["model"].str.contains("FluSight|UMass|ensemble", case=False, na=False)
    ].copy()

    # Get best ensemble
    ens_rows = results[results["model"] == "ensemble_median(tabpfn-ts+timesfm)"].copy()

    print("  Loading UMass-flusion...")
    comp = _load_competition_model("UMass-flusion", for_us=False)
    if not comp.empty:
        comp["origin_date"] = pd.to_datetime(comp["origin_date"])
        comp["target_date"] = pd.to_datetime(comp["target_date"])
        comp["location"] = comp["location"].apply(_fips)

    # Restrict to overlapping origins
    origins = set(ours["origin_date"])
    if not comp.empty:
        origins &= set(comp["origin_date"])
    ours = ours[ours["origin_date"].isin(origins)]
    if not ens_rows.empty:
        ens_rows["origin_date"] = pd.to_datetime(ens_rows["origin_date"])
        ens_rows = ens_rows[ens_rows["origin_date"].isin(origins)]
    if not comp.empty:
        comp = comp[comp["origin_date"].isin(origins)]

    combined = pd.concat(
        [d for d in [ours, ens_rows, comp] if not d.empty], ignore_index=True,
    )

    # ---- Per-state metrics, then aggregate ----
    print("  Computing per-state metrics...")
    from src.state.transform import get_all_state_targets
    all_targets = get_all_state_targets()

    locations = sorted(combined["location"].unique())
    state_metrics = []

    for loc in locations:
        target = all_targets.get(loc)
        if target is None:
            continue

        baseline = competition_baseline_wis_scale(
            target, loc, horizons=[1, 2, 3, 4], wis_transform="log",
        )

        loc_data = combined[combined["location"] == loc]
        if loc_data.empty:
            continue

        m = compute_metrics(
            loc_data, by_horizon=True,
            naive_wis_scale=baseline,
            coverage_levels=[50, 95],
            wis_transform="log",
        )

        for _, row in m.iterrows():
            state_metrics.append({
                "model": _display(row["model"]),
                "location": loc,
                "horizon_step": row["horizon_step"],
                "rwis": row["rwis"],
                "coverage_50": row["coverage_50"],
                "coverage_95": row["coverage_95"],
            })

    if not state_metrics:
        print("  No state metrics computed")
        return

    sm = pd.DataFrame(state_metrics)

    # ---- Predictions vs actual (one plot per horizon, aggregated to national) ----
    agg_rwis = sm.groupby("model")["rwis"].apply(
        lambda x: gmean(x.dropna()) if len(x.dropna()) > 0 else np.nan
    )
    # Exclude ensembles and competition from best individual model selection
    exclude_from_best = {"UMass-flusion", "Best Ensemble (National)", "Best Ensemble (State)", "Median Ensemble"}
    our_models = [m for m in agg_rwis.index if m not in exclude_from_best]
    best = min(our_models, key=lambda m: agg_rwis.get(m, np.inf)) if our_models else None
    best_ens = "Best Ensemble (State)" if "Best Ensemble (State)" in agg_rwis.index else None
    print(f"  Best individual model: {best}")
    print(f"  Best ensemble: {best_ens}")

    if show_models is None:
        show_models = [m for m in [best, best_ens, "UMass-flusion"] if m]
    print(f"  Line chart models: {show_models}")

    # Determine which horizons to plot
    all_horizons = sorted(combined["horizon_step"].unique())
    if horizons == "all":
        plot_horizons = all_horizons
    else:
        plot_horizons = [h for h in horizons if h in all_horizons]

    for h in plot_horizons:
        h_label = HORIZON_LABELS.get(h, f"h{h}")
        hdf = combined[combined["horizon_step"] == h].copy()
        actual_national = (
            hdf.drop_duplicates(subset=["target_date", "location"])
            .groupby("target_date")["actual"].sum().sort_index()
        )
        series = {"Actual": actual_national}
        for raw_name in sorted(hdf["model"].unique()):
            dn = _display(raw_name)
            if dn not in COLORS:
                continue
            series[dn] = (
                hdf[hdf["model"] == raw_name]
                .groupby("target_date")["median"].sum().sort_index()
            )
        _plot_predictions(
            series, show_models,
            f"Predictions vs Actual — {h_label} (Sum of States)",
            f"state_predictions_{h_label}.html",
        )

    # ---- rWIS heatmap (geometric mean across states per model×horizon) ----
    heatmap_rows = []
    for (model, h), grp in sm.groupby(["model", "horizon_step"]):
        r = grp["rwis"].dropna()
        if len(r) > 0:
            heatmap_rows.append({
                "model": model,
                "horizon_step": h,
                "rwis": gmean(r),
            })
    heatmap_df = pd.DataFrame(heatmap_rows)
    _plot_rwis_heatmap(heatmap_df,
                       "rWIS by Model and Horizon (State-Level, Geometric Mean)",
                       "state_rwis.html")

    # ---- Coverage (per CI level, horizons grouped per model) ----
    # Aggregate: arithmetic mean across states, keeping horizon breakdown
    cov_rows = []
    for (model, h), grp in sm.groupby(["model", "horizon_step"]):
        cov_rows.append({
            "model": model,
            "dn": model,
            "horizon_step": h,
            "coverage_50": grp["coverage_50"].dropna().mean(),
            "coverage_95": grp["coverage_95"].dropna().mean(),
        })
    cov_df = pd.DataFrame(cov_rows)

    _plot_coverage_by_horizon(cov_df, 50,
                              "50% CI Coverage by Horizon (State-Level, Mean)",
                              "state_coverage_50.html")
    _plot_coverage_by_horizon(cov_df, 95,
                              "95% CI Coverage by Horizon (State-Level, Mean)",
                              "state_coverage_95.html")


# ---- Main ----

def main():
    # Default: generate all plots
    run_national(horizons="all")
    run_state(horizons="all")

    print(f"\nDone. Plots saved to respective results/ directories.")


if __name__ == "__main__":
    main()
