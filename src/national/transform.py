"""Transform FluSight vintaged + target data for national competition-aligned experiment.

Loads US national vintaged series and finalized target series. Same methodology
as state transform but for a single national aggregate location.
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data"


def get_competition_as_of_dates() -> list[pd.Timestamp]:
    """Return sorted list of as_of Wednesdays that match competition deadlines.

    The FluSight competition deadline is Wednesday 11pm ET each week,
    starting 2025-11-19 (reference_date 2025-11-22).  This returns all
    as_of dates from time-series.csv that fall on or after that first
    Wednesday.
    """
    df = pd.read_csv(DATA_DIR / "time-series.csv", usecols=["as_of"])
    df["as_of"] = pd.to_datetime(df["as_of"])
    all_dates = sorted(df["as_of"].unique())
    # Filter to >= first competition Wednesday
    return [d for d in all_dates if d >= pd.Timestamp("2025-11-19")]


def get_us_vintages(
    start: str = "2025-11-19",
    end: str | None = None,
    as_of_filter: list[pd.Timestamp] | None = None,
) -> dict[pd.Timestamp, pd.Series]:
    """
    Build vintaged series for US national with NaN gap filling.

    Returns dict[as_of_date, pd.Series].

    Parameters
    ----------
    start : str
        Earliest as_of date to include.
    end : str or None
        Latest as_of date to include (exclusive).  Use to restrict to
        pre-season vintages for backfill offset computation.
    as_of_filter : list[pd.Timestamp] or None
        If provided, only include vintages whose as_of date is in this
        list.  Use to restrict to competition-matching Wednesdays.
    """
    df = pd.read_csv(DATA_DIR / "time-series.csv")
    df = df[
        (df["location"] == "US") & (df["target"] == "wk inc flu hosp")
    ].copy()
    df["as_of"] = pd.to_datetime(df["as_of"])
    df["target_end_date"] = pd.to_datetime(df["target_end_date"])
    df["observation"] = pd.to_numeric(df["observation"], errors="coerce")
    df = df.drop_duplicates(
        subset=["as_of", "target_end_date"], keep="last",
    )

    # Filter as_of range
    df_filtered = df[df["as_of"] >= start]
    if end is not None:
        df_filtered = df_filtered[df_filtered["as_of"] < end]
    if as_of_filter is not None:
        filter_set = set(as_of_filter)
        df_filtered = df_filtered[df_filtered["as_of"].isin(filter_set)]

    vintages = {}
    for as_of_date in sorted(df_filtered["as_of"].unique()):
        vintage = df_filtered[df_filtered["as_of"] == as_of_date]
        series = (
            vintage.set_index("target_end_date")["observation"]
            .sort_index()
        )
        # Reindex to complete weekly Saturdays and fill NaN with 0
        if len(series) > 1:
            full_range = pd.date_range(
                series.index.min(), series.index.max(), freq="7D",
            )
            series = series.reindex(full_range).fillna(0)
        else:
            series = series.fillna(0)
        series.name = "flu_hosp_US"
        vintages[as_of_date] = series

    return vintages


def get_us_target() -> pd.Series:
    """
    Load finalized target series for US national.

    Returns pd.Series.
    """
    df = pd.read_csv(DATA_DIR / "target-hospital-admissions.csv")
    df = df[df["location"] == "US"].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    series = df.set_index("date")["value"].dropna().sort_index()
    series.name = "flu_hosp_US"
    return series
