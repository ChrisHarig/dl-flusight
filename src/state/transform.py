"""Transform FluSight vintaged + target data for competition-aligned experiment.

Loads per-state vintaged series and finalized target series for all 52
non-US locations (50 states + DC + PR).  Features:

- NaN gap filling (reindex to weekly Saturdays, fill with 0) to recover
  MA, MN, WV which have summer off-season reporting gaps
- Competition date filtering to restrict vintages to Wednesdays matching
  the FluSight submission schedule
- Optional end-date cap for pre-season historical vintages (backfill)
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


def get_all_state_vintages(
    start: str = "2025-11-19",
    end: str | None = None,
    as_of_filter: list[pd.Timestamp] | None = None,
) -> dict[str, dict[pd.Timestamp, pd.Series]]:
    """
    Build vintaged series for each state with NaN gap filling.

    Returns dict[location_code, dict[as_of_date, pd.Series]].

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
        (df["location"] != "US") & (df["target"] == "wk inc flu hosp")
    ].copy()
    df["as_of"] = pd.to_datetime(df["as_of"])
    df["target_end_date"] = pd.to_datetime(df["target_end_date"])
    df["observation"] = pd.to_numeric(df["observation"], errors="coerce")
    df = df.drop_duplicates(
        subset=["location", "as_of", "target_end_date"], keep="last",
    )

    # Filter as_of range
    df_filtered = df[df["as_of"] >= start]
    if end is not None:
        df_filtered = df_filtered[df_filtered["as_of"] < end]
    if as_of_filter is not None:
        filter_set = set(as_of_filter)
        df_filtered = df_filtered[df_filtered["as_of"].isin(filter_set)]

    result = {}
    for loc in sorted(df_filtered["location"].unique()):
        loc_df = df_filtered[df_filtered["location"] == loc]
        vintages = {}
        for as_of_date in sorted(loc_df["as_of"].unique()):
            vintage = loc_df[loc_df["as_of"] == as_of_date]
            series = (
                vintage.set_index("target_end_date")["observation"]
                .sort_index()
            )
            # Reindex to complete weekly Saturdays and fill NaN with 0.
            # This recovers states with summer off-season reporting gaps
            # (MA, MN, WV) where NaN = no reported hospitalizations.
            if len(series) > 1:
                full_range = pd.date_range(
                    series.index.min(), series.index.max(), freq="7D",
                )
                series = series.reindex(full_range).fillna(0)
            else:
                series = series.fillna(0)
            series.name = f"flu_hosp_{loc}"
            vintages[as_of_date] = series
        result[loc] = vintages

    return result


def get_all_state_targets() -> dict[str, pd.Series]:
    """
    Load finalized target series for each state.

    Returns dict[location_code, pd.Series].
    """
    df = pd.read_csv(DATA_DIR / "target-hospital-admissions.csv")
    df = df[df["location"] != "US"].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    result = {}
    for loc in sorted(df["location"].unique()):
        loc_df = df[df["location"] == loc]
        series = loc_df.set_index("date")["value"].dropna().sort_index()
        series.name = f"flu_hosp_{loc}"
        result[loc] = series

    return result
