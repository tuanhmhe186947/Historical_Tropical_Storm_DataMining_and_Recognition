"""Dataset loading, validation, and summary statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_DATA_PATH = Path("data/raw/historical_tropical_storm.csv")

REQUIRED_COLUMNS = {
    "fid",
    "year",
    "month",
    "day",
    "ad_time",
    "btid",
    "name",
    "lat",
    "long",
    "wind_kts",
    "pressure",
    "cat",
    "basin",
    "shape_leng",
}

OUTPUT_COLUMNS = [
    "fid",
    "storm_id",
    "timestamp",
    "year",
    "name",
    "basin",
    "category",
    "latitude",
    "longitude",
    "wind_kts",
    "pressure",
    "pressure_observed",
    "shape_length",
]


def load_storm_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw storm CSV and return validated, chronologically sorted records."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See data/README.md or run "
            "`python scripts/download_data.py`."
        )

    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip().str.lower()
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    numeric_columns = [
        "fid",
        "year",
        "month",
        "day",
        "btid",
        "lat",
        "long",
        "wind_kts",
        "pressure",
        "shape_leng",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    if frame["fid"].duplicated().any():
        raise ValueError("Dataset contains duplicate FID values")

    frame["timestamp"] = _build_timestamp(frame)
    frame["storm_id"] = (
        frame["basin"].astype(str).str.strip()
        + "::"
        + frame["year"].astype("int64").astype(str)
        + "::"
        + frame["btid"].astype("int64").astype(str)
    )
    frame["pressure_observed"] = frame["pressure"].ne(0).astype("float32")
    frame["pressure"] = frame["pressure"].mask(frame["pressure"].eq(0))

    frame = frame.rename(
        columns={
            "cat": "category",
            "lat": "latitude",
            "long": "longitude",
            "shape_leng": "shape_length",
        }
    )
    frame = frame.loc[:, OUTPUT_COLUMNS]
    _validate_ranges(frame)
    return frame.sort_values(["storm_id", "timestamp", "fid"]).reset_index(drop=True)


def describe_data(frame: pd.DataFrame) -> dict[str, Any]:
    """Return JSON-serializable dataset summary statistics."""
    duplicate_timestamps = frame.duplicated(["storm_id", "timestamp"]).sum()
    ambiguous_storms = _ambiguous_timestamp_storms(frame)
    observations_per_storm = frame.groupby("storm_id", sort=False).size()
    return {
        "observations": int(len(frame)),
        "storms": int(frame["storm_id"].nunique()),
        "year_min": int(frame["year"].min()),
        "year_max": int(frame["year"].max()),
        "basins": _value_counts(frame["basin"]),
        "categories": _value_counts(frame["category"]),
        "missing_pressure_observations": int(frame["pressure"].isna().sum()),
        "duplicate_storm_timestamps": int(duplicate_timestamps),
        "ambiguous_timestamp_storms": int(len(ambiguous_storms)),
        "observations_per_storm": {
            "min": int(observations_per_storm.min()),
            "median": float(observations_per_storm.median()),
            "max": int(observations_per_storm.max()),
        },
    }


def drop_ambiguous_timestamp_storms(frame: pd.DataFrame) -> pd.DataFrame:
    """Exclude storms that contain more than one observation at the same timestamp."""
    ambiguous_storms = _ambiguous_timestamp_storms(frame)
    return frame.loc[~frame["storm_id"].isin(ambiguous_storms)].copy()


def _build_timestamp(frame: pd.DataFrame) -> pd.Series:
    time = frame["ad_time"].astype(str).str.strip().str.removesuffix("Z").str.zfill(4)
    combined = (
        frame["year"].astype("int64").astype(str)
        + frame["month"].astype("int64").astype(str).str.zfill(2)
        + frame["day"].astype("int64").astype(str).str.zfill(2)
        + time
    )
    return pd.to_datetime(combined, format="%Y%m%d%H%M", utc=True, errors="raise")


def _validate_ranges(frame: pd.DataFrame) -> None:
    if not frame["latitude"].between(-90, 90).all():
        raise ValueError("Latitude must be between -90 and 90 degrees")
    if not frame["longitude"].between(-180, 180).all():
        raise ValueError("Longitude must be between -180 and 180 degrees")
    if not frame["wind_kts"].ge(0).all():
        raise ValueError("Wind speed cannot be negative")
    if frame["timestamp"].isna().any():
        raise ValueError("Timestamp conversion produced missing values")


def _value_counts(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def _ambiguous_timestamp_storms(frame: pd.DataFrame) -> set[str]:
    duplicated = frame.duplicated(["storm_id", "timestamp"], keep=False)
    return set(frame.loc[duplicated, "storm_id"])
