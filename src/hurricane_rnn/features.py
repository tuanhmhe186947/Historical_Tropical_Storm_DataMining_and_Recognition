"""Feature engineering based only on current and past storm observations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hurricane_rnn.metrics import haversine_km, longitude_delta

FEATURE_COLUMNS = (
    "latitude",
    "longitude",
    "wind_kts",
    "pressure",
    "pressure_observed",
    "delta_latitude",
    "delta_longitude",
    "distance_km",
    "bearing_sin",
    "bearing_cos",
    "elapsed_hours",
)

TARGET_COLUMNS = ("delta_latitude", "delta_longitude")


def add_motion_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lag-derived motion features without looking ahead in a trajectory."""
    data = frame.sort_values(["storm_id", "timestamp", "fid"]).copy()
    grouped = data.groupby("storm_id", sort=False)
    previous_latitude = grouped["latitude"].shift()
    previous_longitude = grouped["longitude"].shift()
    previous_timestamp = grouped["timestamp"].shift()
    has_previous = previous_latitude.notna()

    data["delta_latitude"] = (data["latitude"] - previous_latitude).where(has_previous, 0.0)
    data["delta_longitude"] = pd.Series(
        longitude_delta(data["longitude"], previous_longitude),
        index=data.index,
    ).where(has_previous, 0.0)
    data["distance_km"] = pd.Series(
        haversine_km(
            previous_latitude.fillna(data["latitude"]),
            previous_longitude.fillna(data["longitude"]),
            data["latitude"],
            data["longitude"],
        ),
        index=data.index,
    ).where(has_previous, 0.0)
    data["elapsed_hours"] = (
        (data["timestamp"] - previous_timestamp)
        .dt.total_seconds()
        .div(3600)
        .where(has_previous, 0.0)
    )

    bearing_radians = _initial_bearing_radians(
        previous_latitude.fillna(data["latitude"]),
        previous_longitude.fillna(data["longitude"]),
        data["latitude"],
        data["longitude"],
    )
    data["bearing_sin"] = pd.Series(np.sin(bearing_radians), index=data.index).where(
        has_previous, 0.0
    )
    data["bearing_cos"] = pd.Series(np.cos(bearing_radians), index=data.index).where(
        has_previous, 0.0
    )
    return data.reset_index(drop=True)


def _initial_bearing_radians(
    latitude_a: pd.Series,
    longitude_a: pd.Series,
    latitude_b: pd.Series,
    longitude_b: pd.Series,
) -> np.ndarray:
    latitude_a_rad = np.radians(latitude_a.to_numpy(dtype="float64"))
    latitude_b_rad = np.radians(latitude_b.to_numpy(dtype="float64"))
    delta_longitude_rad = np.radians(longitude_delta(longitude_b, longitude_a))
    y_value = np.sin(delta_longitude_rad) * np.cos(latitude_b_rad)
    x_value = (
        np.cos(latitude_a_rad) * np.sin(latitude_b_rad)
        - np.sin(latitude_a_rad) * np.cos(latitude_b_rad) * np.cos(delta_longitude_rad)
    )
    return np.arctan2(y_value, x_value)
