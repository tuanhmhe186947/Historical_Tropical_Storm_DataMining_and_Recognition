"""Geographic helpers and trajectory evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

EARTH_RADIUS_KM = 6371.0088


def wrap_longitude(values: ArrayLike) -> NDArray[np.float64]:
    """Wrap longitude values or longitude deltas into the [-180, 180) range."""
    values_array = np.asarray(values, dtype="float64")
    return (values_array + 180.0) % 360.0 - 180.0


def longitude_delta(next_longitude: ArrayLike, current_longitude: ArrayLike) -> NDArray[np.float64]:
    """Return wrapped east-west displacement in degrees."""
    return wrap_longitude(
        np.asarray(next_longitude, dtype="float64")
        - np.asarray(current_longitude, dtype="float64")
    )


def haversine_km(
    latitude_a: ArrayLike,
    longitude_a: ArrayLike,
    latitude_b: ArrayLike,
    longitude_b: ArrayLike,
) -> NDArray[np.float64]:
    """Calculate great-circle distances between coordinate arrays."""
    latitude_a_rad = np.radians(np.asarray(latitude_a, dtype="float64"))
    latitude_b_rad = np.radians(np.asarray(latitude_b, dtype="float64"))
    delta_latitude = latitude_b_rad - latitude_a_rad
    delta_longitude = np.radians(longitude_delta(longitude_b, longitude_a))

    haversine = (
        np.sin(delta_latitude / 2.0) ** 2
        + np.cos(latitude_a_rad) * np.cos(latitude_b_rad) * np.sin(delta_longitude / 2.0) ** 2
    )
    central_angle = 2.0 * np.arctan2(np.sqrt(haversine), np.sqrt(1.0 - haversine))
    return EARTH_RADIUS_KM * central_angle


def position_from_delta(position: ArrayLike, delta: ArrayLike) -> NDArray[np.float64]:
    """Add latitude-longitude displacements to positions."""
    position_array = np.asarray(position, dtype="float64")
    delta_array = np.asarray(delta, dtype="float64")
    predicted = position_array + delta_array
    predicted[..., 0] = np.clip(predicted[..., 0], -90.0, 90.0)
    predicted[..., 1] = wrap_longitude(predicted[..., 1])
    return predicted


def trajectory_metrics(
    current_positions: ArrayLike,
    true_delta: ArrayLike,
    predicted_delta: ArrayLike,
) -> dict[str, Any]:
    """Evaluate displacement predictions as interpretable geographic errors."""
    current_positions_array = np.asarray(current_positions, dtype="float64")
    true_delta_array = np.asarray(true_delta, dtype="float64")
    predicted_delta_array = np.asarray(predicted_delta, dtype="float64")
    if current_positions_array.shape != true_delta_array.shape:
        raise ValueError("Current positions and true deltas must have identical shapes")
    if true_delta_array.shape != predicted_delta_array.shape:
        raise ValueError("True and predicted deltas must have identical shapes")
    if true_delta_array.ndim != 2 or true_delta_array.shape[1] != 2:
        raise ValueError("Trajectory arrays must have shape (samples, 2)")

    true_positions = position_from_delta(current_positions_array, true_delta_array)
    predicted_positions = position_from_delta(current_positions_array, predicted_delta_array)
    distances = haversine_km(
        true_positions[:, 0],
        true_positions[:, 1],
        predicted_positions[:, 0],
        predicted_positions[:, 1],
    )
    coordinate_error = np.abs(true_positions - predicted_positions)
    coordinate_error[:, 1] = np.abs(
        longitude_delta(true_positions[:, 1], predicted_positions[:, 1])
    )
    return {
        "samples": int(len(distances)),
        "mean_haversine_km": float(np.mean(distances)),
        "median_haversine_km": float(np.median(distances)),
        "p90_haversine_km": float(np.percentile(distances, 90)),
        "rmse_haversine_km": float(np.sqrt(np.mean(distances**2))),
        "mae_latitude_degrees": float(np.mean(coordinate_error[:, 0])),
        "mae_longitude_degrees": float(np.mean(coordinate_error[:, 1])),
    }
