"""Creation and normalization of within-storm sequence windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from hurricane_rnn.features import FEATURE_COLUMNS, TARGET_COLUMNS


@dataclass(frozen=True)
class SequenceDataset:
    """Fixed-length RNN windows and metadata for geographic evaluation."""

    inputs: NDArray[np.float64]
    targets: NDArray[np.float64]
    current_positions: NDArray[np.float64]
    next_positions: NDArray[np.float64]
    storm_ids: NDArray[np.str_]
    target_timestamps: NDArray[np.datetime64]

    def __len__(self) -> int:
        return len(self.inputs)


@dataclass(frozen=True)
class Standardizer:
    """Feature-wise missing-value imputation and standardization parameters."""

    center: NDArray[np.float64]
    scale: NDArray[np.float64]

    @classmethod
    def fit(cls, values: ArrayLike) -> Standardizer:
        values_array = np.asarray(values, dtype="float64")
        if values_array.ndim < 2:
            raise ValueError("Standardizer expects at least two dimensions")
        axes = tuple(range(values_array.ndim - 1))
        center = np.nanmedian(values_array, axis=axes)
        scale = np.nanstd(values_array, axis=axes)
        center = np.where(np.isfinite(center), center, 0.0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
        return cls(center=center, scale=scale)

    def transform(self, values: ArrayLike) -> NDArray[np.float64]:
        values_array = np.asarray(values, dtype="float64")
        imputed = np.where(np.isnan(values_array), self.center, values_array)
        return (imputed - self.center) / self.scale

    def inverse_transform(self, values: ArrayLike) -> NDArray[np.float64]:
        values_array = np.asarray(values, dtype="float64")
        return values_array * self.scale + self.center


def build_windows(frame: pd.DataFrame, sequence_length: int = 12) -> SequenceDataset:
    """Create fixed-length windows without crossing storm boundaries."""
    if sequence_length < 1:
        raise ValueError("Sequence length must be at least one")
    missing_features = set(FEATURE_COLUMNS).difference(frame.columns)
    if missing_features:
        missing = ", ".join(sorted(missing_features))
        raise ValueError(f"Feature frame is missing columns: {missing}")

    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    current_positions: list[np.ndarray] = []
    next_positions: list[np.ndarray] = []
    storm_ids: list[str] = []
    target_timestamps: list[np.datetime64] = []

    for storm_id, storm in frame.groupby("storm_id", sort=False):
        storm = storm.sort_values(["timestamp", "fid"])
        feature_values = storm.loc[:, FEATURE_COLUMNS].to_numpy(dtype="float64")
        target_values = storm.loc[:, TARGET_COLUMNS].to_numpy(dtype="float64")
        positions = storm.loc[:, ["latitude", "longitude"]].to_numpy(dtype="float64")
        timestamps = storm["timestamp"].to_numpy(dtype="datetime64[ns]")

        for target_index in range(sequence_length, len(storm)):
            inputs.append(feature_values[target_index - sequence_length : target_index])
            targets.append(target_values[target_index])
            current_positions.append(positions[target_index - 1])
            next_positions.append(positions[target_index])
            storm_ids.append(str(storm_id))
            target_timestamps.append(timestamps[target_index])

    if not inputs:
        return _empty_dataset(sequence_length)
    return SequenceDataset(
        inputs=np.stack(inputs),
        targets=np.stack(targets),
        current_positions=np.stack(current_positions),
        next_positions=np.stack(next_positions),
        storm_ids=np.asarray(storm_ids),
        target_timestamps=np.asarray(target_timestamps),
    )


def normalized_dataset(
    dataset: SequenceDataset,
    input_standardizer: Standardizer,
    target_standardizer: Standardizer,
) -> SequenceDataset:
    """Return a normalized copy while preserving evaluation metadata."""
    return SequenceDataset(
        inputs=input_standardizer.transform(dataset.inputs),
        targets=target_standardizer.transform(dataset.targets),
        current_positions=dataset.current_positions,
        next_positions=dataset.next_positions,
        storm_ids=dataset.storm_ids,
        target_timestamps=dataset.target_timestamps,
    )


def _empty_dataset(sequence_length: int) -> SequenceDataset:
    return SequenceDataset(
        inputs=np.empty((0, sequence_length, len(FEATURE_COLUMNS))),
        targets=np.empty((0, len(TARGET_COLUMNS))),
        current_positions=np.empty((0, 2)),
        next_positions=np.empty((0, 2)),
        storm_ids=np.empty((0,), dtype=str),
        target_timestamps=np.empty((0,), dtype="datetime64[ns]"),
    )
