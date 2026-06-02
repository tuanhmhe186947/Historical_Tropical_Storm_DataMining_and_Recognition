"""Persistence baseline for next-position forecasting."""

from __future__ import annotations

import numpy as np

from hurricane_rnn.metrics import trajectory_metrics
from hurricane_rnn.sequences import SequenceDataset


def persistence_predictions(dataset: SequenceDataset) -> np.ndarray:
    """Predict that the storm remains at its latest observed position."""
    return np.zeros_like(dataset.targets)


def evaluate_persistence(dataset: SequenceDataset) -> dict[str, float | int]:
    """Evaluate the no-movement baseline."""
    if not len(dataset):
        raise ValueError("Cannot evaluate an empty sequence dataset")
    return trajectory_metrics(
        dataset.current_positions,
        dataset.targets,
        persistence_predictions(dataset),
    )
