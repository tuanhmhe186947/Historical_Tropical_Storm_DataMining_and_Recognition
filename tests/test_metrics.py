from __future__ import annotations

import numpy as np
import pytest

from hurricane_rnn.metrics import haversine_km, trajectory_metrics


def test_haversine_distance_for_one_degree_at_equator() -> None:
    distance = haversine_km([0.0], [0.0], [0.0], [1.0])

    assert distance[0] == pytest.approx(111.2, rel=0.01)


def test_trajectory_metrics_evaluate_persistence() -> None:
    metrics = trajectory_metrics(
        current_positions=np.array([[0.0, 0.0]]),
        true_delta=np.array([[0.0, 1.0]]),
        predicted_delta=np.array([[0.0, 0.0]]),
    )

    assert metrics["samples"] == 1
    assert metrics["mean_haversine_km"] == pytest.approx(111.2, rel=0.01)
