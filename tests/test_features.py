from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from hurricane_rnn.data import load_storm_data
from hurricane_rnn.features import add_motion_features


def test_add_motion_features_uses_geographic_distance(
    write_storm_csv: Callable[[list[dict[str, object]]], Path],
    raw_rows: list[dict[str, object]],
) -> None:
    data = add_motion_features(load_storm_data(write_storm_csv(raw_rows)))

    assert data.loc[0, "distance_km"] == 0.0
    assert data.loc[1, "distance_km"] == pytest.approx(109.5, rel=0.01)
    assert data.loc[2, "distance_km"] == pytest.approx(111.2, rel=0.01)
    assert data.loc[1, "elapsed_hours"] == 6.0
    assert data.loc[2, "delta_latitude"] == 1.0


def test_add_motion_features_wraps_antimeridian() -> None:
    import pandas as pd

    frame = pd.DataFrame(
        {
            "fid": [1, 2],
            "storm_id": ["storm", "storm"],
            "timestamp": pd.to_datetime(
                ["2000-01-01 00:00", "2000-01-01 06:00"],
                utc=True,
            ),
            "latitude": [0.0, 0.0],
            "longitude": [179.0, -179.0],
        }
    )

    featured = add_motion_features(frame)

    assert featured.loc[1, "delta_longitude"] == 2.0
