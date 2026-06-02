from __future__ import annotations

import numpy as np
import pandas as pd

from hurricane_rnn.features import FEATURE_COLUMNS
from hurricane_rnn.sequences import Standardizer, build_windows


def _featured_storm(storm_id: str, start: str, longitude_offset: float) -> pd.DataFrame:
    count = 3
    values: dict[str, object] = {
        "fid": np.arange(count),
        "storm_id": [storm_id] * count,
        "timestamp": pd.date_range(start, periods=count, freq="6h", tz="UTC"),
        "latitude": np.arange(count, dtype=float),
        "longitude": longitude_offset + np.arange(count, dtype=float),
    }
    for column in FEATURE_COLUMNS:
        values.setdefault(column, np.arange(count, dtype=float))
    return pd.DataFrame(values)


def test_build_windows_never_crosses_storm_boundaries() -> None:
    frame = pd.concat(
        [
            _featured_storm("alpha", "2000-01-01", 10.0),
            _featured_storm("beta", "2001-01-01", 20.0),
        ],
        ignore_index=True,
    )

    dataset = build_windows(frame, sequence_length=2)

    assert len(dataset) == 2
    assert dataset.storm_ids.tolist() == ["alpha", "beta"]
    assert dataset.current_positions.tolist() == [[1.0, 11.0], [1.0, 21.0]]
    assert dataset.next_positions.tolist() == [[2.0, 12.0], [2.0, 22.0]]


def test_standardizer_imputes_missing_values_from_training_center() -> None:
    values = np.array([[1.0, np.nan], [3.0, 10.0]])

    standardizer = Standardizer.fit(values)
    transformed = standardizer.transform(values)

    assert standardizer.center.tolist() == [2.0, 10.0]
    assert transformed[0, 1] == 0.0
