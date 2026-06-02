from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from hurricane_rnn.data import describe_data, drop_ambiguous_timestamp_storms, load_storm_data


def test_load_storm_data_sorts_records_and_marks_missing_pressure(
    write_storm_csv: Callable[[list[dict[str, object]]], Path],
    raw_rows: list[dict[str, object]],
) -> None:
    data = load_storm_data(write_storm_csv(raw_rows))

    assert data["fid"].tolist() == [2, 1, 3]
    assert pd.isna(data.loc[0, "pressure"])
    assert data["pressure_observed"].tolist() == [0.0, 1.0, 1.0]
    assert data["timestamp"].dt.hour.tolist() == [0, 6, 12]
    assert data["storm_id"].nunique() == 1


def test_describe_data_reports_duplicate_storm_timestamps(
    write_storm_csv: Callable[[list[dict[str, object]]], Path],
    raw_rows: list[dict[str, object]],
) -> None:
    duplicate = dict(raw_rows[0], FID=4)
    data = load_storm_data(write_storm_csv([*raw_rows, duplicate]))

    summary = describe_data(data)

    assert summary["observations"] == 4
    assert summary["storms"] == 1
    assert summary["duplicate_storm_timestamps"] == 1
    assert summary["ambiguous_timestamp_storms"] == 1
    assert summary["missing_pressure_observations"] == 1


def test_drop_ambiguous_timestamp_storms_removes_complete_storm(
    write_storm_csv: Callable[[list[dict[str, object]]], Path],
    raw_rows: list[dict[str, object]],
) -> None:
    duplicate = dict(raw_rows[0], FID=4)
    other_storm = dict(raw_rows[0], FID=5, BTID=11, NAME="BETA")
    data = load_storm_data(write_storm_csv([*raw_rows, duplicate, other_storm]))

    cleaned = drop_ambiguous_timestamp_storms(data)

    assert cleaned["fid"].tolist() == [5]


def test_load_storm_data_rejects_invalid_latitude(
    write_storm_csv: Callable[[list[dict[str, object]]], Path],
    raw_rows: list[dict[str, object]],
) -> None:
    raw_rows[0]["LAT"] = 91.0

    with pytest.raises(ValueError, match="Latitude"):
        load_storm_data(write_storm_csv(raw_rows))
