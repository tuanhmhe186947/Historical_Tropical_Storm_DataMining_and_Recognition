from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def write_storm_csv(tmp_path: Path) -> Callable[[list[dict[str, object]]], Path]:
    def write(rows: list[dict[str, object]]) -> Path:
        path = tmp_path / "storms.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    return write


@pytest.fixture
def raw_rows() -> list[dict[str, object]]:
    return [
        _raw_row(1, 2000, 1, 1, "0600Z", 10, "ALPHA", 10.0, 20.0, pressure=1000),
        _raw_row(2, 2000, 1, 1, "0000Z", 10, "ALPHA", 10.0, 19.0, pressure=0),
        _raw_row(3, 2000, 1, 1, "1200Z", 10, "ALPHA", 11.0, 20.0, pressure=998),
    ]


def _raw_row(
    fid: int,
    year: int,
    month: int,
    day: int,
    ad_time: str,
    btid: int,
    name: str,
    latitude: float,
    longitude: float,
    pressure: int = 1000,
    basin: str = "North Atlantic",
) -> dict[str, object]:
    return {
        "FID": fid,
        "YEAR": year,
        "MONTH": month,
        "DAY": day,
        "AD_TIME": ad_time,
        "BTID": btid,
        "NAME": name,
        "LAT": latitude,
        "LONG": longitude,
        "WIND_KTS": 40,
        "PRESSURE": pressure,
        "CAT": "TS",
        "BASIN": basin,
        "Shape_Leng": 1.0,
    }
