from __future__ import annotations

import pandas as pd

from hurricane_rnn.split import split_storm_ids


def test_split_storm_ids_orders_complete_storms_chronologically() -> None:
    frame = pd.DataFrame(
        {
            "storm_id": ["new", "old", "middle", "latest", "recent"],
            "timestamp": pd.to_datetime(
                ["2003-01-01", "2000-01-01", "2001-01-01", "2004-01-01", "2002-01-01"],
                utc=True,
            ),
        }
    )

    split = split_storm_ids(frame, train_ratio=0.4, validation_ratio=0.2)

    assert split.train == ("old", "middle")
    assert split.validation == ("recent",)
    assert split.test == ("new", "latest")
