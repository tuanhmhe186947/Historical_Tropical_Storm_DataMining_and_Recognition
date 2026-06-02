"""Chronological storm-level dataset splitting."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class StormSplit:
    """Storm identifiers assigned to train, validation, and test partitions."""

    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def as_dict(self) -> dict[str, tuple[str, ...]]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


def split_storm_ids(
    frame: pd.DataFrame,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> StormSplit:
    """Split complete storms chronologically using each storm's first timestamp."""
    if train_ratio <= 0 or validation_ratio <= 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("Split ratios must be positive and leave room for a test partition")

    storm_order = (
        frame.groupby("storm_id", sort=False)["timestamp"]
        .min()
        .rename("first_timestamp")
        .reset_index()
        .sort_values(["first_timestamp", "storm_id"])["storm_id"]
        .tolist()
    )
    if len(storm_order) < 3:
        raise ValueError(
            "At least three storms are required for train, validation, and test splits"
        )

    train_end = max(1, int(len(storm_order) * train_ratio))
    validation_end = max(train_end + 1, int(len(storm_order) * (train_ratio + validation_ratio)))
    validation_end = min(validation_end, len(storm_order) - 1)
    return StormSplit(
        train=tuple(storm_order[:train_end]),
        validation=tuple(storm_order[train_end:validation_end]),
        test=tuple(storm_order[validation_end:]),
    )


def select_storms(frame: pd.DataFrame, storm_ids: tuple[str, ...]) -> pd.DataFrame:
    """Select complete storms while retaining chronological row order."""
    return frame.loc[frame["storm_id"].isin(storm_ids)].copy()
