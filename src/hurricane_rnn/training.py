"""End-to-end preparation, baseline evaluation, and optional LSTM training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hurricane_rnn.baseline import evaluate_persistence
from hurricane_rnn.data import (
    DEFAULT_DATA_PATH,
    describe_data,
    drop_ambiguous_timestamp_storms,
    load_storm_data,
)
from hurricane_rnn.features import FEATURE_COLUMNS, add_motion_features
from hurricane_rnn.metrics import trajectory_metrics
from hurricane_rnn.model import build_lstm_model, require_tensorflow
from hurricane_rnn.sequences import (
    SequenceDataset,
    Standardizer,
    build_windows,
    normalized_dataset,
)
from hurricane_rnn.split import StormSplit, select_storms, split_storm_ids


@dataclass(frozen=True)
class PreparedDatasets:
    """Raw and normalized partitions plus fitted training-only parameters."""

    storms: StormSplit
    raw_train: SequenceDataset
    raw_validation: SequenceDataset
    raw_test: SequenceDataset
    train: SequenceDataset
    validation: SequenceDataset
    test: SequenceDataset
    input_standardizer: Standardizer
    target_standardizer: Standardizer


def prepare_datasets(
    data_path: str | Path = DEFAULT_DATA_PATH,
    sequence_length: int = 12,
) -> PreparedDatasets:
    """Load data, engineer features, split storms, create windows, and normalize."""
    featured = add_motion_features(drop_ambiguous_timestamp_storms(load_storm_data(data_path)))
    storms = split_storm_ids(featured)
    raw_train = build_windows(select_storms(featured, storms.train), sequence_length)
    raw_validation = build_windows(select_storms(featured, storms.validation), sequence_length)
    raw_test = build_windows(select_storms(featured, storms.test), sequence_length)
    for name, dataset in [
        ("train", raw_train),
        ("validation", raw_validation),
        ("test", raw_test),
    ]:
        if not len(dataset):
            raise ValueError(f"{name} partition produced no windows; lower the sequence length")

    input_standardizer = Standardizer.fit(raw_train.inputs)
    target_standardizer = Standardizer.fit(raw_train.targets)
    return PreparedDatasets(
        storms=storms,
        raw_train=raw_train,
        raw_validation=raw_validation,
        raw_test=raw_test,
        train=normalized_dataset(raw_train, input_standardizer, target_standardizer),
        validation=normalized_dataset(raw_validation, input_standardizer, target_standardizer),
        test=normalized_dataset(raw_test, input_standardizer, target_standardizer),
        input_standardizer=input_standardizer,
        target_standardizer=target_standardizer,
    )


def evaluate_baseline(
    data_path: str | Path = DEFAULT_DATA_PATH,
    sequence_length: int = 12,
) -> dict[str, Any]:
    """Evaluate persistence on the chronological holdout partition."""
    prepared = prepare_datasets(data_path, sequence_length)
    return {
        "sequence_length": sequence_length,
        "split": _split_summary(prepared),
        "persistence_baseline": evaluate_persistence(prepared.raw_test),
    }


def train_lstm(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = Path("artifacts/lstm"),
    sequence_length: int = 12,
    epochs: int = 100,
    batch_size: int = 256,
    patience: int = 10,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train, evaluate, and persist the optional TensorFlow LSTM."""
    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(seed)
    prepared = prepare_datasets(data_path, sequence_length)
    model = build_lstm_model(
        sequence_length=sequence_length,
        feature_count=len(FEATURE_COLUMNS),
        learning_rate=learning_rate,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        prepared.train.inputs,
        prepared.train.targets,
        validation_data=(prepared.validation.inputs, prepared.validation.targets),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    predicted_scaled_delta = model.predict(prepared.test.inputs, verbose=0)
    predicted_delta = prepared.target_standardizer.inverse_transform(predicted_scaled_delta)
    report = {
        "config": {
            "sequence_length": sequence_length,
            "epochs_requested": epochs,
            "epochs_completed": len(history.history["loss"]),
            "batch_size": batch_size,
            "patience": patience,
            "learning_rate": learning_rate,
            "seed": seed,
        },
        "split": _split_summary(prepared),
        "persistence_baseline": evaluate_persistence(prepared.raw_test),
        "lstm": trajectory_metrics(
            prepared.raw_test.current_positions,
            prepared.raw_test.targets,
            predicted_delta,
        ),
        "history": {
            key: [float(value) for value in values] for key, values in history.history.items()
        },
    }
    _save_artifacts(
        model=model,
        report=report,
        output_dir=Path(output_dir),
        input_standardizer=prepared.input_standardizer,
        target_standardizer=prepared.target_standardizer,
    )
    return report


def dataset_description(data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    """Return source-data summary for the CLI."""
    source = load_storm_data(data_path)
    modeling = drop_ambiguous_timestamp_storms(source)
    return {
        "source": describe_data(source),
        "modeling": describe_data(modeling),
        "excluded_ambiguous_timestamp_storms": int(
            source["storm_id"].nunique() - modeling["storm_id"].nunique()
        ),
    }


def _split_summary(prepared: PreparedDatasets) -> dict[str, Any]:
    return {
        "storms": {
            "train": len(prepared.storms.train),
            "validation": len(prepared.storms.validation),
            "test": len(prepared.storms.test),
        },
        "windows": {
            "train": len(prepared.raw_train),
            "validation": len(prepared.raw_validation),
            "test": len(prepared.raw_test),
        },
    }


def _save_artifacts(
    model: Any,
    report: dict[str, Any],
    output_dir: Path,
    input_standardizer: Standardizer,
    target_standardizer: Standardizer,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / "model.keras")
    np.savez(
        output_dir / "normalizers.npz",
        feature_names=np.asarray(FEATURE_COLUMNS),
        input_center=input_standardizer.center,
        input_scale=input_standardizer.scale,
        target_center=target_standardizer.center,
        target_scale=target_standardizer.scale,
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
