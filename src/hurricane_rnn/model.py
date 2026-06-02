"""Optional TensorFlow LSTM model."""

from __future__ import annotations

from typing import Any


def build_lstm_model(
    sequence_length: int,
    feature_count: int,
    learning_rate: float = 1e-3,
) -> Any:
    """Build a compact LSTM regressor for next-step geographic displacement."""
    tf = require_tensorflow()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(sequence_length, feature_count)),
            tf.keras.layers.LSTM(64, return_sequences=True),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(2),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def require_tensorflow() -> Any:
    """Import TensorFlow lazily so baseline and tests stay lightweight."""
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is required for LSTM training. Install it with "
            "`uv sync --extra train`."
        ) from error
    return tf
