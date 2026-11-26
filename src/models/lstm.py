"""Optional LSTM sequence helpers for return forecasting."""

from __future__ import annotations

import numpy as np


def make_sequences(features, targets, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Create chronological fixed-length windows with the label at each origin."""
    values = np.asarray(features, dtype=float)
    labels = np.asarray(targets, dtype=float).reshape(-1)
    if values.ndim != 2 or len(values) != len(labels):
        raise ValueError("features must be 2D and aligned row-for-row with targets.")
    if lookback < 1 or len(values) <= lookback:
        raise ValueError("Provide more observations than the positive lookback length.")
    if not np.isfinite(values).all() or not np.isfinite(labels).all():
        raise ValueError("Features and targets must contain only finite values.")
    sequences = np.stack([values[index - lookback:index] for index in range(lookback, len(values))])
    return sequences, labels[lookback:]


def build_lstm_model(lookback: int, feature_count: int, units: int = 16, dropout: float = 0.2):
    """Create a small compiled Keras LSTM regressor; TensorFlow is optional."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install the optional 'tensorflow' package to use LSTM models.") from exc
    if lookback < 1 or feature_count < 1 or units < 1 or not 0 <= dropout < 1:
        raise ValueError("Model dimensions must be positive and dropout must be in [0, 1).")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(lookback, feature_count)),
        tf.keras.layers.LSTM(units, dropout=dropout),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model
