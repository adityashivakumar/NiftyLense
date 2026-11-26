"""Chronological evaluation utilities."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    min_train_size: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield expanding-window train/test indices; no future row enters training."""
    if n_samples < 2 or n_splits < 1:
        raise ValueError("At least two samples and one split are required.")
    initial = min_train_size or max(1, n_samples // (n_splits + 1))
    if initial >= n_samples:
        raise ValueError("min_train_size must be smaller than n_samples.")
    test_size = max(1, (n_samples - initial) // n_splits)
    for split in range(n_splits):
        train_end = initial + split * test_size
        test_end = min(train_end + test_size, n_samples)
        if train_end >= n_samples or train_end == test_end:
            break
        yield np.arange(train_end), np.arange(train_end, test_end)


def walk_forward_predictions(estimator, features: pd.DataFrame, targets: pd.Series, initial_train_size: int) -> pd.Series:
    """Refit an estimator on each expanding prefix and predict the next row."""
    from sklearn.base import clone

    if len(features) != len(targets) or not features.index.equals(targets.index):
        raise ValueError("Features and targets must have identical chronological indexes.")
    if initial_train_size < 2 or initial_train_size >= len(features):
        raise ValueError("initial_train_size must be at least two and leave test observations.")
    predictions = []
    for origin in range(initial_train_size, len(features)):
        model = clone(estimator)
        model.fit(features.iloc[:origin], targets.iloc[:origin])
        predictions.append(float(model.predict(features.iloc[[origin]])[0]))
    return pd.Series(predictions, index=features.index[initial_train_size:], name="prediction")
