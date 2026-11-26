"""Forecast metrics shared by the API, notebooks, and tests."""

from __future__ import annotations

import numpy as np


def _paired(actual: object, predicted: object) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(actual, dtype=float).reshape(-1)
    p = np.asarray(predicted, dtype=float).reshape(-1)
    if y.size != p.size or y.size == 0:
        raise ValueError("Actual and predicted values must have the same non-zero length.")
    mask = np.isfinite(y) & np.isfinite(p)
    if not mask.any():
        raise ValueError("No finite actual/predicted pairs are available.")
    return y[mask], p[mask]


def mae(actual: object, predicted: object) -> float:
    """Mean absolute error."""
    y, p = _paired(actual, predicted)
    return float(np.mean(np.abs(y - p)))


def rmse(actual: object, predicted: object) -> float:
    """Root mean squared error."""
    y, p = _paired(actual, predicted)
    return float(np.sqrt(np.mean(np.square(y - p))))


def mape(actual: object, predicted: object, epsilon: float = 1e-8) -> float:
    """Mean absolute percentage error as a percentage; ignores near-zero actuals."""
    y, p = _paired(actual, predicted)
    valid = np.abs(y) > epsilon
    if not valid.any():
        raise ValueError("MAPE is undefined when all actual values are near zero.")
    return float(np.mean(np.abs((y[valid] - p[valid]) / y[valid])) * 100)


def directional_accuracy(actual: object, predicted: object, previous: object | None = None) -> float:
    """Share of next-step price directions predicted correctly."""
    y, p = _paired(actual, predicted)
    if previous is None:
        actual_direction, predicted_direction = np.sign(y), np.sign(p)
    else:
        prior = np.asarray(previous, dtype=float).reshape(-1)
        if prior.size != y.size:
            raise ValueError("Previous values must match actual values in length.")
        actual_direction, predicted_direction = np.sign(y - prior), np.sign(p - prior)
    return float(np.mean(actual_direction == predicted_direction))
