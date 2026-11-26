"""Classical forecasting baselines and diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def naive_forecast(values: pd.Series, steps: int = 1) -> np.ndarray:
    """Last-observation baseline."""
    if values.empty or steps < 1:
        raise ValueError("Provide observations and at least one forecast step.")
    return np.repeat(float(values.iloc[-1]), steps)


def moving_average_forecast(values: pd.Series, steps: int = 1, window: int = 5) -> np.ndarray:
    """Forecast with the mean of the most recent rolling window."""
    if values.empty or steps < 1 or window < 1:
        raise ValueError("Provide observations and positive steps/window.")
    return np.repeat(float(values.tail(window).mean()), steps)


def seasonal_naive(values: pd.Series, steps: int = 1, season_length: int = 5) -> np.ndarray:
    """Repeat the most recent complete seasonal cycle."""
    if values.empty or steps < 1 or season_length < 1:
        raise ValueError("Provide observations and positive steps/season length.")
    cycle = values.tail(min(season_length, len(values))).to_numpy(dtype=float)
    return np.resize(cycle, steps)


def smoothing_forecasts(train: pd.Series, steps: int = 1) -> dict[str, np.ndarray]:
    """Fit SES, Holt, and weekly seasonal Holt-Winters forecasts."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

    if len(train) < 3 or steps < 1:
        raise ValueError("Smoothing needs at least three observations and positive steps.")
    series = train.astype(float).reset_index(drop=True)
    forecasts = {
        "ses": SimpleExpSmoothing(series, initialization_method="estimated").fit().forecast(steps).to_numpy(),
        "holt": ExponentialSmoothing(series, trend="add", initialization_method="estimated").fit().forecast(steps).to_numpy(),
    }
    if len(series) >= 10:
        forecasts["holt_winters"] = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=5,
            initialization_method="estimated",
        ).fit().forecast(steps).to_numpy()
    return forecasts
