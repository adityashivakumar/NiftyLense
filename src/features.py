"""Past-only price feature engineering for daily forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_price_features(prices: pd.DataFrame, lags: int = 5) -> pd.DataFrame:
    """Build lagged return/volume, rolling, RSI, MACD, and calendar features.

    The label is the next session's log return. Feature rows at time t use
    information available at or before the close of t; there is no backfill.
    """
    if "Close" not in prices:
        raise ValueError("prices must contain a Close column.")
    close = pd.to_numeric(prices["Close"], errors="coerce")
    log_return = np.log(close).diff()
    features = pd.DataFrame(index=prices.index)
    for lag in range(1, lags + 1):
        features[f"return_lag_{lag}"] = log_return.shift(lag - 1)
    features["return_mean_5"] = log_return.rolling(5, min_periods=5).mean()
    features["return_std_5"] = log_return.rolling(5, min_periods=5).std()
    features["return_mean_20"] = log_return.rolling(20, min_periods=20).mean()
    features["return_std_20"] = log_return.rolling(20, min_periods=20).std()
    delta = close.diff()
    gains = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    losses = -delta.clip(upper=0).rolling(14, min_periods=14).mean()
    relative_strength = gains / losses.replace(0, np.nan)
    features["rsi_14"] = (100 - 100 / (1 + relative_strength)).fillna(50)
    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    features["macd"] = (ema_12 - ema_26) / close
    if "Volume" in prices:
        volume = pd.to_numeric(prices["Volume"], errors="coerce").replace(0, np.nan)
        # A zero-volume index has no meaningful percentage change; encode it as neutral.
        features["volume_change"] = volume.pct_change().clip(-5, 5).fillna(0)
    dates = pd.DatetimeIndex(prices.index)
    features["weekday_sin"] = np.sin(2 * np.pi * dates.day_of_week / 5)
    features["weekday_cos"] = np.cos(2 * np.pi * dates.day_of_week / 5)
    features["target_return"] = log_return.shift(-1)
    return features.replace([np.inf, -np.inf], np.nan).dropna()
