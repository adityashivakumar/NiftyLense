"""Past-only rolling volatility estimates and expected-move ranges."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def forecast_volatility(prices: pd.DataFrame, window: int = 20, horizon: int = 1) -> dict[str, Any]:
    """Estimate daily volatility from trailing returns and translate to a range."""
    if "Close" not in prices or window < 5 or horizon < 1:
        raise ValueError("Close prices, window >= 5, and horizon >= 1 are required.")
    close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
    returns = np.log(close / close.shift(1)).dropna()
    if len(returns) < window:
        raise ValueError(f"At least {window} observed returns are required.")
    current_sigma = float(returns.tail(window).std(ddof=1))
    historical_sigma = returns.rolling(window).std(ddof=1).dropna()
    if not math.isfinite(current_sigma) or current_sigma <= 0:
        raise ValueError("Rolling volatility estimate is unavailable.")
    spot = float(close.iloc[-1])
    expected_log_move = current_sigma * math.sqrt(horizon)
    return {
        "status": "estimated",
        "model": f"Trailing {window}-session rolling standard deviation",
        "horizon_sessions": horizon,
        "as_of": pd.Timestamp(close.index[-1]).strftime("%Y-%m-%d"),
        "spot": spot,
        "daily_volatility": current_sigma,
        "annualized_volatility": current_sigma * math.sqrt(252),
        "expected_move_percent": (math.exp(expected_log_move) - 1) * 100,
        "lower_range": spot * math.exp(-expected_log_move),
        "upper_range": spot * math.exp(expected_log_move),
        "rolling_volatility_median": float(historical_sigma.median()),
        "caveat": "Historical rolling-volatility range; not a calibrated prediction interval or guarantee.",
    }
