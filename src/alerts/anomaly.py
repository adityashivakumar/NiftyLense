"""Robust past-only alerts for returns and OHLCV spikes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def detect_anomalies(prices: pd.DataFrame, lookback: int = 60) -> dict[str, Any]:
    """Flag return shocks and volume spikes against prior observations only."""
    if "Close" not in prices:
        raise ValueError("Close prices are required.")
    close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
    returns = np.log(close / close.shift(1)).dropna()
    if len(returns) < min(20, lookback):
        return {"status": "insufficient_history", "alerts": [], "as_of": None}
    current = float(returns.iloc[-1])
    baseline = returns.iloc[:-1].tail(lookback)
    median = float(baseline.median())
    mad = float((baseline - median).abs().median())
    robust_z = (current - median) / (1.4826 * mad) if mad > 0 else None
    alerts = []
    if robust_z is not None and abs(robust_z) >= 3:
        alerts.append({
            "type": "return_shock",
            "severity": "high" if abs(robust_z) >= 5 else "medium",
            "value": robust_z,
            "message": f"Latest close-to-close return is a robust z-score of {robust_z:.2f} versus the prior {len(baseline)} sessions.",
        })
    if "Volume" in prices:
        volume = pd.to_numeric(prices["Volume"], errors="coerce").reindex(close.index).dropna()
        previous = volume.iloc[:-1].tail(lookback)
        current_volume = float(volume.iloc[-1]) if len(volume) else 0
        median_volume = float(previous.median()) if len(previous) else 0
        if median_volume > 0 and current_volume >= 3 * median_volume:
            alerts.append({
                "type": "volume_spike",
                "severity": "medium",
                "value": current_volume / median_volume,
                "message": f"Latest provider volume is {current_volume / median_volume:.1f}x prior {len(previous)}-session median.",
            })
    return {
        "status": "alerts" if alerts else "normal",
        "as_of": pd.Timestamp(close.index[-1]).strftime("%Y-%m-%d"),
        "lookback": lookback,
        "alerts": alerts,
        "caveat": "Descriptive anomaly flags; not causal attribution or a prediction.",
    }
