"""Past-only technical context, empirical ranges, and swing reference levels."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _number(value: float | np.floating) -> float | None:
    return float(value) if np.isfinite(value) else None


def _swing_levels(
    values: pd.Series,
    spot: float,
    kind: str,
    lookback: int = 120,
    left: int = 3,
    right: int = 3,
    tolerance: float = 0.004,
) -> list[dict]:
    """Cluster confirmed swing points; right-side bars are already observed."""
    data = pd.to_numeric(values, errors="coerce").dropna().tail(lookback)
    if len(data) < left + right + 1:
        return []
    array = data.to_numpy(dtype=float)
    pivots: list[tuple[float, pd.Timestamp, pd.Timestamp]] = []
    for index in range(left, len(array) - right):
        window = array[index - left:index + right + 1]
        value = array[index]
        if kind == "low" and value == np.min(window) and np.count_nonzero(window == value) == 1:
            pivots.append((float(value), pd.Timestamp(data.index[index]), pd.Timestamp(data.index[index + right])))
        elif kind == "high" and value == np.max(window) and np.count_nonzero(window == value) == 1:
            pivots.append((float(value), pd.Timestamp(data.index[index]), pd.Timestamp(data.index[index + right])))

    clusters: list[list[tuple[float, pd.Timestamp]]] = []
    for pivot in pivots:
        match = next(
            (cluster for cluster in clusters
             if abs(pivot[0] - np.mean([item[0] for item in cluster])) / spot <= tolerance),
            None,
        )
        if match is None:
            clusters.append([pivot])
        else:
            match.append(pivot)

    levels = []
    for cluster in clusters:
        level = float(np.mean([item[0] for item in cluster]))
        is_relevant = level <= spot if kind == "low" else level >= spot
        if not is_relevant:
            continue
        levels.append({
            "level": level,
            "touches": len(cluster),
            "last_pivot_date": max(item[1] for item in cluster).strftime("%Y-%m-%d"),
            "last_confirmed": max(item[2] for item in cluster).strftime("%Y-%m-%d"),
            "distance_percent": abs(level / spot - 1) * 100,
            "method": f"clustered {left}-left/{right}-right confirmed swing {kind}s",
        })
    return sorted(levels, key=lambda item: item["distance_percent"])[:3]


def analyze_technical_context(prices: pd.DataFrame, range_window: int = 252) -> dict:
    """Summarize price/volume observations without making causal claims.

    All rolling features end at the latest observed candle. Pivot levels require
    three observed candles on their right to be confirmed, so no unobserved
    future data is used.
    """
    if "Close" not in prices:
        raise ValueError("Price history must include a Close column.")
    close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
    close = close.loc[close > 0].sort_index()
    if close.index.has_duplicates:
        close = close.loc[~close.index.duplicated(keep="last")]
    if len(close) < 40:
        raise ValueError("At least 40 daily closes are required for technical context.")

    spot = float(close.iloc[-1])
    log_returns = np.log(close).diff().dropna()
    previous_close_value = float(close.iloc[-2])
    latest_return = float(log_returns.iloc[-1])
    latest_move_percent = (spot / previous_close_value - 1) * 100
    latest_range_percent = None
    latest_gap_percent = None
    if "High" in prices and "Low" in prices:
        latest_high = pd.to_numeric(prices["High"], errors="coerce").reindex(close.index).iloc[-1]
        latest_low = pd.to_numeric(prices["Low"], errors="coerce").reindex(close.index).iloc[-1]
        if pd.notna(latest_high) and pd.notna(latest_low) and previous_close_value > 0:
            latest_range_percent = float((latest_high - latest_low) / previous_close_value * 100)
    if "Open" in prices:
        latest_open = pd.to_numeric(prices["Open"], errors="coerce").reindex(close.index).iloc[-1]
        if pd.notna(latest_open) and previous_close_value > 0:
            latest_gap_percent = float((latest_open / previous_close_value - 1) * 100)
    sma20 = float(close.rolling(20).mean().iloc[-1])
    sma50 = _number(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
    sma200 = _number(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
    delta = close.diff()
    average_gain = delta.clip(lower=0).rolling(14, min_periods=14).mean().iloc[-1]
    average_loss = -delta.clip(upper=0).rolling(14, min_periods=14).mean().iloc[-1]
    if average_loss == 0:
        rsi = 100.0 if average_gain > 0 else 50.0
    else:
        rsi = float(100 - 100 / (1 + average_gain / average_loss))
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    macd_histogram = _number(macd_line.iloc[-1] - macd_signal.iloc[-1])
    previous_close = close.shift(1)
    if "High" in prices and "Low" in prices:
        high = pd.to_numeric(prices["High"], errors="coerce").reindex(close.index)
        low = pd.to_numeric(prices["Low"], errors="coerce").reindex(close.index)
        true_range = pd.concat(
            [(high - low), (high - previous_close).abs(), (low - previous_close).abs()],
            axis=1,
        ).max(axis=1)
        atr14 = _number(true_range.rolling(14, min_periods=14).mean().iloc[-1])
    else:
        atr14 = None

    volatility20 = float(log_returns.tail(20).std(ddof=1))
    volatility_history = log_returns.rolling(20, min_periods=20).std().dropna().tail(range_window)
    volatility_median = float(volatility_history.median()) if len(volatility_history) else volatility20
    regime = "elevated" if volatility20 > volatility_median else "typical"
    history_returns = log_returns.tail(range_window)
    q10, q90 = (float(value) for value in history_returns.quantile([0.10, 0.90]))
    range_start = pd.Timestamp(history_returns.index[0]).strftime("%Y-%m-%d")
    range_end = pd.Timestamp(history_returns.index[-1]).strftime("%Y-%m-%d")
    range_low = spot * float(np.exp(q10))
    range_high = spot * float(np.exp(q90))

    support: list[dict] = []
    resistance: list[dict] = []
    if "Low" in prices and "High" in prices:
        support = _swing_levels(prices["Low"].reindex(close.index), spot, "low")
        resistance = _swing_levels(prices["High"].reindex(close.index), spot, "high")

    volume_ratio = None
    flow_proxies = {
        "status": "unavailable",
        "observations": 0,
        "signed_volume_imbalance_20": None,
        "obv_net_flow_ratio_20": None,
        "price_volume_trend_percent_20": None,
        "method": (
            "OHLCV-only activity proxies: normalized 20-session OBV net flow and volume-weighted price change; "
            "these are not order-book imbalance, actual supply/demand, or participant flows."
        ),
    }
    if "Volume" in prices:
        volume = pd.to_numeric(prices["Volume"], errors="coerce").reindex(close.index)
        mean_volume = volume.tail(21).iloc[:-1].mean()
        latest_volume = volume.iloc[-1]
        if pd.notna(mean_volume) and mean_volume > 0 and pd.notna(latest_volume) and latest_volume > 0:
            volume_ratio = float(latest_volume / mean_volume)
        recent_volume = volume.tail(20).clip(lower=0)
        usable = recent_volume.notna() & (recent_volume > 0)
        if int(usable.sum()) >= 5:
            recent_delta = close.diff().tail(20)
            signed_volume = np.sign(recent_delta) * recent_volume
            total_volume = float(recent_volume.loc[usable].sum())
            imbalance = float(signed_volume.loc[usable].sum() / total_volume)
            price_volume_trend = float(
                ((close.pct_change().tail(20) * recent_volume).loc[usable].sum() / total_volume) * 100
            )
            flow_proxies = {
                "status": "available_proxy",
                "observations": int(usable.sum()),
                "signed_volume_imbalance_20": imbalance,
                "obv_net_flow_ratio_20": imbalance,
                "price_volume_trend_percent_20": price_volume_trend,
                "method": (
                    "OHLCV-only activity proxies: normalized 20-session OBV net flow and volume-weighted price change; "
                    "these are not order-book imbalance, actual supply/demand, or participant flows."
                ),
            }

    prior_returns = log_returns.iloc[:-1].tail(60)
    current_return = float(log_returns.iloc[-1])
    median_return = float(prior_returns.median()) if len(prior_returns) else 0.0
    mad = float((prior_returns - median_return).abs().median()) if len(prior_returns) else 0.0
    robust_z = (current_return - median_return) / (1.4826 * mad) if mad > 0 else None
    anomaly = {
        "robust_z_score": _number(robust_z) if robust_z is not None else None,
        "status": "unusual" if robust_z is not None and abs(robust_z) >= 3 else "within_recent_range",
        "method": "latest log return vs prior 60 sessions, median/MAD; descriptive flag, not a significance test",
    }

    signals = []
    signals.append({
        "name": "Latest close-to-close move",
        "state": "positive" if latest_return >= 0 else "negative",
        "value": f"{latest_move_percent:+.2f}% · {spot - previous_close_value:+.2f} points",
        "detail": f"Daily close {spot:.2f} compared with prior close {previous_close_value:.2f}. Describes the move, not its cause.",
    })
    signals.append({
        "name": "Short-term trend",
        "state": "above" if spot >= sma20 else "below",
        "value": "above 20-session mean" if spot >= sma20 else "below 20-session mean",
        "detail": f"Latest close {spot:.2f} vs 20-session simple average {sma20:.2f}.",
    })
    if sma50 is not None:
        signals.append({
            "name": "Medium-term trend",
            "state": "above" if spot >= sma50 else "below",
            "value": "above 50-session mean" if spot >= sma50 else "below 50-session mean",
            "detail": f"Latest close {spot:.2f} vs 50-session simple average {sma50:.2f}.",
        })
    signals.append({
        "name": "Momentum",
        "state": "stretched_high" if rsi >= 70 else "stretched_low" if rsi <= 30 else "middle",
        "value": f"RSI(14) {rsi:.1f}",
        "detail": "RSI is a price-momentum measure, not a standalone buy/sell signal.",
    })
    signals.append({
        "name": "MACD momentum",
        "state": "positive" if macd_histogram is not None and macd_histogram >= 0 else "negative",
        "value": "histogram positive" if macd_histogram is not None and macd_histogram >= 0 else "histogram negative",
        "detail": (
            f"12/26 EMA MACD histogram {macd_histogram:.2f} index points."
            if macd_histogram is not None else "MACD signal history is insufficient."
        ),
    })
    signals.append({
        "name": "Realized volatility",
        "state": regime,
        "value": f"{volatility20 * np.sqrt(252) * 100:.1f}% annualized",
        "detail": f"20-session realized volatility is {regime} versus its trailing sample median.",
    })
    if volume_ratio is not None:
        signals.append({
            "name": "Volume context",
            "state": "above_average" if volume_ratio > 1 else "below_average",
            "value": f"{volume_ratio:.2f}x prior 20-session mean",
            "detail": "Provider volume is descriptive and may be absent or unsuitable for index-level participation.",
        })
        if flow_proxies["status"] == "available_proxy":
            signals.append({
                "name": "Directional-volume proxy",
                "state": "positive" if flow_proxies["signed_volume_imbalance_20"] >= 0 else "negative",
                "value": f"{flow_proxies['signed_volume_imbalance_20'] * 100:+.1f}% net signed volume",
                "detail": (
                    f"{flow_proxies['observations']} nonzero-volume sessions; "
                    "OHLCV proxy only, not actual order flow or future supply/demand."
                ),
            })
    else:
        signals.append({
            "name": "Volume context",
            "state": "unavailable",
            "value": "unavailable",
            "detail": "The provider did not supply usable index volume; participation is not inferred.",
        })

    return {
        "as_of": pd.Timestamp(close.index[-1]).strftime("%Y-%m-%d"),
        "source_basis": "derived from the returned daily OHLCV history; no intraday feed",
        "indicators": {
            "close": spot,
            "sma_20": sma20,
            "sma_50": sma50,
            "sma_200": sma200,
            "rsi_14": rsi,
            "macd_histogram": macd_histogram,
            "atr_14": atr14,
            "latest_close_to_close_return_percent": latest_move_percent,
            "latest_daily_high_low_range_percent": latest_range_percent,
            "latest_open_gap_percent": latest_gap_percent,
            "realized_volatility_20_percent": volatility20 * 100,
            "volume_vs_prior_20_session_mean": volume_ratio,
        },
        "support_resistance": {
            "support": support,
            "resistance": resistance,
            "method": "Confirmed 3-left/3-right daily swing points clustered within 0.4% of spot; nearest three levels shown.",
            "unavailable_reason": None if "Low" in prices and "High" in prices else "High/Low fields were not supplied.",
        },
        "historical_range": {
            "lower_10_percentile": range_low,
            "upper_90_percentile": range_high,
            "lower_return_quantile": q10,
            "upper_return_quantile": q90,
            "observations": len(history_returns),
            "sample_start": range_start,
            "sample_end": range_end,
            "method": "Empirical 10th–90th percentile of trailing daily log returns, translated to the latest close; descriptive, not calibrated forward coverage.",
        },
        "signals": signals,
        "flow_proxies": flow_proxies,
        "anomaly": anomaly,
        "interpretation_note": "These are co-observed price/volume patterns, not causal explanations. Headlines provide separate reported context and may not explain the measured move.",
    }
