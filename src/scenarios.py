"""Historical scenario frequencies and volatility-based reference levels."""

from __future__ import annotations

from math import sqrt

import numpy as np
import pandas as pd


def _wilson_interval(successes: int, observations: int, z_score: float = 1.959963984540054) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial frequency."""
    if observations <= 0:
        raise ValueError("At least one observation is required.")
    probability = successes / observations
    denominator = 1 + z_score**2 / observations
    center = (probability + z_score**2 / (2 * observations)) / denominator
    radius = z_score * sqrt(
        probability * (1 - probability) / observations
        + z_score**2 / (4 * observations**2)
    ) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def _scenario(successes: int, observations: int) -> dict[str, float | int]:
    low, high = _wilson_interval(successes, observations)
    return {
        "probability": successes / observations,
        "confidence_low": low,
        "confidence_high": high,
        "observations": observations,
    }


def _strike_step(symbol: str) -> int:
    """Return an illustrative ladder interval, not an exchange contract guarantee."""
    return 100 if symbol == "^NSEBANK" else 50


def strike_ladder(spot: float, symbol: str, levels_each_side: int = 3) -> dict:
    """Build approximate nearby strike references without implying chain availability."""
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("Spot price must be finite and positive.")
    if symbol not in {"^NSEI", "^NSEBANK"}:
        raise ValueError("Unsupported index for illustrative strike ladder.")
    if levels_each_side < 1 or levels_each_side > 10:
        raise ValueError("levels_each_side must be between 1 and 10.")
    step = _strike_step(symbol)
    atm = int(round(spot / step) * step)
    strikes = [atm + offset * step for offset in range(-levels_each_side, levels_each_side + 1)]
    rows = []
    for strike in strikes:
        is_atm = strike == atm
        rows.append({
            "strike": strike,
            "call_moneyness": "ATM" if is_atm else ("ITM" if strike < spot else "OTM"),
            "put_moneyness": "ATM" if is_atm else ("ITM" if strike > spot else "OTM"),
        })
    return {
        "spot_reference": float(spot),
        "step_reference": step,
        "atm_reference": atm,
        "source": "illustrative arithmetic ladder; not a live contract listing",
        "strikes": rows,
    }


def analyze_scenarios(prices: pd.DataFrame, symbol: str, sample_window: int = 252) -> dict:
    """Estimate next-session scenario frequencies and expected-move references.

    Event frequencies are counted from historical one-day returns, using a
    volatility threshold known before each historical session. They are
    descriptive empirical frequencies, not calibrated forward probabilities.
    """
    if "Close" not in prices:
        raise ValueError("Price history must include a Close column.")
    close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
    close = close.loc[close > 0].sort_index()
    if close.index.has_duplicates:
        close = close.loc[~close.index.duplicated(keep="last")]
    if len(close) < 40:
        raise ValueError("At least 40 daily closes are required for scenario analysis.")

    log_returns = np.log(close).diff()
    past_volatility = log_returns.rolling(20, min_periods=20).std().shift(1)
    aligned = pd.concat([log_returns.rename("return"), past_volatility.rename("volatility")], axis=1).dropna()
    aligned = aligned.tail(sample_window)
    if len(aligned) < 20:
        raise ValueError("At least 20 volatility-aligned return observations are required.")

    daily_vol = float(log_returns.tail(20).std(ddof=1))
    if not np.isfinite(daily_vol) or daily_vol <= 0:
        raise ValueError("Recent daily volatility is unavailable or zero.")
    threshold = 0.5 * aligned["volatility"]
    regime_cutoff = float(aligned["volatility"].median())
    current_regime = "elevated" if daily_vol > regime_cutoff else "typical"
    regime_mask = aligned["volatility"] > regime_cutoff
    conditional = aligned.loc[regime_mask if current_regime == "elevated" else ~regime_mask]
    if len(conditional) < 20:
        conditional = aligned
        current_regime = "all regimes (small conditional sample)"
    threshold = 0.5 * conditional["volatility"]
    returns = conditional["return"]
    up = int((returns > threshold).sum())
    down = int((returns < -threshold).sum())
    in_range = len(conditional) - up - down
    high_vol = int((returns.abs() >= 1.5 * conditional["volatility"]).sum())
    sample_count = len(conditional)
    spot = float(close.iloc[-1])
    expected_move = spot * float(np.exp(daily_vol) - 1)
    lower = spot * float(np.exp(-daily_vol))
    upper = spot * float(np.exp(daily_vol))

    median_vol = regime_cutoff

    return {
        "symbol": symbol,
        "latest_session": pd.Timestamp(close.index[-1]).strftime("%Y-%m-%d"),
        "spot": spot,
        "method": "Empirical trailing one-day return frequencies conditioned on the current volatility regime; each historical threshold uses prior 20-session volatility",
        "sample_window": sample_count,
        "aligned_observations": len(aligned),
        "sample_start": pd.Timestamp(conditional.index[0]).strftime("%Y-%m-%d"),
        "sample_end": pd.Timestamp(conditional.index[-1]).strftime("%Y-%m-%d"),
        "scenarios": {
            "up": _scenario(up, sample_count),
            "down": _scenario(down, sample_count),
            "range": _scenario(in_range, sample_count),
            "high_volatility": _scenario(high_vol, sample_count),
            "range_definition": "Absolute return no greater than half of prior 20-session daily volatility",
            "high_volatility_definition": "Absolute return at least 1.5 times prior 20-session daily volatility",
            "high_volatility_note": "High-volatility frequency is a separate subset of the up/down buckets; do not add it as a fourth partition.",
            "conditioning": f"Historical sessions with the same {current_regime} volatility classification as the current 20-session estimate; cutoff is the sample median of prior-known rolling volatility.",
        },
        "volatility": {
            "daily_standard_deviation": daily_vol,
            "daily_percent": daily_vol * 100,
            "annualized_percent": daily_vol * sqrt(252) * 100,
            "regime": current_regime,
            "regime_reference": "Current 20-session volatility compared with the median prior-known rolling volatility in the aligned sample",
        },
        "levels": {
            "expected_move_points": expected_move,
            "lower_one_sigma": lower,
            "upper_one_sigma": upper,
            "bullish_target_reference": upper,
            "bullish_invalidation_reference": lower,
            "bearish_target_reference": lower,
            "bearish_invalidation_reference": upper,
            "basis": "One recent daily standard deviation in log-return space; illustrative only",
        },
        "strike_ladder": strike_ladder(spot, symbol),
        "probability_caveat": "Historical frequencies are not calibrated forecasts or guarantees. Wilson intervals assume independent trials and may understate uncertainty during clustered volatility or regime changes.",
    }
