"""Leakage-aware daily walk-forward signal backtest and benchmark metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def walk_forward_backtest(
    prices: pd.DataFrame,
    initial_capital: float = 100_000.0,
    round_trip_cost_rate: float = 0.001,
    min_history: int = 20,
) -> dict[str, Any]:
    """Use only the close known at t to set exposure for t+1 close-to-close."""
    if "Close" not in prices or initial_capital <= 0 or round_trip_cost_rate < 0:
        raise ValueError("Valid Close prices, positive capital, and non-negative costs are required.")
    close = pd.to_numeric(prices["Close"], errors="coerce").dropna().sort_index()
    if len(close) < min_history + 3:
        raise ValueError("Insufficient daily prices for walk-forward evaluation.")
    returns = close.pct_change()
    sma = close.rolling(min_history, min_periods=min_history).mean()
    momentum = close.pct_change(5)
    exposure = pd.Series(0.0, index=close.index)
    valid = sma.notna() & momentum.notna()
    exposure.loc[valid & (close > sma) & (momentum > 0)] = 1.0
    exposure.loc[valid & (close < sma) & (momentum < 0)] = -1.0
    held = exposure.shift(1).fillna(0.0)
    # Cost the entry/exit/reversal on the day that exposure changes.
    turnover = (exposure - exposure.shift(1).fillna(0.0)).abs()
    strategy_returns = held * returns - turnover * (round_trip_cost_rate / 2)
    start = max(min_history + 2, int(len(close) * 0.5))
    strategy = strategy_returns.iloc[start:].dropna()
    benchmark = returns.iloc[start:].reindex(strategy.index).fillna(0)
    if strategy.empty:
        raise ValueError("No out-of-sample observations remain after warm-up.")
    strategy_equity = initial_capital * (1 + strategy).cumprod()
    benchmark_equity = initial_capital * (1 + benchmark).cumprod()
    trade_days = strategy.loc[held.reindex(strategy.index).ne(0)]
    wins = trade_days[trade_days > 0]
    losses = trade_days[trade_days < 0]
    gross_profit = float(wins.sum())
    gross_loss = abs(float(losses.sum()))
    drawdown = strategy_equity / strategy_equity.cummax() - 1
    std = float(strategy.std(ddof=1))
    return {
        "status": "evaluated",
        "method": "Daily close-only rule: close vs trailing SMA and 5-session momentum; signal at t held for t+1. First half provides warm-up/training period; second half is reported out of sample. No shuffled split.",
        "out_of_sample_start": pd.Timestamp(strategy.index[0]).strftime("%Y-%m-%d"),
        "out_of_sample_end": pd.Timestamp(strategy.index[-1]).strftime("%Y-%m-%d"),
        "observations": int(len(strategy)),
        "trading_days": int(len(trade_days)),
        "win_rate": float((trade_days > 0).mean()) if len(trade_days) else None,
        "average_pnl_per_active_day_percent": float(trade_days.mean() * 100) if len(trade_days) else None,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
        "max_drawdown_percent": float(drawdown.min() * 100),
        "sharpe_annualized": float(strategy.mean() / std * np.sqrt(252)) if std > 0 else None,
        "strategy_total_return_percent": float((strategy_equity.iloc[-1] / initial_capital - 1) * 100),
        "buy_hold_total_return_percent": float((benchmark_equity.iloc[-1] / initial_capital - 1) * 100),
        "equity_curve": [
            {
                "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "strategy_equity": float(strategy_equity.loc[date]),
                "buy_hold_equity": float(benchmark_equity.loc[date]),
            }
            for date in strategy.index
        ],
        "cost_rate_per_turnover": round_trip_cost_rate,
        "caveat": "Educational price-only rule. Does not model options, fills, liquidity, taxes or capacity; out-of-sample results are historical and not predictive.",
    }
