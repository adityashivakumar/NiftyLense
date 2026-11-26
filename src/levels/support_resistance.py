"""Price- and option-derived reference levels with transparent ranking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _cluster_prices(values: list[float], tolerance: float) -> list[list[float]]:
    clusters: list[list[float]] = []
    for value in sorted(values):
        cluster = next(
            (item for item in clusters if abs(value - float(np.mean(item))) <= tolerance),
            None,
        )
        if cluster is None:
            clusters.append([value])
        else:
            cluster.append(value)
    return clusters


def analyze_support_resistance(
    prices: pd.DataFrame,
    option_chain: dict[str, Any] | None = None,
    lookback: int = 120,
    cluster_tolerance_fraction: float = 0.006,
) -> dict[str, Any]:
    """Combine confirmed swings, previous-session pivots, density clusters, and real OI."""
    required = {"High", "Low", "Close"}
    if not required.issubset(prices.columns):
        raise ValueError(f"OHLC fields are required: {', '.join(sorted(required))}.")
    data = prices[list(required)].apply(pd.to_numeric, errors="coerce").dropna().sort_index().tail(lookback)
    if len(data) < 10:
        raise ValueError("At least ten complete daily candles are required.")
    spot = float(data["Close"].iloc[-1])
    prior = data.iloc[-2]
    pivot = float((prior["High"] + prior["Low"] + prior["Close"]) / 3)
    raw: list[dict[str, Any]] = [
        {"level": pivot, "kind": "pivot", "source": "previous-session classic pivot", "strength": 1.0, "touches": 1}
    ]
    for label, value in {
        "R1": 2 * pivot - float(prior["Low"]),
        "S1": 2 * pivot - float(prior["High"]),
        "R2": pivot + float(prior["High"] - prior["Low"]),
        "S2": pivot - float(prior["High"] - prior["Low"]),
        "R3": float(prior["High"]) + 2 * (pivot - float(prior["Low"])),
        "S3": float(prior["Low"]) - 2 * (float(prior["High"]) - pivot),
    }.items():
        raw.append({
            "level": float(value),
            "kind": "pivot",
            "source": f"classic {label}",
            "strength": 0.8,
            "touches": 1,
        })

    lows, highs = data["Low"].to_numpy(), data["High"].to_numpy()
    for index in range(2, len(data) - 2):
        if lows[index] <= min(lows[index - 2:index + 3]) and np.count_nonzero(lows[index - 2:index + 3] == lows[index]) == 1:
            raw.append({
                "level": float(lows[index]),
                "kind": "support",
                "source": "confirmed 2-left/2-right swing low",
                "strength": 1.2,
                "touches": 1,
            })
        if highs[index] >= max(highs[index - 2:index + 3]) and np.count_nonzero(highs[index - 2:index + 3] == highs[index]) == 1:
            raw.append({
                "level": float(highs[index]),
                "kind": "resistance",
                "source": "confirmed 2-left/2-right swing high",
                "strength": 1.2,
                "touches": 1,
            })

    closes = data["Close"].to_list()
    tolerance = max(spot * cluster_tolerance_fraction, 1e-8)
    for cluster in _cluster_prices(closes, tolerance):
        if len(cluster) < 2:
            continue
        level = float(np.mean(cluster))
        raw.append({
            "level": level,
            "kind": "support" if level <= spot else "resistance",
            "source": "density cluster of recent closes",
            "strength": min(2.0, 0.35 + 0.15 * len(cluster)),
            "touches": len(cluster),
        })

    option_levels = []
    if option_chain and option_chain.get("status") == "available":
        summary = option_chain.get("summary", {})
        top_puts = summary.get("top_put_oi") or [
            max(option_chain.get("puts", []), key=lambda row: row.get("open_interest") or 0, default=None)
        ]
        top_calls = summary.get("top_call_oi") or [
            max(option_chain.get("calls", []), key=lambda row: row.get("open_interest") or 0, default=None)
        ]
        for rows, kind, label in (
            (top_puts, "support", "Put"),
            (top_calls, "resistance", "Call"),
        ):
            for rank, row in enumerate(rows, start=1):
                if not row or not row.get("open_interest") or not row.get("strike"):
                    continue
                option_levels.append({
                    "level": float(row["strike"]),
                    "kind": kind,
                    "source": f"top {label} OI rank {rank}",
                    "strength": 1 + np.log1p(float(row["open_interest"])) / 10 / rank,
                    "touches": 0,
                    "open_interest": float(row["open_interest"]),
                    "expiry": option_chain.get("expiry"),
                    "provider": option_chain.get("provider"),
                })
        raw.extend(option_levels)

    merged: list[dict[str, Any]] = []
    for level in sorted(raw, key=lambda item: item["level"]):
        match = next(
            (existing for existing in merged if abs(level["level"] - existing["level"]) <= tolerance),
            None,
        )
        if match is None:
            merged.append({
                **level,
                "sources": [level["source"]],
                "strength": float(level["strength"]),
            })
        else:
            total_touch = match["touches"] + level["touches"]
            match["level"] = (
                match["level"] * max(match["touches"], 1)
                + level["level"] * max(level["touches"], 1)
            ) / (max(match["touches"], 1) + max(level["touches"], 1))
            match["touches"] = total_touch
            match["strength"] += float(level["strength"])
            match["sources"].append(level["source"])
            if level.get("open_interest"):
                match["open_interest"] = level["open_interest"]
                match["expiry"] = level["expiry"]
                match["provider"] = level["provider"]

    levels = []
    for item in merged:
        item["distance_percent"] = abs(item["level"] / spot - 1) * 100
        item["role"] = "support" if item["level"] < spot else "resistance" if item["level"] > spot else "spot"
        levels.append(item)
    levels.sort(key=lambda item: (-item["strength"], item["distance_percent"]))
    return {
        "as_of": pd.Timestamp(data.index[-1]).strftime("%Y-%m-%d"),
        "spot": spot,
        "method": "Previous-session classic pivots; confirmed 2-left/2-right swings; deterministic close-density clusters; genuine chain OI only when provider status is available.",
        "option_levels_status": "available" if option_levels else "unavailable",
        "option_levels_note": (
            "Call/Put OI levels use the returned chain rows; omitted for absent or stale-replay chains."
            if option_levels else "No current real option OI levels. Cached replay is not used as a live level."
        ),
        "levels": levels[:30],
    }
