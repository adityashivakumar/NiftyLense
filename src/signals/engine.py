"""Weighted, explainable research signal with conservative no-trade filters."""

from __future__ import annotations

from typing import Any


def build_signal(
    model_return: float | None,
    model_directional_accuracy: float | None,
    levels: dict[str, Any],
    technical: dict[str, Any],
    option_chain: dict[str, Any] | None = None,
    volatility: dict[str, Any] | None = None,
    stale: bool = False,
) -> dict[str, Any]:
    """Return a paper-only weighted vote and explicit reasons / abstention."""
    votes: list[tuple[str, float, float, str]] = []
    reasons: list[str] = []
    if model_return is not None and abs(model_return) >= 0.0002:
        direction = 1 if model_return > 0 else -1
        reliability = max(0.0, min(1.0, (model_directional_accuracy or 0.5) - 0.5)) * 2
        if reliability > 0:
            votes.append(("model", direction, 0.45 * reliability, f"Price-only model estimates {model_return * 100:+.3f}% next-session return; holdout directional score {model_directional_accuracy:.3f}."))
        else:
            reasons.append("Model holdout directional score does not exceed chance; it does not vote.")
    else:
        reasons.append("Model direction is small or unavailable, so it does not vote.")

    indicators = technical.get("indicators", {})
    rsi = indicators.get("rsi_14")
    if rsi is not None and (rsi < 35 or rsi > 65):
        votes.append(("rsi", 1 if rsi < 35 else -1, 0.15, f"RSI(14)={rsi:.1f} is an extreme-momentum countertrend reference, not a standalone signal."))
    macd = indicators.get("macd_histogram")
    if macd is not None and macd != 0:
        votes.append(("macd", 1 if macd > 0 else -1, 0.15, f"MACD histogram is {'positive' if macd > 0 else 'negative'} ({macd:.3f})."))

    spot = float(levels.get("spot", technical.get("indicators", {}).get("close", 0)) or 0)
    nearest = min(
        (row for row in levels.get("levels", []) if row.get("role") in {"support", "resistance"}),
        key=lambda row: row.get("distance_percent", 1e9),
        default=None,
    )
    if nearest and nearest.get("distance_percent", 100) <= 0.8:
        side = 1 if nearest["role"] == "support" else -1
        votes.append(("levels", side, 0.15, f"Price is {nearest['distance_percent']:.2f}% from {nearest['role']} reference {nearest['level']:.2f} ({', '.join(nearest.get('sources', []))})."))

    chain_is_live = bool(option_chain and option_chain.get("status") == "available")
    pcr = (option_chain or {}).get("summary", {}).get("put_call_ratio") if chain_is_live else None
    if pcr is not None and pcr > 0:
        votes.append(("PCR", 1 if pcr >= 1.15 else -1 if pcr <= 0.85 else 0, 0.10, f"Returned-chain put/call OI ratio is {pcr:.2f}; this is a descriptive heuristic, not a directional guarantee."))
    else:
        reasons.append("Option-chain PCR is unavailable for this underlying; no option-derived vote is used.")

    if volatility and volatility.get("daily_volatility") is not None:
        relative = volatility["daily_volatility"] / max(volatility.get("rolling_volatility_median", 0), 1e-12)
        if relative > 2.5:
            reasons.append(f"NO-TRADE filter: rolling volatility is {relative:.1f}x its history median.")
            return _result("NO TRADE", 0, votes, reasons, stale, "Volatility extreme filter")

    if stale:
        reasons.append("NO-TRADE filter: input market data is marked stale.")
        return _result("NO TRADE", 0, votes, reasons, stale, "Stale market data")
    total_weight = sum(weight for _, _, weight, _ in votes)
    score = sum(direction * weight for _, direction, weight, _ in votes) / total_weight if total_weight else 0.0
    reasons.extend(reason for _, _, _, reason in votes)
    if len(votes) < 2 or abs(score) < 0.35:
        return _result("NO TRADE", score, votes, reasons + ["No trade: fewer than two independent nonzero components or weighted score below threshold."], stale, "Insufficient signal agreement")
    action = "PAPER BUY CALL CANDIDATE" if score > 0 else "PAPER BUY PUT CANDIDATE"
    confidence = min(0.75, 0.5 + 0.25 * abs(score))
    if not chain_is_live:
        action = "PAPER DIRECTIONAL BIAS" if score > 0 else "PAPER DIRECTIONAL BIAS"
        reasons.append("No actual option chain is available; no option contract or strike is recommended.")
    return _result(action, score, votes, reasons, stale, "Weighted research votes", confidence)


def _result(
    action: str,
    score: float,
    votes: list[tuple[str, float, float, str]],
    reasons: list[str],
    stale: bool,
    filter_reason: str,
    confidence: float | None = None,
) -> dict[str, Any]:
    return {
        "mode": "paper_only",
        "action": action,
        "score": score,
        "confidence_heuristic": confidence if confidence is not None else min(0.75, 0.5 + 0.25 * abs(score)),
        "components": [
            {"name": name, "vote": int(direction), "weight": weight}
            for name, direction, weight, _ in votes
        ],
        "reasons": reasons,
        "stale_inputs": stale,
        "filter": filter_reason,
        "caveat": "Heuristic confidence is not a calibrated probability. Educational paper research only; not financial advice or an order.",
    }
