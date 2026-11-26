"""Data-gated option candidate selection using only verified chain contracts."""

from __future__ import annotations

from typing import Any


def select_contract(
    chain: dict[str, Any],
    direction: str,
    risk_budget: float,
    expected_move: float,
    target: float | None = None,
    stop: float | None = None,
    desired_abs_delta: float = 0.4,
) -> dict[str, Any]:
    """Select an educational paper candidate; return no-candidate on missing data."""
    if direction not in {"up", "down"}:
        raise ValueError("direction must be up or down.")
    if risk_budget <= 0 or expected_move <= 0 or not 0 < desired_abs_delta < 1:
        raise ValueError("Risk budget, expected move, and desired delta must be positive.")
    if chain.get("status") != "available":
        return {"status": "no_candidate", "reason": "No current real option chain is available."}
    kind = "call" if direction == "up" else "put"
    rows = chain.get("calls" if kind == "call" else "puts", [])
    eligible = [
        row for row in rows
        if isinstance(row.get("greeks"), dict)
        and row.get("last_price") is not None
        and row["last_price"] > 0
        and isinstance(row.get("implied_volatility"), (int, float))
        and row["implied_volatility"] > 0
        and abs(row["greeks"].get("delta", 0)) > 0
        and abs(row["greeks"].get("delta", 0)) < 1
        and abs(row["greeks"]["delta"]) <= (0.55 if desired_abs_delta <= 0.45 else 0.7)
        and row["last_price"] <= risk_budget
    ]
    if not eligible:
        return {
            "status": "no_candidate",
            "reason": "No returned real contract satisfies the delta and premium risk-budget filters.",
        }
    selected = min(eligible, key=lambda row: abs(abs(row["greeks"]["delta"]) - desired_abs_delta))
    return {
        "status": "paper_candidate",
        "kind": kind,
        "contract_symbol": selected.get("contract_symbol"),
        "expiry": chain.get("expiry"),
        "strike": selected["strike"],
        "premium_reference": selected["last_price"],
        "premium_basis": "Yahoo last trade; may be delayed or stale",
        "delta": selected["greeks"]["delta"],
        "implied_volatility": selected.get("implied_volatility"),
        "expected_move": expected_move,
        "target_reference": target,
        "stop_reference": stop,
        "max_loss_per_unit_before_costs": selected["last_price"],
        "risk_budget": risk_budget,
        "warning": "Paper-trading candidate only; not a recommendation, live quote guarantee, or order.",
    }
