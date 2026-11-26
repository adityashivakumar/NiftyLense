"""Transparent configurable assumptions for virtual execution costs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    brokerage_per_order: float = 20.0
    exchange_fee_rate: float = 0.0005
    slippage_rate: float = 0.0005

    def estimate(self, notional: float, orders: int = 1) -> float:
        if notional < 0 or orders < 0:
            raise ValueError("Notional and order count must be non-negative.")
        return orders * self.brokerage_per_order + notional * (self.exchange_fee_rate + self.slippage_rate)
