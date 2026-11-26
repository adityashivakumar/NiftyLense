"""Options provider boundaries and payoff calculations."""

from __future__ import annotations

import math
import numpy as np
import re
import threading
import time
from datetime import datetime, timezone


class OptionChainUnavailable(RuntimeError):
    """Raised when a supported live option-chain source is unavailable."""


class IndexOptionChainProvider:
    """Boundary for legitimate index-option providers.

    Yahoo Finance/yfinance does not expose a usable NSE Nifty/Bank Nifty index
    option chain through these index tickers. This adapter intentionally does
    not infer premiums, open interest, expiry, IV, PCR, or max pain from prices.
    """

    provider_name = "Yahoo Finance via yfinance"

    def fetch_chain(self, symbol: str) -> dict:
        if symbol not in {"^NSEI", "^NSEBANK"}:
            raise ValueError("Unsupported index for option-chain lookup.")
        return {
            "status": "unavailable",
            "provider": self.provider_name,
            "symbol": symbol,
            "expiry": None,
            "as_of": None,
            "delay_status": "not available",
            "reason": (
                "Yahoo Finance does not expose a usable NSE index option chain "
                "for this index ticker. No premiums, expiry, open interest or "
                "changes, volume or changes, IV, PCR, or max-pain value are "
                "estimated or fabricated."
            ),
            "calls": [],
            "puts": [],
            "summary": {
                "put_call_ratio": None,
                "max_pain": None,
                "implied_volatility": None,
                "open_interest": None,
                "open_interest_change": None,
                "volume": None,
                "volume_change": None,
            },
        }


def _finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _black_scholes_greeks(
    spot: float,
    strike: float,
    years: float,
    volatility: float,
    kind: str,
    risk_free_rate: float = 0.04,
) -> dict[str, float] | None:
    """Approximate European Greeks; not an exchange-provided field."""
    if spot <= 0 or strike <= 0 or years <= 0 or volatility <= 0:
        return None
    root_time = math.sqrt(years)
    d1 = (math.log(spot / strike) + (risk_free_rate + 0.5 * volatility**2) * years) / (volatility * root_time)
    d2 = d1 - volatility * root_time
    cdf_d1 = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    cdf_d2 = 0.5 * (1 + math.erf(d2 / math.sqrt(2)))
    cdf_minus_d1 = 1 - cdf_d1
    cdf_minus_d2 = 1 - cdf_d2
    density = math.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
    discount = math.exp(-risk_free_rate * years)
    if kind == "call":
        delta = cdf_d1
        theta_year = -(spot * density * volatility / (2 * root_time)) - risk_free_rate * strike * discount * cdf_d2
    else:
        delta = cdf_d1 - 1
        theta_year = -(spot * density * volatility / (2 * root_time)) + risk_free_rate * strike * discount * cdf_minus_d2
    gamma = density / (spot * volatility * root_time)
    vega_per_one_volatility = spot * density * root_time
    return {
        "delta": delta,
        "gamma": gamma,
        "theta_per_calendar_day": theta_year / 365,
        "vega_per_1pct_volatility": vega_per_one_volatility / 100,
    }


class YFinanceOptionChainProvider:
    """Fetch actual Yahoo-listed contracts; never synthesize missing chains."""

    provider_name = "Yahoo Finance via yfinance"
    _ticker_pattern = re.compile(r"^[A-Za-z0-9^=.-]{1,32}$")

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cache: dict[tuple[str, str | None], tuple[float, dict]] = {}

    def _remember(self, key: tuple[str, str | None], result: dict) -> dict:
        with self._lock:
            self._cache[key] = (time.monotonic(), result)
        return result

    def _get_ticker(self, symbol: str):
        import yfinance as yf

        return yf.Ticker(symbol)

    @staticmethod
    def _retry(operation):
        error = None
        for attempt in range(3):
            try:
                return operation()
            except Exception as exc:
                error = exc
                if attempt < 2:
                    time.sleep(0.2 * (attempt + 1))
        if error is not None:
            raise error
        raise RuntimeError("Yahoo request retry did not execute.")

    @staticmethod
    def _unavailable(symbol: str, reason: str, expiries: list[str] | None = None) -> dict:
        return {
            "status": "unavailable",
            "provider": YFinanceOptionChainProvider.provider_name,
            "symbol": symbol,
            "expiry": None,
            "available_expiries": expiries or [],
            "as_of": datetime.now(timezone.utc).isoformat(),
            "cache_status": "provider_fetch",
            "cache_age_seconds": 0.0,
            "delay_status": "not verified",
            "reason": reason,
            "spot": None,
            "calls": [],
            "puts": [],
            "summary": {
                "put_call_ratio": None,
                "max_pain": None,
                "implied_volatility": None,
                "open_interest": None,
                "call_open_interest": None,
                "put_open_interest": None,
                "open_interest_change": None,
                "volume": None,
                "volume_change": None,
            },
        }

    @staticmethod
    def _last_trade_value(value: object) -> tuple[str | None, float | None]:
        if value is None:
            return None, None
        try:
            stamp = value.to_pydatetime() if hasattr(value, "to_pydatetime") else datetime.fromisoformat(str(value))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            age_hours = max(0.0, (datetime.now(timezone.utc) - stamp.astimezone(timezone.utc)).total_seconds() / 3600)
            return stamp.astimezone(timezone.utc).isoformat(), age_hours
        except (TypeError, ValueError, OverflowError):
            return None, None

    def fetch_chain(self, symbol: str, expiry: str | None = None, refresh: bool = False) -> dict:
        symbol = symbol.strip()
        if not self._ticker_pattern.fullmatch(symbol):
            raise ValueError("Ticker must contain only letters, numbers, '.', '^', '=', or '-' (max 32 characters).")
        key = (symbol.upper(), expiry)
        with self._lock:
            cached = self._cache.get(key)
            if not refresh and cached and time.monotonic() - cached[0] < 300:
                result = dict(cached[1])
                result["cache_status"] = "fresh_process_cache"
                result["cache_age_seconds"] = max(0.0, time.monotonic() - cached[0])
                return result
        try:
            ticker = self._get_ticker(symbol)
            expiries = [str(value) for value in self._retry(lambda: ticker.options)]
            if not expiries:
                return self._remember(
                    key,
                    self._unavailable(
                        symbol,
                        "Yahoo Finance returned no option expiries for this ticker. No chain values are inferred.",
                    ),
                )
            selected_expiry = expiry or expiries[0]
            if selected_expiry not in expiries:
                result = self._unavailable(
                    symbol,
                    "Requested expiry is not in the current Yahoo Finance expiry list.",
                    expiries,
                )
                return result
            history = self._retry(lambda: ticker.history(period="5d", interval="1d", auto_adjust=False))
            if history.empty or "Close" not in history:
                return self._remember(
                    key,
                    self._unavailable(symbol, "Underlying daily close is unavailable from Yahoo Finance.", expiries),
                )
            spot = _finite_number(history["Close"].dropna().iloc[-1])
            if spot is None or spot <= 0:
                return self._remember(
                    key,
                    self._unavailable(symbol, "Underlying close was missing or invalid.", expiries),
                )
            chain = self._retry(lambda: ticker.option_chain(selected_expiry))
            calls_frame, puts_frame = chain.calls.copy(), chain.puts.copy()
            if calls_frame.empty and puts_frame.empty:
                return self._remember(
                    key,
                    self._unavailable(
                        symbol,
                        "Yahoo Finance returned an empty option chain for the selected expiry.",
                        expiries,
                    ),
                )

            expiry_date = datetime.strptime(selected_expiry, "%Y-%m-%d").date()
            remaining_days = max((expiry_date - datetime.now(timezone.utc).date()).days, 0.5)
            years = remaining_days / 365

            def rows(frame, kind: str) -> list[dict]:
                output = []
                for record in frame.to_dict(orient="records"):
                    strike = _finite_number(record.get("strike"))
                    if strike is None or strike <= 0:
                        continue
                    iv = _finite_number(record.get("impliedVolatility"))
                    trade_at, age_hours = self._last_trade_value(record.get("lastTradeDate"))
                    greeks = _black_scholes_greeks(spot, strike, years, iv, kind) if iv and iv > 0 else None
                    output.append({
                        "contract_symbol": str(record.get("contractSymbol") or ""),
                        "kind": kind,
                        "strike": strike,
                        "last_price": _finite_number(record.get("lastPrice")),
                        "bid": _finite_number(record.get("bid")),
                        "ask": _finite_number(record.get("ask")),
                        "volume": _finite_number(record.get("volume")),
                        "open_interest": _finite_number(record.get("openInterest")),
                        "implied_volatility": iv,
                        "contract_size": str(record.get("contractSize") or ""),
                        "currency": str(record.get("currency") or ""),
                        "last_trade_at": trade_at,
                        "last_trade_age_hours": age_hours,
                        "in_the_money": bool(record.get("inTheMoney", False)),
                        "greeks": greeks,
                    })
                return output

            calls, puts = rows(calls_frame, "call"), rows(puts_frame, "put")
            all_strikes = sorted({row["strike"] for row in calls + puts})
            selected_strikes = set(sorted(all_strikes, key=lambda value: abs(value - spot))[:11])
            calls_near = [row for row in calls if row["strike"] in selected_strikes]
            puts_near = [row for row in puts if row["strike"] in selected_strikes]
            atm_strike = min(all_strikes, key=lambda value: abs(value - spot)) if all_strikes else None
            top_calls = sorted(
                (row for row in calls if row.get("open_interest") is not None),
                key=lambda row: row["open_interest"],
                reverse=True,
            )[:3]
            top_puts = sorted(
                (row for row in puts if row.get("open_interest") is not None),
                key=lambda row: row["open_interest"],
                reverse=True,
            )[:3]
            total_call_oi = sum(row["open_interest"] or 0 for row in calls)
            total_put_oi = sum(row["open_interest"] or 0 for row in puts)
            total_oi = total_call_oi + total_put_oi
            call_volume = sum(row["volume"] or 0 for row in calls)
            put_volume = sum(row["volume"] or 0 for row in puts)
            iv_values = [
                (row["implied_volatility"], row["open_interest"] or 0)
                for row in calls + puts
                if row["implied_volatility"] is not None
            ]
            iv_weight = sum(weight for _, weight in iv_values)
            average_iv = (
                sum(value * weight for value, weight in iv_values) / iv_weight
                if iv_weight > 0 else (sum(value for value, _ in iv_values) / len(iv_values) if iv_values else None)
            )
            max_pain = None
            if all_strikes and total_oi > 0:
                max_pain = min(
                    all_strikes,
                    key=lambda candidate: sum(
                        max(candidate - row["strike"], 0) * (row["open_interest"] or 0)
                        for row in calls
                    ) + sum(
                        max(row["strike"] - candidate, 0) * (row["open_interest"] or 0)
                        for row in puts
                    ),
                )
            latest_trade_age = min(
                (row["last_trade_age_hours"] for row in calls + puts if row["last_trade_age_hours"] is not None),
                default=None,
            )
            now = datetime.now(timezone.utc).isoformat()
            result = {
                "status": "available" if calls_near or puts_near else "unavailable",
                "provider": self.provider_name,
                "symbol": symbol,
                "expiry": selected_expiry,
                "available_expiries": expiries,
                "as_of": now,
                "spot": spot,
                "spot_as_of": str(history.index[-1]),
                "delay_status": "Yahoo may delay quotes; each contract's last-trade time is reported where available.",
                "latest_contract_trade_age_hours": latest_trade_age,
                "quote_freshness": (
                    "No contract trade timestamps were provided."
                    if latest_trade_age is None
                    else "Latest contract trade timestamp is older than 24 hours; chain snapshot may be stale."
                    if latest_trade_age > 24
                    else "Recent contract trade timestamp observed; Yahoo quote delay and underlying timestamp still apply."
                ),
                "cache_status": "provider_fetch",
                "cache_age_seconds": 0.0,
                "reason": (
                    "Actual Yahoo option contracts. Aggregates use the full expiry chain; displayed contracts are the "
                    "11 listed strikes nearest the underlying close. OI/volume changes are unavailable because this "
                    "response does not provide a prior comparable snapshot."
                ),
                "greeks_method": (
                    "Derived Black–Scholes European approximation using Yahoo IV, last daily underlying close, "
                    "calendar days to expiry, 4% continuously compounded risk-free rate, and zero dividends. "
                    "Not provider Greeks; American exercise, discrete dividends, stale inputs, and market microstructure are omitted."
                ),
                "calls": calls_near,
                "puts": puts_near,
                "summary": {
                    "put_call_ratio": total_put_oi / total_call_oi if total_call_oi > 0 else None,
                    "max_pain": max_pain,
                    "implied_volatility": average_iv,
                    "open_interest": total_oi,
                    "call_open_interest": total_call_oi,
                    "put_open_interest": total_put_oi,
                    "open_interest_change": None,
                    "volume": call_volume + put_volume,
                    "call_volume": call_volume,
                    "put_volume": put_volume,
                    "volume_change": None,
                    "atm_strike": atm_strike,
                    "top_call_oi": [
                        {"strike": row["strike"], "open_interest": row["open_interest"]}
                        for row in top_calls
                    ],
                    "top_put_oi": [
                        {"strike": row["strike"], "open_interest": row["open_interest"]}
                        for row in top_puts
                    ],
                    "max_pain_method": "Listed strikes minimizing aggregate intrinsic payout weighted by current open interest; descriptive only.",
                    "iv_method": "Open-interest-weighted mean of reported contract IVs (unweighted fallback when OI is zero).",
                },
            }
            if result["status"] == "unavailable":
                result["reason"] = "No valid contract strikes were returned for the requested expiry."
            return self._remember(key, result)
        except Exception as exc:
            return self._unavailable(symbol, f"Yahoo Finance option data request failed: {type(exc).__name__}: {exc}")


def calculate_expiry_payoff(
    spot: float,
    legs: list[dict],
    points: int = 61,
    range_fraction: float = 0.20,
) -> dict:
    """Calculate an educational intrinsic-value payoff from explicit user inputs."""
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("Spot reference must be finite and positive.")
    if not 1 <= len(legs) <= 4:
        raise ValueError("Provide between one and four hypothetical option legs.")
    if not 21 <= points <= 201 or points % 2 == 0:
        raise ValueError("Payoff chart points must be an odd number from 21 to 201.")
    if not np.isfinite(range_fraction) or not 0 < range_fraction <= 0.5:
        raise ValueError("Chart range fraction must be greater than zero and at most 0.5.")

    normalized = []
    for leg in legs:
        kind = leg.get("kind")
        side = leg.get("side")
        strike = leg.get("strike")
        premium = leg.get("premium")
        quantity = leg.get("quantity", 1)
        if kind not in {"call", "put"} or side not in {"long", "short"}:
            raise ValueError("Each leg must specify kind call/put and side long/short.")
        if not np.isfinite(strike) or strike <= 0:
            raise ValueError("Every strike must be finite and positive.")
        if not np.isfinite(premium) or premium < 0:
            raise ValueError("Every assumed premium must be finite and non-negative.")
        if not isinstance(quantity, int) or quantity < 1 or quantity > 100:
            raise ValueError("Quantity must be an integer from 1 to 100.")
        normalized.append({
            "kind": kind,
            "side": side,
            "strike": float(strike),
            "premium": float(premium),
            "quantity": quantity,
        })

    underlying = np.linspace(spot * (1 - range_fraction), spot * (1 + range_fraction), points)
    payoff = np.zeros(points, dtype=float)
    for leg in normalized:
        intrinsic = (
            np.maximum(underlying - leg["strike"], 0)
            if leg["kind"] == "call"
            else np.maximum(leg["strike"] - underlying, 0)
        )
        direction = 1 if leg["side"] == "long" else -1
        payoff += direction * (intrinsic - leg["premium"]) * leg["quantity"]

    zero_mask = np.isclose(payoff, 0, atol=1e-10, rtol=0)
    zero_indices = np.flatnonzero(zero_mask)
    break_even_regions = []
    break_evens = []
    if len(zero_indices):
        groups = np.split(zero_indices, np.flatnonzero(np.diff(zero_indices) > 1) + 1)
        for group in groups:
            if len(group) == 1:
                break_evens.append(float(underlying[group[0]]))
            else:
                break_even_regions.append({
                    "lower": float(underlying[group[0]]),
                    "upper": float(underlying[group[-1]]),
                })
    for index in range(len(underlying) - 1):
        if zero_mask[index] or zero_mask[index + 1]:
            continue
        if payoff[index] * payoff[index + 1] < 0:
            fraction = -payoff[index] / (payoff[index + 1] - payoff[index])
            break_evens.append(float(underlying[index] + fraction * (underlying[index + 1] - underlying[index])))

    return {
        "status": "simulated",
        "source": "user-entered spot, strikes, and assumed premiums",
        "valuation": "expiration intrinsic value less/plus assumed premium; index points, unit multiplier",
        "spot_reference": float(spot),
        "legs": normalized,
        "points": [
            {"underlying_at_expiry": float(price), "profit_loss_points": float(value)}
            for price, value in zip(underlying, payoff)
        ],
        "break_even_within_displayed_range": break_evens,
        "break_even_regions": break_even_regions,
        "best_case_within_displayed_range": float(payoff.max()),
        "worst_case_within_displayed_range": float(payoff.min()),
        "range_fraction": float(range_fraction),
        "caveat": (
            "Illustrative payoff only. Premiums are user assumptions, not market quotes; "
            "assumes expiration intrinsic value and no time value; does not include expiry date, "
            "lot size, fees, taxes, slippage, early exercise, or margin. "
            "Displayed best/worst outcomes are limited to the selected chart range and are not trade advice."
        ),
    }
