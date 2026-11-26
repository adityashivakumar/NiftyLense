"""Black–Scholes calculations for educational European-option analysis."""

from __future__ import annotations

import math


def _cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _pdf(value: float) -> float:
    return math.exp(-0.5 * value * value) / math.sqrt(2.0 * math.pi)


def _validate(spot: float, strike: float, years: float, volatility: float) -> None:
    if not all(math.isfinite(value) for value in (spot, strike, years, volatility)):
        raise ValueError("Pricing inputs must be finite.")
    if spot <= 0 or strike <= 0 or years <= 0 or volatility <= 0:
        raise ValueError("Spot, strike, time to expiry, and volatility must be positive.")


def price(
    spot: float,
    strike: float,
    years: float,
    volatility: float,
    kind: str,
    rate: float = 0.04,
    dividend_yield: float = 0.0,
) -> float:
    """Return a European Black–Scholes call or put value."""
    _validate(spot, strike, years, volatility)
    if kind not in {"call", "put"}:
        raise ValueError("kind must be 'call' or 'put'.")
    if not math.isfinite(rate) or not math.isfinite(dividend_yield):
        raise ValueError("Rate and dividend yield must be finite.")
    root_time = math.sqrt(years)
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility**2) * years
    ) / (volatility * root_time)
    d2 = d1 - volatility * root_time
    discounted_spot = spot * math.exp(-dividend_yield * years)
    discounted_strike = strike * math.exp(-rate * years)
    if kind == "call":
        return discounted_spot * _cdf(d1) - discounted_strike * _cdf(d2)
    return discounted_strike * _cdf(-d2) - discounted_spot * _cdf(-d1)


def greeks(
    spot: float,
    strike: float,
    years: float,
    volatility: float,
    kind: str,
    rate: float = 0.04,
    dividend_yield: float = 0.0,
) -> dict[str, float]:
    """Return delta, gamma, theta/day, vega per 1% IV, and rho per 1% rate."""
    _validate(spot, strike, years, volatility)
    if kind not in {"call", "put"}:
        raise ValueError("kind must be 'call' or 'put'.")
    root_time = math.sqrt(years)
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility**2) * years
    ) / (volatility * root_time)
    d2 = d1 - volatility * root_time
    discounted_spot = math.exp(-dividend_yield * years)
    discounted_strike = math.exp(-rate * years)
    density = _pdf(d1)
    if kind == "call":
        delta = discounted_spot * _cdf(d1)
        theta_year = (
            -spot * discounted_spot * density * volatility / (2 * root_time)
            - rate * strike * discounted_strike * _cdf(d2)
            + dividend_yield * spot * discounted_spot * _cdf(d1)
        )
        rho = strike * years * discounted_strike * _cdf(d2)
    else:
        delta = discounted_spot * (_cdf(d1) - 1)
        theta_year = (
            -spot * discounted_spot * density * volatility / (2 * root_time)
            + rate * strike * discounted_strike * _cdf(-d2)
            - dividend_yield * spot * discounted_spot * _cdf(-d1)
        )
        rho = -strike * years * discounted_strike * _cdf(-d2)
    gamma = discounted_spot * density / (spot * volatility * root_time)
    vega = spot * discounted_spot * density * root_time
    return {
        "delta": delta,
        "gamma": gamma,
        "theta_per_day": theta_year / 365,
        "vega_per_1pct": vega / 100,
        "rho_per_1pct": rho / 100,
    }


def implied_volatility(
    option_price: float,
    spot: float,
    strike: float,
    years: float,
    kind: str,
    rate: float = 0.04,
    dividend_yield: float = 0.0,
    tolerance: float = 1e-7,
    max_iterations: int = 200,
) -> float | None:
    """Solve implied volatility by bisection; return None for invalid bounds."""
    if not math.isfinite(option_price) or option_price < 0:
        raise ValueError("Option price must be finite and non-negative.")
    if kind not in {"call", "put"}:
        raise ValueError("kind must be 'call' or 'put'.")
    if not all(math.isfinite(value) for value in (spot, strike, years)) or spot <= 0 or strike <= 0 or years <= 0:
        raise ValueError("Spot, strike, and time to expiry must be finite and positive.")
    discounted_spot = spot * math.exp(-dividend_yield * years)
    discounted_strike = strike * math.exp(-rate * years)
    lower_bound = max(0.0, discounted_spot - discounted_strike) if kind == "call" else max(0.0, discounted_strike - discounted_spot)
    upper_bound = discounted_spot if kind == "call" else discounted_strike
    if option_price < lower_bound - tolerance or option_price >= upper_bound:
        return None
    low, high = 1e-6, 5.0
    for _ in range(max_iterations):
        middle = (low + high) / 2
        estimate = price(spot, strike, years, middle, kind, rate, dividend_yield)
        if abs(estimate - option_price) <= tolerance:
            return middle
        if estimate < option_price:
            low = middle
        else:
            high = middle
    return (low + high) / 2
