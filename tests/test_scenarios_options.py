import numpy as np
import pandas as pd
import pytest

from datetime import datetime, timedelta, timezone

from src.options import IndexOptionChainProvider, YFinanceOptionChainProvider
from src.scenarios import analyze_scenarios, strike_ladder


def sample_market(size=330, seed=42):
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2024-01-02", periods=size)
    returns = rng.normal(0.0002, 0.009, size)
    close = 22000 * np.exp(np.cumsum(returns))
    return pd.DataFrame({"Close": close}, index=sessions)


def test_scenario_probabilities_and_confidence_intervals_are_data_derived():
    result = analyze_scenarios(sample_market(), "^NSEI")
    scenarios = result["scenarios"]
    total = sum(scenarios[name]["probability"] for name in ("up", "down", "range"))
    assert total == pytest.approx(1.0)
    for name in ("up", "down", "range", "high_volatility"):
        estimate = scenarios[name]
        assert 0 <= estimate["confidence_low"] <= estimate["probability"] <= estimate["confidence_high"] <= 1
        assert estimate["observations"] == result["sample_window"]
    assert result["levels"]["lower_one_sigma"] < result["spot"] < result["levels"]["upper_one_sigma"]
    assert result["levels"]["expected_move_points"] > 0
    assert scenarios["up"]["observations"] <= result["aligned_observations"]
    assert "conditioned on the current volatility regime" in result["method"]


def test_scenario_probabilities_are_deterministic_for_same_data():
    prices = sample_market()
    assert analyze_scenarios(prices, "^NSEI") == analyze_scenarios(prices, "^NSEI")


def test_scenario_analysis_fails_on_short_or_bad_data():
    with pytest.raises(ValueError):
        analyze_scenarios(sample_market(25), "^NSEI")
    with pytest.raises(ValueError):
        analyze_scenarios(sample_market(), "UNKNOWN")


def test_strike_ladder_is_only_reference_and_classifies_moneyness():
    ladder = strike_ladder(22037, "^NSEI")
    assert ladder["atm_reference"] == 22050
    assert ladder["step_reference"] == 50
    assert ladder["source"].startswith("illustrative")
    assert len(ladder["strikes"]) == 7
    atm = next(row for row in ladder["strikes"] if row["strike"] == 22050)
    assert atm["call_moneyness"] == "ATM"
    assert atm["put_moneyness"] == "ATM"
    tie = strike_ladder(22025, "^NSEI")
    assert sum(row["call_moneyness"] == "ATM" for row in tie["strikes"]) == 1


def test_option_chain_provider_returns_explicit_unavailable_without_values():
    result = IndexOptionChainProvider().fetch_chain("^NSEI")
    assert result["status"] == "unavailable"
    assert result["expiry"] is None
    assert result["summary"]["put_call_ratio"] is None
    assert result["summary"]["max_pain"] is None
    assert result["summary"]["open_interest_change"] is None
    assert result["summary"]["volume_change"] is None
    assert not result["calls"] and not result["puts"]
    assert "does not expose" in result["reason"]


def _fake_yahoo_ticker(expiries=None, trade_date=None):
    class FakeTicker:
        options = expiries if expiries is not None else [(datetime.now(timezone.utc).date() + timedelta(days=14)).isoformat()]

        def history(self, **kwargs):
            return pd.DataFrame({"Close": [101.0]}, index=pd.DatetimeIndex(["2026-11-25"]))

        def option_chain(self, expiry):
            common = {
                "lastTradeDate": pd.Timestamp(trade_date or datetime.now(timezone.utc) - timedelta(minutes=5)),
                "lastPrice": 4.5,
                "bid": 4.2,
                "ask": 4.8,
                "change": 0.1,
                "percentChange": 2.0,
                "impliedVolatility": 0.25,
                "inTheMoney": False,
                "contractSize": "REGULAR",
                "currency": "USD",
            }
            calls = pd.DataFrame([
                {**common, "contractSymbol": "TESTC90", "strike": 90, "volume": 10, "openInterest": 100},
                {**common, "contractSymbol": "TESTC100", "strike": 100, "volume": 20, "openInterest": 200},
            ])
            puts = pd.DataFrame([
                {**common, "contractSymbol": "TESTP90", "strike": 90, "volume": 30, "openInterest": 300},
                {**common, "contractSymbol": "TESTP100", "strike": 100, "volume": 40, "openInterest": 100},
            ])
            return type("Chain", (), {"calls": calls, "puts": puts})()

    return FakeTicker()


def test_yfinance_provider_returns_only_real_rows_and_derives_labeled_metrics(monkeypatch):
    provider = YFinanceOptionChainProvider()
    ticker = _fake_yahoo_ticker()
    monkeypatch.setattr(provider, "_get_ticker", lambda symbol: ticker)
    result = provider.fetch_chain("TEST", refresh=True)
    assert result["status"] == "available"
    assert result["spot"] == 101
    assert result["summary"]["put_call_ratio"] == pytest.approx(400 / 300)
    assert result["summary"]["open_interest"] == 700
    assert result["summary"]["volume"] == 100
    assert result["summary"]["open_interest_change"] is None
    assert result["summary"]["volume_change"] is None
    assert result["calls"][0]["contract_symbol"].startswith("TESTC")
    assert result["calls"][0]["greeks"]["delta"] > 0
    assert "Derived Black–Scholes" in result["greeks_method"]
    assert result["quote_freshness"].startswith("Recent contract")


def test_yfinance_provider_marks_missing_expiries_and_stale_contract_trades(monkeypatch):
    provider = YFinanceOptionChainProvider()
    monkeypatch.setattr(provider, "_get_ticker", lambda symbol: _fake_yahoo_ticker(expiries=[]))
    missing = provider.fetch_chain("RELIANCE.NS", refresh=True)
    assert missing["status"] == "unavailable"
    assert missing["available_expiries"] == []
    assert missing["calls"] == []

    provider = YFinanceOptionChainProvider()
    old_trade = datetime.now(timezone.utc) - timedelta(days=4)
    monkeypatch.setattr(provider, "_get_ticker", lambda symbol: _fake_yahoo_ticker(trade_date=old_trade))
    stale = provider.fetch_chain("TEST", refresh=True)
    assert stale["status"] == "available"
    assert stale["latest_contract_trade_age_hours"] > 24
    assert "older than 24 hours" in stale["quote_freshness"]


def test_yfinance_provider_rejects_unknown_expiry_and_unsafe_ticker(monkeypatch):
    provider = YFinanceOptionChainProvider()
    ticker = _fake_yahoo_ticker()
    monkeypatch.setattr(provider, "_get_ticker", lambda symbol: ticker)
    result = provider.fetch_chain("TEST", expiry="1900-01-01", refresh=True)
    assert result["status"] == "unavailable"
    assert result["available_expiries"] == ticker.options
    with pytest.raises(ValueError, match="Ticker"):
        provider.fetch_chain("bad/ticker")


def test_yfinance_provider_exposes_cache_age_and_refresh_bypass(monkeypatch):
    provider = YFinanceOptionChainProvider()
    ticker = _fake_yahoo_ticker()
    calls = {"count": 0}

    def get_ticker(symbol):
        calls["count"] += 1
        return ticker

    monkeypatch.setattr(provider, "_get_ticker", get_ticker)
    provider.fetch_chain("TEST")
    cached = provider.fetch_chain("TEST")
    assert calls["count"] == 1
    assert cached["cache_status"] == "fresh_process_cache"
    assert cached["cache_age_seconds"] >= 0
    provider.fetch_chain("TEST", refresh=True)
    assert calls["count"] == 2
