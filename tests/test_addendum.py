from __future__ import annotations

from datetime import datetime
import math
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import api
from src.alerts.anomaly import detect_anomalies
from src.levels.support_resistance import analyze_support_resistance
from src.live.market_feed import get_live_snapshot
from src.live.scheduler import market_session_state, validate_poll_interval
from src.options.chain import list_snapshots, load_snapshot, save_snapshot
from src.options.pricing import greeks, implied_volatility, price
from src.signals.engine import build_signal
from src.trading.backtest import walk_forward_backtest
from src.trading.costs import CostModel
from src.trading.paper_broker import PaperBroker
from src.volatility import forecast_volatility


def sample_prices(count: int = 320, seed: int = 44) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2023-01-02", periods=count)
    returns = rng.normal(0.0003, 0.009, count)
    close = 20000 * np.exp(np.cumsum(returns))
    spread = rng.uniform(10, 90, count)
    return pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.001, count)),
        "High": close + spread,
        "Low": close - spread,
        "Close": close,
        "Volume": rng.integers(10_000, 30_000, count),
    }, index=index)


def test_black_scholes_put_call_parity_greeks_and_iv_round_trip():
    spot, strike, years, sigma, rate = 100.0, 105.0, 0.4, 0.32, 0.03
    call = price(spot, strike, years, sigma, "call", rate)
    put = price(spot, strike, years, sigma, "put", rate)
    assert math.isclose(call - put, spot - strike * math.exp(-rate * years), rel_tol=1e-10)
    delta = greeks(spot, strike, years, sigma, "call", rate)["delta"]
    assert 0 < delta < 1
    assert math.isclose(implied_volatility(call, spot, strike, years, "call", rate), sigma, abs_tol=2e-6)
    assert implied_volatility(0.0, 200, 100, years, "call", rate) is None


def test_support_resistance_uses_only_available_option_open_interest():
    frame = sample_prices(80)
    missing = analyze_support_resistance(frame, {"status": "replay", "calls": [], "puts": []})
    assert missing["option_levels_status"] == "unavailable"
    chain = {
        "status": "available",
        "expiry": "2027-01-01",
        "provider": "verified test provider",
        "calls": [{"strike": 20500, "open_interest": 300}],
        "puts": [{"strike": 19800, "open_interest": 500}],
    }
    result = analyze_support_resistance(frame, chain)
    assert result["option_levels_status"] == "available"
    assert any("top Put OI rank 1" in item["sources"] for item in result["levels"])
    assert all(item["strength"] > 0 for item in result["levels"])


def test_rolling_volatility_is_past_only_and_reports_expected_move():
    frame = sample_prices(100)
    first = forecast_volatility(frame, window=20, horizon=3)
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("Close")] *= 4
    second = forecast_volatility(changed, window=20, horizon=3)
    assert first["upper_range"] != second["upper_range"]
    assert first["lower_range"] < first["spot"] < first["upper_range"]
    assert first["horizon_sessions"] == 3


def test_signal_abstains_on_stale_data_and_insufficient_agreement():
    technical = {"indicators": {"rsi_14": 50, "macd_histogram": 0}}
    levels = {"spot": 100, "levels": []}
    stale = build_signal(0.01, 0.7, levels, technical, stale=True)
    assert stale["action"] == "NO TRADE"
    assert stale["filter"] == "Stale market data"
    no_agreement = build_signal(0.01, 0.4, levels, technical)
    assert no_agreement["action"] == "NO TRADE"
    assert "not a calibrated probability" in no_agreement["caveat"]


def test_anomaly_detection_compares_latest_return_to_prior_only():
    frame = sample_prices(100)
    baseline = detect_anomalies(frame)
    frame.loc[frame.index[-1], "Close"] = frame["Close"].iloc[-2] * math.exp(0.2)
    result = detect_anomalies(frame)
    assert result["as_of"] == frame.index[-1].strftime("%Y-%m-%d")
    assert result["status"] == "alerts"
    assert any(item["type"] == "return_shock" for item in result["alerts"])
    assert baseline["status"] in {"normal", "alerts"}


def test_snapshot_replay_is_marked_stale_and_rejects_unknown_file(tmp_path):
    chain = {
        "status": "available",
        "symbol": "TEST",
        "expiry": "2027-01-01",
        "as_of": "2026-12-01T10:00:00+00:00",
        "calls": [],
        "puts": [],
    }
    saved = save_snapshot("TEST", chain, tmp_path)
    assert saved is not None
    assert len(list_snapshots("TEST", tmp_path)) == 1
    replay = load_snapshot("TEST", saved.name, tmp_path)
    assert replay["status"] == "replay"
    assert replay["data_status"] == "stale_replay"
    assert "not live" in replay["quote_freshness"]
    try:
        load_snapshot("TEST", "other.json", tmp_path)
    except ValueError as exc:
        assert "does not belong" in str(exc)
    else:
        raise AssertionError("A path outside the ticker snapshot list was accepted.")


def test_snapshot_comparison_reports_only_matched_prior_provider_values(monkeypatch):
    previous = {
        "status": "replay",
        "summary": {"open_interest": 1000, "volume": 500},
        "calls": [{"contract_symbol": "TESTC", "open_interest": 600, "volume": 300}],
        "puts": [{"contract_symbol": "TESTP", "open_interest": 400, "volume": 200}],
    }
    monkeypatch.setattr(api, "list_snapshots", lambda symbol: [{
        "file": "prior.json", "expiry": "2027-01-01", "as_of": "2026-12-01T10:00:00+00:00",
    }])
    monkeypatch.setattr(api, "load_snapshot", lambda symbol, filename: previous)
    current = {
        "status": "available",
        "expiry": "2027-01-01",
        "as_of": "2026-12-01T11:00:00+00:00",
        "summary": {"open_interest": 1080, "volume": 630},
        "calls": [{"contract_symbol": "TESTC", "open_interest": 650, "volume": 380}],
        "puts": [{"contract_symbol": "TESTP", "open_interest": 430, "volume": 250}],
    }
    result = api._attach_option_snapshot_changes("TEST", current)
    assert result["summary"]["open_interest_change"] == 80
    assert result["summary"]["volume_change"] == 130
    assert result["snapshot_change"]["status"] == "available"
    assert result["snapshot_change"]["contracts"][0]["open_interest_change"] == 50
    assert result["snapshot_change"]["contracts"][0]["volume_change"] == 80


def test_paper_broker_sizes_by_risk_costs_and_closes_at_stop(tmp_path):
    broker = PaperBroker(tmp_path / "paper.db", costs=CostModel(2, 0.001, 0.001))
    opened = broker.open_position("^NSEI", "long", 1000, 990, 1030, "Test paper thesis", now=datetime(2026, 1, 2))
    assert opened["quantity"] == 99
    assert opened["entry_cost"] > 0
    closed = broker.mark_positions({
        "^NSEI": {"price": 989, "timestamp": "2026-01-05T10:00:00+05:30"}
    })[0]
    assert closed["status"] == "closed"
    assert closed["close_reason"] == "stop_loss"
    assert closed["net_pnl"] < 0
    assert broker.portfolio()["mode"] == "paper_only"


def test_walk_forward_backtest_returns_chronological_out_of_sample_equity():
    result = walk_forward_backtest(sample_prices(180), min_history=20)
    assert result["out_of_sample_start"] < result["out_of_sample_end"]
    assert result["observations"] == len(result["equity_curve"])
    assert result["equity_curve"][0]["date"] == result["out_of_sample_start"]
    assert 0 <= result["win_rate"] <= 1
    assert "signal at t held for t+1" in result["method"]


def test_live_market_session_policy_bounds_polling_and_closed_fallback(monkeypatch, tmp_path):
    assert validate_poll_interval(60) == 60
    assert validate_poll_interval(300) == 300
    try:
        validate_poll_interval(30)
    except ValueError:
        pass
    else:
        raise AssertionError("An out-of-policy polling cadence was accepted.")
    closed = market_session_state(datetime(2026, 6, 20, 12, 0))
    assert closed["is_open"] is False
    monkeypatch.setattr("src.live.market_feed.market_session_state", lambda now=None: closed)
    monkeypatch.setattr(
        "src.live.market_feed._daily_fallback",
        lambda symbol, state, reason=None: {"symbol": symbol, "status": "daily_only", "provider_error": reason},
    )
    result = get_live_snapshot("^NSEI", now=datetime(2026, 6, 20, 12, 0), cache_dir=tmp_path)
    assert result["status"] == "daily_only"


def test_live_intraday_provider_error_falls_back_honestly(monkeypatch, tmp_path):
    local_now = datetime(2026, 6, 22, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    monkeypatch.setattr("src.live.market_feed.market_session_state", lambda now=None: {"is_open": True})

    class FailedTicker:
        def history(self, **kwargs):
            raise RuntimeError("upstream unavailable")

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=lambda symbol: FailedTicker()))
    monkeypatch.setattr(
        "src.live.market_feed._daily_fallback",
        lambda symbol, state, reason=None: {
            "symbol": symbol, "status": "unavailable", "provider_error": reason,
        },
    )
    result = get_live_snapshot("^NSEI", now=local_now, cache_dir=tmp_path)
    assert result["status"] == "unavailable"
    assert "upstream unavailable" in result["provider_error"]


def test_api_addendum_routes_use_current_data_and_report_missing_chain(monkeypatch):
    frame = sample_prices(320)
    monkeypatch.setattr(api, "_load_prices", lambda symbol, period, refresh=False: (frame, False))
    monkeypatch.setattr(api, "get_price_metadata", lambda symbol, period: {
        "source": "Yahoo Finance test fixture", "cache_status": "provider_fetch",
        "cache_age_seconds": 0, "retrieved_at": "2026-12-01T10:00:00+00:00",
    })
    monkeypatch.setattr(api, "get_live_snapshot", lambda symbol, interval: {
        "symbol": symbol, "status": "daily_only", "price": float(frame["Close"].iloc[-1]),
        "timestamp": frame.index[-1].strftime("%Y-%m-%d"), "warning": "daily only",
    })
    client = TestClient(api.app)
    assert client.get("/api/live?symbol=%5ENSEI").json()["status"] == "daily_only"
    assert client.get("/api/live/status").status_code == 200
    assert client.get("/api/levels?symbol=%5ENSEI").json()["option_levels_status"] == "unavailable"
    assert client.get("/api/volatility?symbol=%5ENSEI").json()["status"] == "estimated"
    assert client.get("/api/alerts?symbol=%5ENSEI").status_code == 200
    signal_response = client.get("/api/signal?symbol=%5ENSEI")
    assert signal_response.status_code == 200
    signal_data = signal_response.json()
    assert signal_data["option_chain_status"] == "unavailable"
    assert signal_data["paper_trading_only"] is True
    assert client.get("/api/backtest?symbol=%5ENSEI").json()["status"] == "evaluated"


def test_paper_api_opens_and_closes_only_virtual_positions(monkeypatch, tmp_path):
    frame = sample_prices(40)
    broker = PaperBroker(tmp_path / "api-paper.db")
    monkeypatch.setattr(api, "PAPER_BROKER", broker)
    monkeypatch.setattr(api, "get_live_snapshot", lambda symbol, interval: {
        "symbol": symbol, "status": "daily_only", "provider_interval": "1d",
        "price": float(frame["Close"].iloc[-1]), "timestamp": frame.index[-1].strftime("%Y-%m-%d"),
    })
    client = TestClient(api.app)
    entry = float(frame["Close"].iloc[-1])
    opened = client.post("/api/paper/open", json={
        "symbol": "^NSEI", "side": "long", "stop_price": entry - 100,
        "target_price": entry + 100, "reason": "Synthetic test evidence",
    })
    assert opened.status_code == 200
    assert opened.json()["paper_only"] is True
    closed = client.post("/api/paper/close", json={
        "trade_id": opened.json()["id"], "reason": "Test close",
    })
    assert closed.status_code == 200
    assert closed.json()["status"] == "closed"
    assert client.get("/api/paper/portfolio").json()["mode"] == "paper_only"


def test_paper_api_rejects_stale_bar_for_opening(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "PAPER_BROKER", PaperBroker(tmp_path / "stale-paper.db"))
    monkeypatch.setattr(api, "get_live_snapshot", lambda symbol, interval: {
        "status": "stale_daily_fallback", "price": 20000,
    })
    response = TestClient(api.app).post("/api/paper/open", json={
        "symbol": "^NSEI", "side": "long", "stop_price": 19900,
        "target_price": 20200, "reason": "Synthetic test evidence",
    })
    assert response.status_code == 503
    assert "stale cache cannot open" in response.json()["detail"]


def test_snapshot_option_api_returns_explicit_stale_replay(monkeypatch):
    monkeypatch.setattr(api, "load_snapshot", lambda symbol, snapshot: {
        "symbol": symbol, "status": "replay", "data_status": "stale_replay",
        "quote_freshness": "Historical replay; not live",
    })
    result = TestClient(api.app).get("/api/options?symbol=AAPL&replay=true").json()
    assert result["data_status"] == "stale_replay"


def test_strike_selector_requires_real_chain_rows_iv_delta_and_budget(monkeypatch):
    class Provider:
        def fetch_chain(self, symbol, expiry=None, refresh=False):
            return {
                "status": "available",
                "provider": "Yahoo Finance via yfinance",
                "symbol": symbol,
                "expiry": "2027-01-15",
                "as_of": "2026-12-01T10:00:00+00:00",
                "spot": 100.0,
                "quote_freshness": "provider quote timestamp",
                "summary": {"implied_volatility": 0.25},
                "calls": [{
                    "contract_symbol": "TESTC100",
                    "strike": 100.0,
                    "last_price": 5.0,
                    "implied_volatility": 0.25,
                    "currency": "USD",
                    "greeks": {"delta": 0.4},
                }],
                "puts": [],
            }

    monkeypatch.setattr(api, "YFINANCE_OPTION_PROVIDER", Provider())
    monkeypatch.setattr(api, "_attach_option_snapshot_changes", lambda symbol, chain: chain)
    monkeypatch.setattr(api, "save_snapshot", lambda symbol, chain: None)
    response = TestClient(api.app).get("/api/options/strike-selection", params={
        "symbol": "TEST", "direction": "up", "risk_budget": 20,
    })
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "paper_candidate"
    assert result["contract_symbol"] == "TESTC100"
    assert result["quote_currency"] == "USD"
    assert result["paper_only"] is True
    assert result["target_reference"] > result["underlying_spot"]
