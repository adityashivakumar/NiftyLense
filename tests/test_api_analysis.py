import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import api
from src.options import IndexOptionChainProvider


def test_analysis_endpoint_exposes_historical_probabilities_and_stale_status(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=100)
    returns = np.random.default_rng(42).normal(0, 0.01, len(dates))
    frame = pd.DataFrame({"Close": 20000 * np.exp(np.cumsum(returns))}, index=dates)
    monkeypatch.setattr(api, "_load_prices", lambda symbol, period: (frame, True))
    response = TestClient(api.app).get("/api/analysis?symbol=%5ENSEI")
    assert response.status_code == 200
    result = response.json()
    assert result["data_stale"] is True
    assert result["scenarios"]["up"]["observations"] > 0
    assert result["strike_ladder"]["strikes"]
    assert result["technical_context"]["historical_range"]["observations"] > 0
    assert result["technical_context"]["support_resistance"]["unavailable_reason"] == "High/Low fields were not supplied."
    assert "not calibrated forecasts" in result["probability_caveat"]


def test_forecast_endpoint_returns_empirical_holdout_interval(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=180)
    returns = np.random.default_rng(42).normal(0.0002, 0.01, len(dates))
    frame = pd.DataFrame({"Close": 20000 * np.exp(np.cumsum(returns))}, index=dates)
    monkeypatch.setattr(api, "_load_prices", lambda symbol, period: (frame, False))
    monkeypatch.setattr(api, "get_price_metadata", lambda symbol, period: {
        "source": "test", "cache_status": "provider_fetch", "cache_age_seconds": 0, "retrieved_at": "test"
    })
    response = TestClient(api.app).get("/api/forecast?symbol=%5ENSEI")
    assert response.status_code == 200
    result = response.json()
    forecast = result["forecast"]
    assert forecast["lower_80_percent"] < forecast["predicted_close"] < forecast["upper_80_percent"]
    assert forecast["interval_residual_observations"] == result["test_size"]
    assert "chronological holdout" in forecast["prediction_interval_method"]


def test_options_endpoint_reports_unavailable_chain_honestly(monkeypatch):
    monkeypatch.setattr(api, "OPTION_CHAIN_PROVIDER", IndexOptionChainProvider())
    response = TestClient(api.app).get("/api/options?symbol=%5ENSEI")
    assert response.status_code == 200
    chain = response.json()
    assert chain["status"] == "unavailable"
    assert chain["summary"]["implied_volatility"] is None


def test_options_endpoint_routes_non_index_tickers_to_yfinance_provider(monkeypatch):
    class FakeProvider:
        def fetch_chain(self, symbol, expiry=None, refresh=False):
            return {"status": "available", "symbol": symbol, "expiry": expiry, "refresh": refresh}

    monkeypatch.setattr(api, "YFINANCE_OPTION_PROVIDER", FakeProvider())
    response = TestClient(api.app).get("/api/options?symbol=AAPL&expiry=2026-12-18&refresh=true")
    assert response.status_code == 200
    assert response.json() == {
        "status": "available",
        "symbol": "AAPL",
        "expiry": "2026-12-18",
        "refresh": True,
    }


def test_options_endpoint_rejects_unsafe_tickers():
    response = TestClient(api.app).get("/api/options?symbol=bad%2Fticker")
    assert response.status_code == 400


def test_hypothetical_payoff_endpoint_requires_and_returns_explicit_inputs():
    response = TestClient(api.app).post(
        "/api/options/payoff",
        json={
            "spot": 100,
            "legs": [{"kind": "call", "side": "long", "strike": 100, "premium": 8}],
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "simulated"
    assert len(result["points"]) == 61
    assert "user assumptions" in result["caveat"]


def test_real_contract_payoff_uses_provider_quote_and_rejects_missing_quote(monkeypatch):
    class FakeProvider:
        def fetch_chain(self, symbol, expiry=None, refresh=False):
            return {
                "status": "available",
                "spot": 100,
                "as_of": "2026-11-26T12:00:00+00:00",
                "quote_freshness": "provider snapshot",
                "calls": [{
                    "contract_symbol": "TESTC100",
                    "kind": "call",
                    "strike": 100,
                    "bid": 4,
                    "ask": 6,
                    "last_price": 5.5,
                    "last_trade_at": "2026-11-26T11:00:00+00:00",
                    "currency": "USD",
                    "contract_size": "REGULAR",
                }],
                "puts": [],
            }

    monkeypatch.setattr(api, "YFINANCE_OPTION_PROVIDER", FakeProvider())
    response = TestClient(api.app).post("/api/options/contract-payoff", json={
        "symbol": "TEST",
        "expiry": "2026-12-18",
        "contract_symbol": "TESTC100",
    })
    assert response.status_code == 200
    result = response.json()
    assert result["legs"][0]["premium"] == 5
    assert result["premium_basis"] == "Yahoo bid/ask midpoint"
    assert result["quote_currency"] == "USD"
    assert "per underlying share/unit" in result["valuation"]
    assert "index points" not in result["valuation"]
    assert "contract TESTC100" in result["source"]
    assert "may be delayed" in result["caveat"]

    missing = TestClient(api.app).post("/api/options/contract-payoff", json={
        "symbol": "TEST",
        "expiry": "2026-12-18",
        "contract_symbol": "NOT-RETURNED",
    })
    assert missing.status_code == 422


def test_syllabus_endpoint_reports_partial_coverage_honestly():
    response = TestClient(api.app).get("/api/syllabus")
    assert response.status_code == 200
    result = response.json()
    assert len(result["modules"]) == 5
    assert len(result["labs"]) == 10
    assert any(module["status"] == "partial" for module in result["modules"])
