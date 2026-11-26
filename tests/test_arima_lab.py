import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import api
from src.data import TIME_SERIES_SYMBOLS, load_user_market_csv
from src.models.arima_lab import MIN_OBSERVATIONS, analyze_arima_lab


def _random_walk(size=150):
    dates = pd.bdate_range("2024-01-02", periods=size)
    rng = np.random.default_rng(921)
    log_returns = rng.normal(0.0003, 0.008, size)
    closes = 20000 * np.exp(np.cumsum(log_returns))
    return pd.Series(closes, index=dates, name="Close")


def test_arima_lab_uses_training_only_identification_and_chronological_holdout():
    result = analyze_arima_lab(_random_walk())
    split = result["symbol_data"]
    assert split["training_observations"] + split["holdout_observations"] == split["observations"]
    assert split["training_end"] < split["holdout_start"]
    assert result["stationarity"]["training_only"] is True
    assert result["stationarity"]["raw_log_close"]["observations"] == split["training_observations"]
    assert result["stationarity"]["selected_d"] == 1
    assert result["stationarity"]["first_difference_log_close"]["stationary_consensus"] is True
    assert result["identification"]["lags"][0] == 0
    assert len(result["identification"]["acf"]) == len(result["identification"]["pacf"])
    assert result["evaluation"]["no_lookahead"] is True
    assert len(result["holdout_series"]["actual_close"]) == split["holdout_observations"]
    assert result["baseline"]["holdout_metrics"]["mae"] >= 0

    by_name = {model["name"]: model for model in result["models"]}
    assert by_name["AR(1)"]["order"] == [1, 0, 0]
    assert by_name["MA(1)"]["order"] == [0, 0, 1]
    assert by_name["ARMA(1,1)"]["order"] == [1, 0, 1]
    assert result["seasonality"]["period"] == 5
    fitted_models = [model for model in result["models"] if model["status"].startswith("fitted") and model["bic"] is not None]
    comparable_models = [
        model for model in fitted_models
        if model["order"][1] == result["stationarity"]["selected_d"] and model["diagnostics"]["converged"]
    ]
    assert result["selected_model"] == min(comparable_models, key=lambda model: model["bic"])["name"]
    assert "training BIC" in result["selection_method"]
    for model in result["models"]:
        if model["status"].startswith("fitted"):
            assert model["holdout_metrics"]["mae"] >= 0
            assert model["holdout_metrics"]["rmse"] >= 0
            assert model["diagnostics"]["residual_observations"] <= split["training_observations"]


def test_arima_lab_rejects_insufficient_sample():
    with np.testing.assert_raises_regex(ValueError, str(MIN_OBSERVATIONS)):
        analyze_arima_lab(_random_walk(MIN_OBSERVATIONS - 1))


def test_time_series_api_uses_selected_market_feed_and_returns_source_provenance(monkeypatch):
    frame = pd.DataFrame({"Close": _random_walk(100)})
    requested = {}

    def fake_prices(symbol, period, refresh=False):
        requested.update(symbol=symbol, period=period, refresh=refresh)
        return frame, True, {
            "source": "test-cache", "cache_status": "disk_cache", "cache_age_seconds": 55,
            "retrieved_at": "test-time", "provider_symbol": "ITC.NS", "provider_error": None,
        }

    def fake_analysis(close):
        assert close.equals(frame["Close"])
        return {"models": [], "evaluation": {"no_lookahead": True}}

    monkeypatch.setattr(api, "get_time_series_prices", fake_prices)
    monkeypatch.setattr(api, "analyze_arima_lab", fake_analysis)

    client = TestClient(api.app)
    response = client.get("/api/time-series?symbol=ITC&period=2y&refresh=true")
    assert response.status_code == 200
    assert requested == {"symbol": "ITC", "period": "2y", "refresh": True}
    assert response.json()["source"] == "test-cache"
    assert response.json()["data_stale"] is True
    assert response.json()["provider_symbol"] == "ITC.NS"
    assert response.json()["evaluation"]["no_lookahead"] is True
    assert client.get("/api/time-series?symbol=ITC&period=6mo").status_code == 400
    assert client.get("/api/time-series?symbol=UNKNOWN&period=5y").status_code == 400


def test_all_attached_csvs_load_with_date_index_and_ohlcv_data():
    assert len(TIME_SERIES_SYMBOLS) == 12
    for symbol in ("ITC", "LT", "SBIN", "HDFCBANK", "ICICIBANK", "INFY", "BANKNIFTY", "RELIANCE", "TCS", "NIFTY50"):
        frame = load_user_market_csv(symbol)
        assert len(frame) >= MIN_OBSERVATIONS
        assert isinstance(frame.index, pd.DatetimeIndex)
        assert frame.index.is_monotonic_increasing
        assert {"Open", "High", "Low", "Close", "Volume"} <= set(frame.columns)
        assert (frame["Close"] > 0).all()


def test_all_arima_candidates_fit_real_supplied_nifty_csv_through_api(monkeypatch):
    frame = load_user_market_csv("NIFTY50")
    monkeypatch.setattr(api, "get_time_series_prices", lambda symbol, period, refresh=False: (
        frame,
        True,
        {
            "source": "User-provided CSV (offline fallback)",
            "cache_status": "user_csv_fallback",
            "cache_age_seconds": 0,
            "retrieved_at": None,
            "provider_symbol": "^NSEI",
            "provider_error": "mocked Yahoo outage",
            "dataset_modified_at": "test-file-time",
        },
    ))
    response = TestClient(api.app).get("/api/time-series?symbol=NIFTY50&period=5y")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["symbol_data"]["observations"] >= MIN_OBSERVATIONS
    assert result["evaluation"]["no_lookahead"] is True
    assert result["source"] == "User-provided CSV (offline fallback)"
    assert result["provider_error"] == "mocked Yahoo outage"
    assert result["selected_model"] is not None
    assert {model["name"].split("(")[0] for model in result["models"]} >= {"AR", "MA", "ARMA", "SARIMA", "ARIMA"}
    for model in result["models"]:
        assert model["status"].startswith("fitted"), f"{model['name']} failed: {model.get('error')}"
        assert len(model["holdout_forecast_close"]) == result["symbol_data"]["holdout_observations"]
        assert model["diagnostics"]["residual_observations"] > 0
        assert model["diagnostics"]["ljung_box_p_value"] is not None


def test_arima_lab_page_is_integrated_in_dashboard():
    client = TestClient(api.app)
    response = client.get("/")
    assert response.status_code == 200
    assert 'data-dashboard-tab="arima"' in response.text
    assert 'data-dashboard-panel="arima"' in response.text
    assert 'id="timeSeriesModels"' in response.text
    assert 'href="/arima"' in response.text
    assert client.get("/arima").status_code == 200
    assert client.get("/api/time-series/symbols").status_code == 200
    symbols = {item["symbol"] for item in client.get("/api/time-series/symbols").json()["symbols"]}
    assert {"ITC", "LT", "SBIN", "HDFCBANK", "ICICIBANK", "INFY", "BANKNIFTY", "RELIANCE", "TCS", "NIFTY50"} <= symbols
