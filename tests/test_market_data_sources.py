import shutil
from pathlib import Path

import pandas as pd

import src.data as market_data


def test_time_series_mapping_uses_yahoo_symbol_then_loads_attached_csv_on_failure(tmp_path, monkeypatch):
    shutil.copyfile(market_data.DATA_DIR / "ITC.csv", tmp_path / "ITC.csv")
    calls = []

    def unavailable(ticker, period, cache_dir, refresh):
        calls.append((ticker, period, refresh))
        raise market_data.MarketDataUnavailable("Yahoo request failed in test.")

    monkeypatch.setattr(market_data, "get_prices_with_cache", unavailable)
    frame, stale, metadata = market_data.get_time_series_prices("ITC", "2y", refresh=True, data_dir=tmp_path)
    assert calls == [("ITC.NS", "2y", True)]
    assert stale is True
    assert metadata["source"] == "User-provided CSV (offline fallback)"
    assert metadata["cache_status"] == "user_csv_fallback"
    assert metadata["provider_error"] == "Yahoo request failed in test."
    assert metadata["provider_symbol"] == "ITC.NS"
    assert metadata["retrieved_at"] is None
    assert metadata["dataset_latest_date"] == str(frame.index[-1].date())
    assert frame.index.is_monotonic_increasing
    assert frame.index[-1] - frame.index[0] <= pd.Timedelta(days=2 * 366 + 2)


def test_time_series_mapping_uses_real_yahoo_provider_response(monkeypatch, tmp_path):
    dates = pd.bdate_range("2025-01-01", periods=100)
    frame = pd.DataFrame(
        {"Open": 100, "High": 102, "Low": 99, "Close": 101, "Volume": 1000},
        index=dates,
    )
    calls = []

    def provider(ticker, period, cache_dir, refresh):
        calls.append((ticker, period, refresh))
        return frame, False

    monkeypatch.setattr(market_data, "get_prices_with_cache", provider)
    result, stale, metadata = market_data.get_time_series_prices("^NSEI", "1y", data_dir=tmp_path)
    assert calls == [("^NSEI", "1y", False)]
    assert result.equals(frame)
    assert stale is False
    assert metadata["source"] == "Yahoo Finance via yfinance"
    assert metadata["provider_error"] is None
