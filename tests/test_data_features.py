import numpy as np
import pandas as pd
import pytest

import src.data as data_module
from src.data import MarketDataUnavailable, clean_prices, get_prices_with_cache, train_val_test_split_by_time
from src.features import make_price_features
from src.models.ml import fit_ridge_forecast
from src.models.lstm import make_sequences
from src.validation import walk_forward_predictions, walk_forward_splits


def sample_prices(size=100):
    dates = pd.bdate_range("2024-01-01", periods=size)
    close = 100 * np.exp(np.cumsum(np.linspace(-0.002, 0.003, size)))
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": np.arange(size) + 100,
    }, index=dates)


def test_cleaning_deduplicates_and_drops_invalid_close():
    rows = pd.DataFrame({
        "Date": ["2024-01-02", "2024-01-01", "2024-01-01"],
        "Open": [2, 1, 1], "High": [3, 2, 2], "Low": [1, 0.5, 0.5],
        "Close": [2, 1, 0], "Volume": [10, 5, 3],
    })
    clean = clean_prices(rows)
    assert len(clean) == 2
    assert clean.index.is_monotonic_increasing


def test_cleaning_preserves_exchange_local_trading_date():
    rows = pd.DataFrame({
        "Date": pd.DatetimeIndex(["2025-01-06 00:00:00"], tz="Asia/Kolkata"),
        "Open": [1], "High": [2], "Low": [0.5], "Close": [1.5], "Volume": [10],
    })
    clean = clean_prices(rows)
    assert clean.index[0] == pd.Timestamp("2025-01-06")
    assert clean.index[0].day_name() == "Monday"


def test_price_provider_response_is_ttl_cached_and_can_be_refreshed(monkeypatch, tmp_path):
    calls = []

    def fake_download(ticker, period, cache_dir):
        calls.append((ticker, period))
        return sample_prices(80)

    monkeypatch.setattr(data_module, "download_prices", fake_download)
    monkeypatch.setenv("MARKET_CACHE_TTL_SECONDS", "300")
    first, first_stale = get_prices_with_cache("TTL_TEST", "1y", tmp_path)
    second, second_stale = get_prices_with_cache("TTL_TEST", "1y", tmp_path)
    assert len(calls) == 1
    assert not first_stale and not second_stale
    pd.testing.assert_frame_equal(first, second)
    refreshed, stale = get_prices_with_cache("TTL_TEST", "1y", tmp_path, refresh=True)
    assert len(calls) == 2
    assert not stale
    pd.testing.assert_frame_equal(first, refreshed)


def test_price_cache_fallback_is_marked_stale(monkeypatch, tmp_path):
    cached = sample_prices(80)
    monkeypatch.setattr(
        data_module,
        "download_prices",
        lambda *args, **kwargs: (_ for _ in ()).throw(MarketDataUnavailable("provider offline")),
    )
    monkeypatch.setattr(data_module, "load_cached_prices", lambda *args, **kwargs: cached)
    monkeypatch.setattr(
        data_module,
        "get_price_metadata",
        lambda *args, **kwargs: {
            "source": "Yahoo Finance via yfinance",
            "retrieved_at": "2025-01-01T00:00:00+00:00",
            "cache_status": "disk_cache",
            "cache_age_seconds": 1.0,
        },
    )
    result, stale = get_prices_with_cache("OFFLINE_TEST", "1y", tmp_path, refresh=True)
    assert stale is True
    pd.testing.assert_frame_equal(result, cached)
    assert data_module._LAST_METADATA[("OFFLINE_TEST", "1y")]["cache_status"] == "stale_disk_fallback"


def test_features_are_past_only_and_split_is_chronological():
    prices = sample_prices()
    features = make_price_features(prices)
    assert features.index.max() < prices.index[-1]
    train, validation, test = train_val_test_split_by_time(prices)
    assert train.index.max() < validation.index.min() < test.index.min()


def test_walk_forward_windows_expand_without_overlap():
    splits = list(walk_forward_splits(30, n_splits=4, min_train_size=10))
    assert len(splits) == 4
    for train, test in splits:
        assert train.max() < test.min()
    assert len(splits[-1][0]) > len(splits[0][0])


def test_invalid_split_fractions_are_rejected():
    with pytest.raises(ValueError):
        train_val_test_split_by_time(sample_prices(), train_fraction=0.9, validation_fraction=0.2)


def test_ridge_forecast_reports_level_metrics_against_last_close():
    result = fit_ridge_forecast(sample_prices(120))
    assert result.predicted_close > 0
    assert result.test_size > 0
    assert result.holdout_metrics["mae"] > 0
    assert result.holdout_metrics["mape"] >= 0
    assert 0 <= result.holdout_metrics["directional_accuracy"] <= 1
    assert result.baseline_metrics["n_observations"] == result.test_size
    assert result.baseline_metrics["directional_accuracy"] is None
    assert result.residual_quantiles["observations"] == result.test_size
    assert result.residual_quantiles["lower_10_percent"] <= result.residual_quantiles["upper_90_percent"]


def test_sequence_windows_preserve_order_and_future_label():
    features = np.arange(20, dtype=float).reshape(10, 2)
    labels = np.arange(10, dtype=float)
    sequences, targets = make_sequences(features, labels, lookback=3)
    assert sequences.shape == (7, 3, 2)
    np.testing.assert_array_equal(sequences[0], features[:3])
    np.testing.assert_array_equal(targets, labels[3:])


def test_walk_forward_predictions_refit_on_expanding_history():
    from sklearn.linear_model import Ridge

    features = pd.DataFrame({"signal": np.arange(12, dtype=float)}, index=pd.bdate_range("2025-01-01", periods=12))
    targets = pd.Series(np.arange(12, dtype=float) * 2, index=features.index)
    prediction = walk_forward_predictions(Ridge(alpha=1e-6), features, targets, initial_train_size=8)
    assert prediction.index.equals(features.index[8:])
    assert len(prediction) == 4
    assert prediction.iloc[0] == pytest.approx(16, abs=1)
