import numpy as np
import pandas as pd
import pytest

from src.technical import analyze_technical_context


def sample_ohlcv(size=280, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=size)
    close = 20000 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, size)))
    spread = rng.uniform(10, 90, size)
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.001, size)),
            "High": close + spread,
            "Low": close - spread,
            "Close": close,
            "Volume": rng.integers(1000, 5000, size),
        },
        index=dates,
    )


def test_technical_context_has_ranges_levels_indicators_and_provenance():
    prices = sample_ohlcv()
    result = analyze_technical_context(prices)
    assert result["as_of"] == prices.index[-1].strftime("%Y-%m-%d")
    assert result["historical_range"]["lower_10_percentile"] < result["indicators"]["close"]
    assert result["historical_range"]["upper_90_percentile"] > result["indicators"]["close"]
    assert result["historical_range"]["observations"] == 252
    assert result["indicators"]["rsi_14"] is not None
    assert result["indicators"]["atr_14"] is not None
    assert result["interpretation_note"].startswith("These are co-observed")
    for level in result["support_resistance"]["support"] + result["support_resistance"]["resistance"]:
        assert level["last_pivot_date"] <= level["last_confirmed"]
        assert level["last_confirmed"] <= result["as_of"]


def test_technical_context_marks_missing_fields_and_short_history():
    prices = sample_ohlcv(100)[["Close"]]
    result = analyze_technical_context(prices)
    assert result["support_resistance"]["support"] == []
    assert result["support_resistance"]["unavailable_reason"] == "High/Low fields were not supplied."
    assert result["indicators"]["volume_vs_prior_20_session_mean"] is None
    with pytest.raises(ValueError, match="40 daily closes"):
        analyze_technical_context(prices.iloc[:39])


def test_technical_reference_levels_use_only_confirmed_observed_pivots():
    prices = sample_ohlcv(180)
    result = analyze_technical_context(prices)
    for level in result["support_resistance"]["support"] + result["support_resistance"]["resistance"]:
        assert level["method"].startswith("clustered 3-left/3-right")
        assert level["touches"] >= 1


def test_volume_proxy_is_labeled_and_unavailable_when_provider_volume_is_zero():
    prices = sample_ohlcv()
    result = analyze_technical_context(prices)
    proxy = result["flow_proxies"]
    assert proxy["status"] == "available_proxy"
    assert proxy["observations"] == 20
    assert -1 <= proxy["signed_volume_imbalance_20"] <= 1
    assert proxy["obv_net_flow_ratio_20"] == proxy["signed_volume_imbalance_20"]
    assert "not order-book imbalance" in proxy["method"]

    prices["Volume"] = 0
    unavailable = analyze_technical_context(prices)["flow_proxies"]
    assert unavailable["status"] == "unavailable"
    assert unavailable["signed_volume_imbalance_20"] is None
