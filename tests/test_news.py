import pandas as pd

import src.news as news_module
from src.news import aggregate_daily_sentiment, align_headlines, align_to_next_session, fit_embedding_pca, get_cached_headlines, is_finance_headline


SESSIONS = pd.DatetimeIndex(["2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"])


def test_before_close_and_after_close_are_mapped_forward():
    assert align_to_next_session("2025-01-03T11:00:00+05:30", SESSIONS) == pd.Timestamp("2025-01-06")
    assert align_to_next_session("2025-01-03T16:00:00+05:30", SESSIONS) == pd.Timestamp("2025-01-06")
    assert align_to_next_session("2025-01-06T10:00:00+05:30", SESSIONS) == pd.Timestamp("2025-01-07")


def test_non_trading_day_moves_forward_and_unknown_future_is_omitted():
    assert align_to_next_session("2025-01-04T10:00:00+05:30", SESSIONS) == pd.Timestamp("2025-01-06")
    assert align_to_next_session("2025-01-08T16:00:00+05:30", SESSIONS) is None


def test_finance_filter_and_alignment():
    items = [
        {"title": "Nifty rises as RBI holds rates", "published_at": "2025-01-03T16:00:00+05:30"},
        {"title": "Local team wins the weekend final", "published_at": "2025-01-03T16:00:00+05:30"},
    ]
    aligned = align_headlines(items, SESSIONS)
    assert len(aligned) == 1
    assert aligned[0]["feature_date"] == "2025-01-06"
    assert is_finance_headline(aligned[0]["title"])


def test_headline_cache_records_live_data_and_marks_fallback_stale(monkeypatch, tmp_path):
    articles = [{"title": "Nifty market rally", "published_at": "2025-01-03T16:00:00+05:30"}]
    monkeypatch.setattr(news_module, "fetch_gdelt_headlines", lambda **kwargs: articles)
    live, stale, collected_at, provider = get_cached_headlines("nifty test", cache_dir=tmp_path)
    assert live == articles
    assert stale is False
    assert collected_at
    assert provider == "GDELT"

    def unavailable(**kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(news_module, "fetch_gdelt_headlines", unavailable)
    monkeypatch.setattr(news_module, "fetch_google_news_headlines", unavailable)
    cached, stale, cached_at, provider = get_cached_headlines("nifty test", cache_dir=tmp_path, force_refresh=True)
    assert cached == articles
    assert stale is True
    assert cached_at == collected_at
    assert provider == "GDELT"


def test_fresh_news_cache_avoids_repeated_upstream_requests(monkeypatch, tmp_path):
    articles = [{"title": "Nifty market rally", "published_at": "2025-01-03T16:00:00+05:30"}]
    monkeypatch.setattr(news_module, "fetch_gdelt_headlines", lambda **kwargs: articles)
    get_cached_headlines("fresh cache test", cache_dir=tmp_path)
    monkeypatch.setattr(
        news_module,
        "fetch_gdelt_headlines",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("must not be called")),
    )
    cached, stale, _, _ = get_cached_headlines("fresh cache test", cache_dir=tmp_path)
    assert cached == articles
    assert stale is False


def test_news_collection_falls_back_to_rss(monkeypatch, tmp_path):
    articles = [{"title": "Sensex market gains", "published_at": "2025-01-03T10:00:00+05:30"}]
    monkeypatch.setattr(news_module, "fetch_gdelt_headlines", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("rate limited")))
    monkeypatch.setattr(news_module, "fetch_google_news_headlines", lambda **kwargs: articles)
    result, stale, _, provider = get_cached_headlines("fallback test", cache_dir=tmp_path)
    assert result == articles
    assert stale is False
    assert provider == "Google News RSS"


def test_daily_sentiment_aggregation_keeps_headline_shares():
    headlines = [
        {"feature_date": "2025-01-06"},
        {"feature_date": "2025-01-06"},
    ]
    scores = [
        {"sentiment": 0.8, "positive": 0.8, "negative": 0.0},
        {"sentiment": -0.5, "positive": 0.0, "negative": 0.5},
    ]
    daily = aggregate_daily_sentiment(headlines, scores)
    assert daily.loc["2025-01-06", "headline_count"] == 2
    assert daily.loc["2025-01-06", "positive_share"] == 0.5
    assert daily.loc["2025-01-06", "negative_share"] == 0.5


def test_embedding_reduction_fits_training_shape_only():
    import numpy as np

    train = np.arange(60, dtype=float).reshape(10, 6)
    test = np.ones((3, 6), dtype=float)
    reduced_train, reduced_test = fit_embedding_pca(train, test, n_components=4)
    assert reduced_train.shape == (10, 4)
    assert reduced_test.shape == (3, 4)
