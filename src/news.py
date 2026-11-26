"""GDELT headline retrieval and leakage-safe mapping to trading sessions."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import numpy as np

IST = ZoneInfo("Asia/Kolkata")
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
FINANCE_TERMS = (
    "nifty", "sensex", "bank nifty", "stock market", "share market", "rbi",
    "reserve bank", "inflation", "fii", "dii", "earnings", "quarterly results",
    "ipo", "bse", "nse", "rupee", "bond yield", "interest rate", "budget",
    "equity", "market rally", "market crash", "indian stocks",
)


def is_finance_headline(title: str) -> bool:
    """Keep broad business-market headlines and discard unrelated news."""
    text = re.sub(r"\s+", " ", title.casefold())
    return any(term in text for term in FINANCE_TERMS)


def align_to_next_session(
    published_at: object,
    sessions: pd.DatetimeIndex | list[object],
    close_time: time = time(15, 30),
) -> pd.Timestamp | None:
    """Return the first trading session strictly after publication/market close.

    Headlines published during a session before close are assigned to the next
    session too, avoiding same-day price information leakage.
    """
    available = pd.DatetimeIndex(pd.to_datetime(sessions)).tz_localize(None).normalize().unique().sort_values()
    if not len(available):
        return None
    published = pd.Timestamp(published_at)
    if published.tzinfo is None:
        published = published.tz_localize(IST)
    else:
        published = published.tz_convert(IST)
    local_date = published.tz_localize(None).normalize()
    after_close = published.time() >= close_time
    first_allowed = local_date + (pd.Timedelta(days=1) if after_close else pd.Timedelta(days=0))
    location = available.searchsorted(first_allowed, side="left")
    if location >= len(available):
        return None
    candidate = available[location]
    if not after_close and candidate == local_date:
        location += 1
        if location >= len(available):
            return None
        candidate = available[location]
    return pd.Timestamp(candidate)


def fetch_gdelt_headlines(
    query: str = "India Nifty stock market",
    start_date: str | None = None,
    max_records: int = 25,
    timeout: float = 12.0,
) -> list[dict[str, Any]]:
    """Retrieve recent GDELT article metadata (no API key required)."""
    params: dict[str, str | int] = {
        "query": f"({query}) (India OR Indian OR NSE OR BSE)",
        "mode": "ArtList",
        "format": "json",
        "sort": "HybridRel",
        "maxrecords": min(max_records, 50),
        "timespan": "7d",
    }
    if start_date:
        params.pop("timespan", None)
        params["startdatetime"] = start_date.replace("-", "") + "000000"
    try:
        response = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, timeout=timeout)
        if response.status_code == 429:
            raise RuntimeError("GDELT rate limit reached.")
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"GDELT headlines are unavailable: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("GDELT returned an unreadable response.") from exc
    articles = payload.get("articles", []) if isinstance(payload, dict) else []
    results: list[dict[str, Any]] = []
    for article in articles:
        title = str(article.get("title", "")).strip()
        if not title or not is_finance_headline(title):
            continue
        published = str(article.get("seendate", ""))
        results.append({
            "title": title,
            "url": str(article.get("url", "")),
            "source": str(article.get("domain", "GDELT")),
            "feed_source": "GDELT",
            "published_at": published,
        })
    return results


def fetch_google_news_headlines(
    query: str = "India Nifty stock market",
    max_records: int = 25,
    timeout: float = 12.0,
) -> list[dict[str, Any]]:
    """Fetch recent market headlines from the public Google News RSS feed."""
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        response = requests.get(url, timeout=timeout, headers={"User-Agent": "NiftyLens course research/1.0"})
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except (requests.RequestException, ET.ParseError) as exc:
        raise RuntimeError(f"Google News RSS headlines are unavailable: {exc}") from exc
    results: list[dict[str, Any]] = []
    for article in root.findall("./channel/item")[:max_records]:
        raw_title = article.findtext("title", default="").strip()
        title, separator, publisher = raw_title.rpartition(" - ")
        if not separator:
            title, publisher = raw_title, "Google News"
        if not title or not is_finance_headline(title):
            continue
        try:
            published = parsedate_to_datetime(article.findtext("pubDate", default=""))
        except (TypeError, ValueError, OverflowError):
            continue
        results.append({
            "title": title,
            "url": article.findtext("link", default=""),
            "source": publisher,
            "feed_source": "Google News RSS",
            "published_at": published.isoformat(),
        })
    return results


def get_cached_headlines(
    query: str = "India Nifty stock market",
    max_records: int = 25,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
) -> tuple[list[dict[str, Any]], bool, str, str]:
    """Reuse fresh metadata briefly; failed forced/live refreshes mark disk cache stale."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
    cache_path = cache_dir / f"gdelt_{key}.json"
    cached: list[dict[str, Any]] | None = None
    cached_at: str | None = None
    cached_provider = "cached news source"
    cache_problem: str | None = None
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            cached = payload["articles"]
            cached_at = payload["fetched_at"]
            cached_provider = payload.get("provider", cached_provider)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            cache_problem = f"The local news cache could not be read: {exc}"
    try:
        cache_ttl = max(0.0, float(os.environ.get("MARKET_CACHE_TTL_SECONDS", "300")))
    except ValueError as exc:
        raise RuntimeError("MARKET_CACHE_TTL_SECONDS must be numeric.") from exc
    if cached is not None and cached_at is not None and not force_refresh and cache_ttl > 0:
        try:
            fetched = pd.Timestamp(cached_at)
            if fetched.tzinfo is None:
                fetched = fetched.tz_localize("UTC")
            age_seconds = (pd.Timestamp.now(tz="UTC") - fetched.tz_convert("UTC")).total_seconds()
            if 0 <= age_seconds < cache_ttl:
                return cached[:max_records], False, cached_at, cached_provider
        except (TypeError, ValueError):
            pass
    providers: list[str] = []
    try:
        try:
            articles = fetch_gdelt_headlines(query=query, max_records=max_records)
            providers.append("GDELT")
        except RuntimeError as gdelt_error:
            try:
                articles = fetch_google_news_headlines(query=query, max_records=max_records)
                providers.append("Google News RSS")
            except RuntimeError as rss_error:
                raise RuntimeError(f"{gdelt_error} {rss_error}") from rss_error
        fetched_at = pd.Timestamp.now(tz="UTC").isoformat()
        temporary_path = cache_path.with_name(
            f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        temporary_path.write_text(
            json.dumps({"fetched_at": fetched_at, "provider": providers[0], "articles": articles}, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_path.replace(cache_path)
        return articles, False, fetched_at, providers[0]
    except RuntimeError as live_error:
        if cached is not None and cached_at is not None:
            return cached[:max_records], True, cached_at, cached_provider
        if cache_problem:
            raise RuntimeError(f"{live_error} {cache_problem}") from live_error
        raise


def align_headlines(
    headlines: list[dict[str, Any]],
    sessions: pd.DatetimeIndex | list[object],
) -> list[dict[str, Any]]:
    """Filter and align headlines; unresolved future sessions are not guessed."""
    aligned: list[dict[str, Any]] = []
    for headline in headlines:
        title = str(headline.get("title", ""))
        if not is_finance_headline(title):
            continue
        try:
            session = align_to_next_session(headline["published_at"], sessions)
        except (KeyError, TypeError, ValueError):
            continue
        if session is None:
            continue
        aligned.append({**headline, "feature_date": session.strftime("%Y-%m-%d")})
    return aligned


def lexicon_sentiment(text: str) -> float:
    """Small, explicit sentiment proxy; not a substitute for FinBERT."""
    positive = {"gain", "gains", "growth", "rise", "rises", "rally", "surge", "record", "profit", "beat", "strong", "up"}
    negative = {"fall", "falls", "drop", "drops", "loss", "losses", "crash", "weak", "decline", "slump", "cut", "down"}
    tokens = set(re.findall(r"[a-z]+", text.casefold()))
    return (len(tokens & positive) - len(tokens & negative)) / max(1, len(tokens & positive) + len(tokens & negative))


def finbert_sentiment(headlines: list[str], model_name: str = "ProsusAI/finbert", batch_size: int = 16) -> list[dict[str, float]]:
    """Score each headline with FinBERT; model weights download only when called."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError("Install the optional 'transformers' package to use FinBERT.") from exc
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not headlines:
        return []
    classifier = pipeline("text-classification", model=model_name, top_k=None, truncation=True)
    batches = classifier(headlines, batch_size=batch_size)
    scores: list[dict[str, float]] = []
    for batch in batches:
        labels = batch if isinstance(batch, list) else [batch]
        probabilities = {str(item["label"]).casefold(): float(item["score"]) for item in labels}
        positive = probabilities.get("positive", 0.0)
        negative = probabilities.get("negative", 0.0)
        neutral = probabilities.get("neutral", 0.0)
        scores.append({
            "positive": positive,
            "negative": negative,
            "neutral": neutral,
            "sentiment": positive - negative,
        })
    return scores


def encode_headlines(
    headlines: list[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 32,
) -> np.ndarray:
    """Encode headline text with MiniLM; downloads its weights on first use."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install the optional 'sentence-transformers' package to encode headlines.") from exc
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not headlines:
        return np.empty((0, 0), dtype=float)
    model = SentenceTransformer(model_name)
    return np.asarray(model.encode(headlines, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True))


def fit_embedding_pca(
    train_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    n_components: int = 16,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA on training embeddings only, then transform held-out embeddings."""
    from sklearn.decomposition import PCA

    train = np.asarray(train_embeddings, dtype=float)
    test = np.asarray(test_embeddings, dtype=float)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError("Train and test embeddings must be 2D with matching feature dimensions.")
    if len(train) < 2 or n_components < 1:
        raise ValueError("PCA needs at least two training examples and a positive component count.")
    components = min(n_components, len(train) - 1, train.shape[1])
    reducer = PCA(n_components=components, random_state=random_state)
    return reducer.fit_transform(train), reducer.transform(test)


def aggregate_daily_sentiment(
    aligned_headlines: list[dict[str, Any]],
    scores: list[dict[str, float]],
) -> pd.DataFrame:
    """Aggregate per-headline sentiment by leakage-safe next-session date."""
    if len(aligned_headlines) != len(scores):
        raise ValueError("Each aligned headline must have exactly one sentiment result.")
    rows = []
    for headline, score in zip(aligned_headlines, scores):
        if "feature_date" not in headline or "sentiment" not in score:
            raise ValueError("Headlines need feature_date and scores need sentiment.")
        rows.append({
            "feature_date": headline["feature_date"],
            "sentiment": float(score["sentiment"]),
            "positive": float(score.get("positive", max(float(score["sentiment"]), 0))),
            "negative": float(score.get("negative", max(-float(score["sentiment"]), 0))),
        })
    if not rows:
        return pd.DataFrame(columns=["sentiment_mean", "sentiment_max", "headline_count", "positive_share", "negative_share"])
    frame = pd.DataFrame(rows)
    return frame.groupby("feature_date").agg(
        sentiment_mean=("sentiment", "mean"),
        sentiment_max=("sentiment", "max"),
        headline_count=("sentiment", "size"),
        positive_share=("positive", lambda values: float((values > 0).mean())),
        negative_share=("negative", lambda values: float((values > 0).mean())),
    )
