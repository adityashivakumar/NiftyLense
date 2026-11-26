"""Daily market data download, local caching, cleaning, and chronological splits."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"}
TIME_SERIES_SYMBOLS = {
    "^NSEI": {"name": "Nifty 50", "yahoo": "^NSEI", "csv": "NIFTY50.csv"},
    "^NSEBANK": {"name": "Bank Nifty", "yahoo": "^NSEBANK", "csv": "BANKNIFTY.csv"},
    "ITC": {"name": "ITC", "yahoo": "ITC.NS", "csv": "ITC.csv"},
    "LT": {"name": "Larsen & Toubro", "yahoo": "LT.NS", "csv": "LT.csv"},
    "SBIN": {"name": "State Bank of India", "yahoo": "SBIN.NS", "csv": "SBIN.csv"},
    "HDFCBANK": {"name": "HDFC Bank", "yahoo": "HDFCBANK.NS", "csv": "HDFCBANK.csv"},
    "ICICIBANK": {"name": "ICICI Bank", "yahoo": "ICICIBANK.NS", "csv": "ICICIBANK.csv"},
    "INFY": {"name": "Infosys", "yahoo": "INFY.NS", "csv": "INFY.csv"},
    "BANKNIFTY": {"name": "Bank Nifty", "yahoo": "^NSEBANK", "csv": "BANKNIFTY.csv"},
    "RELIANCE": {"name": "Reliance Industries", "yahoo": "RELIANCE.NS", "csv": "RELIANCE.csv"},
    "TCS": {"name": "Tata Consultancy Services", "yahoo": "TCS.NS", "csv": "TCS.csv"},
    "NIFTY50": {"name": "Nifty 50", "yahoo": "^NSEI", "csv": "NIFTY50.csv"},
}
_CACHE_LOCK = threading.RLock()
_MEMORY_CACHE: dict[tuple[str, str], tuple[pd.DataFrame, float, str]] = {}
_LAST_METADATA: dict[tuple[str, str], dict[str, Any]] = {}


class MarketDataUnavailable(RuntimeError):
    """Raised when neither a live download nor a usable cache is available."""


def _period_slice(frame: pd.DataFrame, period: str) -> pd.DataFrame:
    if period not in {"1y", "2y", "5y"} or frame.empty:
        return frame.copy()
    years = int(period[:-1])
    cutoff = frame.index[-1] - pd.DateOffset(years=years)
    return frame.loc[frame.index >= cutoff].copy()


def load_user_market_csv(symbol: str, period: str = "5y", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load a user-provided OHLCV CSV for the ARIMA lab's offline fallback."""
    spec = TIME_SERIES_SYMBOLS.get(symbol)
    if spec is None:
        raise MarketDataUnavailable(f"No local dataset is configured for {symbol!r}.")
    path = data_dir / spec["csv"]
    if not path.exists():
        raise MarketDataUnavailable(f"Local dataset {path.name} is missing.")
    try:
        frame = clean_prices(pd.read_csv(path))
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise MarketDataUnavailable(f"Could not read local dataset {path.name}: {exc}") from exc
    result = _period_slice(frame, period)
    if result.empty:
        raise MarketDataUnavailable(f"Local dataset {path.name} has no rows for the selected period.")
    return result


def get_time_series_prices(
    symbol: str,
    period: str = "5y",
    refresh: bool = False,
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, bool, dict[str, Any]]:
    """Fetch the selected Yahoo series first, then fall back to its supplied CSV."""
    spec = TIME_SERIES_SYMBOLS.get(symbol)
    if spec is None:
        raise MarketDataUnavailable(f"Unsupported time-series symbol {symbol!r}.")
    if period not in {"1y", "2y", "5y"}:
        raise ValueError("Choose a time-series period of 1y, 2y, or 5y.")

    provider_error = None
    try:
        frame, stale = get_prices_with_cache(spec["yahoo"], period, cache_dir=data_dir, refresh=refresh)
        metadata = get_price_metadata(spec["yahoo"], period, cache_dir=data_dir)
        metadata["logical_symbol"] = symbol
        metadata["provider_symbol"] = spec["yahoo"]
        metadata["provider_error"] = None
        return frame, stale, metadata
    except MarketDataUnavailable as exc:
        provider_error = str(exc)

    local = load_user_market_csv(symbol, period, data_dir)
    path = data_dir / spec["csv"]
    modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    return local, True, {
        "source": "User-provided CSV (offline fallback)",
        "retrieved_at": None,
        "dataset_modified_at": modified.isoformat(),
        "dataset_latest_date": str(local.index[-1].date()),
        "cache_status": "user_csv_fallback",
        "cache_age_seconds": max(0.0, (datetime.now(timezone.utc) - modified).total_seconds()),
        "provider_symbol": spec["yahoo"],
        "provider_error": provider_error,
    }


def _cache_path(symbol: str, period: str, cache_dir: Path = DATA_DIR) -> Path:
    safe_symbol = re.sub(r"[^A-Za-z0-9._-]", "_", symbol)
    safe_period = period if period in PERIODS else "1y"
    return cache_dir / f"v2_{safe_symbol}_{safe_period}.csv"


def _metadata_path(symbol: str, period: str, cache_dir: Path = DATA_DIR) -> Path:
    return _cache_path(symbol, period, cache_dir).with_suffix(".meta.json")


def _persist_metadata(symbol: str, period: str, retrieved_at: str, cache_dir: Path) -> None:
    path = _metadata_path(symbol, period, cache_dir)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(
        json.dumps({"source": "Yahoo Finance via yfinance", "retrieved_at": retrieved_at}),
        encoding="utf-8",
    )
    temporary.replace(path)


def _remember(
    symbol: str,
    period: str,
    frame: pd.DataFrame,
    retrieved_at: str,
    cache_status: str,
    cache_age_seconds: float = 0.0,
) -> None:
    key = (symbol, period)
    with _CACHE_LOCK:
        _MEMORY_CACHE[key] = (frame.copy(), time.monotonic(), retrieved_at)
        _LAST_METADATA[key] = {
            "source": "Yahoo Finance via yfinance",
            "retrieved_at": retrieved_at,
            "cache_status": cache_status,
            "cache_age_seconds": max(0.0, float(cache_age_seconds)),
        }


def get_price_metadata(
    ticker: str = "^NSEI",
    period: str = "1y",
    cache_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Return original provider-fetch time and whether process cache was reused."""
    key = (ticker, period)
    with _CACHE_LOCK:
        metadata = _LAST_METADATA.get(key)
        if metadata is not None:
            return dict(metadata)
    path = _metadata_path(ticker, period, cache_dir)
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            retrieved_at = str(payload["retrieved_at"])
            retrieved = datetime.fromisoformat(retrieved_at.replace("Z", "+00:00"))
            age = max(0.0, (datetime.now(timezone.utc) - retrieved.astimezone(timezone.utc)).total_seconds())
            return {
                "source": str(payload.get("source", "Yahoo Finance via yfinance")),
                "retrieved_at": retrieved_at,
                "cache_status": "disk_cache",
                "cache_age_seconds": age,
            }
        except (OSError, ValueError, KeyError, TypeError):
            pass
    csv_path = _cache_path(ticker, period, cache_dir)
    if csv_path.exists():
        age = max(0.0, time.time() - csv_path.stat().st_mtime)
        return {
            "source": "Yahoo Finance via yfinance",
            "retrieved_at": datetime.fromtimestamp(csv_path.stat().st_mtime, timezone.utc).isoformat(),
            "cache_status": "disk_cache_timestamp_inferred",
            "cache_age_seconds": age,
        }
    return {
        "source": "Yahoo Finance via yfinance",
        "retrieved_at": None,
        "cache_status": "unknown",
        "cache_age_seconds": None,
    }


def _cache_ttl_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("MARKET_CACHE_TTL_SECONDS", "300")))
    except ValueError as exc:
        raise ValueError("MARKET_CACHE_TTL_SECONDS must be numeric.") from exc


def _session_date(value: object) -> pd.Timestamp:
    """Keep the exchange-local calendar date instead of shifting it through UTC."""
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT
    if pd.isna(stamp):
        return pd.NaT
    if stamp.tzinfo is not None:
        stamp = stamp.tz_localize(None)
    return stamp.normalize()


def clean_prices(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV column names, dates, duplicates, and invalid rows."""
    if frame.empty:
        raise MarketDataUnavailable("The market-data provider returned no observations.")
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [column[0] for column in data.columns]
    data.columns = [str(column).strip().title() for column in data.columns]
    if "Date" not in data.columns:
        data.index.name = "Date"
        data = data.reset_index()
        data.columns = [str(column).strip().title() for column in data.columns]
    required = {"Date", "Open", "High", "Low", "Close"}
    missing = required.difference(data.columns)
    if missing:
        raise MarketDataUnavailable(f"Missing OHLCV fields: {', '.join(sorted(missing))}")
    if "Volume" not in data:
        data["Volume"] = 0
    data["Date"] = data["Date"].map(_session_date)
    for column in ("Open", "High", "Low", "Close", "Volume"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[["Open", "High", "Low", "Close", "Volume"]] = data[["Open", "High", "Low", "Close", "Volume"]].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    data = data.loc[(data["Close"] > 0) & (data["High"] >= data["Low"])]
    data = data.sort_values("Date").drop_duplicates("Date", keep="last")
    if data.empty:
        raise MarketDataUnavailable("No valid daily OHLCV rows were returned.")
    return data.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def download_prices(
    ticker: str = "^NSEI",
    period: str = "1y",
    cache_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Fetch daily OHLCV via yfinance and persist a normalized CSV cache."""
    if period not in PERIODS:
        raise ValueError(f"Unsupported period {period!r}; choose from {sorted(PERIODS)}.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        import yfinance as yf

        downloaded = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=False)
        cleaned = clean_prices(downloaded)
        cache_path = _cache_path(ticker, period, cache_dir)
        temporary_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        cleaned.to_csv(temporary_path, index_label="Date")
        temporary_path.replace(cache_path)
        retrieved_at = datetime.now(timezone.utc).isoformat()
        _persist_metadata(ticker, period, retrieved_at, cache_dir)
        _remember(ticker, period, cleaned, retrieved_at, "provider_fetch")
        return cleaned
    except Exception as exc:
        raise MarketDataUnavailable(f"Live market data is unavailable: {exc}") from exc


def load_cached_prices(
    ticker: str = "^NSEI",
    period: str = "1y",
    cache_dir: Path = DATA_DIR,
) -> pd.DataFrame | None:
    """Load a valid local cache, or return None when there is no cache."""
    path = _cache_path(ticker, period, cache_dir)
    if not path.exists():
        return None
    try:
        return clean_prices(pd.read_csv(path))
    except (OSError, ValueError, MarketDataUnavailable, pd.errors.ParserError):
        return None


def train_val_test_split_by_time(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows in chronological order without shuffling."""
    if not 0 < train_fraction < 1 or not 0 <= validation_fraction < 1:
        raise ValueError("Fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Training plus validation fractions must be below one.")
    train_end = int(len(frame) * train_fraction)
    val_end = train_end + int(len(frame) * validation_fraction)
    if train_end == 0 or val_end >= len(frame):
        raise ValueError("The frame is too short for the requested split.")
    return frame.iloc[:train_end].copy(), frame.iloc[train_end:val_end].copy(), frame.iloc[val_end:].copy()


def get_prices_with_cache(
    ticker: str = "^NSEI",
    period: str = "1y",
    cache_dir: Path = DATA_DIR,
    refresh: bool = False,
) -> tuple[pd.DataFrame, bool]:
    """Reuse a short-lived provider response; disk fallback is explicitly stale."""
    key = (ticker, period)
    ttl = _cache_ttl_seconds()
    if not refresh and ttl > 0:
        with _CACHE_LOCK:
            cached_entry = _MEMORY_CACHE.get(key)
            if cached_entry is not None:
                cached_frame, cached_monotonic, retrieved_at = cached_entry
                age = max(0.0, time.monotonic() - cached_monotonic)
                if age < ttl:
                    _LAST_METADATA[key] = {
                        "source": "Yahoo Finance via yfinance",
                        "retrieved_at": retrieved_at,
                        "cache_status": "fresh_process_cache",
                        "cache_age_seconds": age,
                    }
                    return cached_frame.copy(), False
    try:
        previous_metadata = get_price_metadata(ticker, period, cache_dir)
        frame = download_prices(ticker, period, cache_dir)
        metadata = get_price_metadata(ticker, period, cache_dir)
        if metadata["retrieved_at"] == previous_metadata["retrieved_at"]:
            retrieved_at = datetime.now(timezone.utc).isoformat()
            _persist_metadata(ticker, period, retrieved_at, cache_dir)
            _remember(ticker, period, frame, retrieved_at, "provider_fetch")
        return frame.copy(), False
    except MarketDataUnavailable as live_error:
        cached = load_cached_prices(ticker, period, cache_dir)
        if cached is not None:
            metadata = get_price_metadata(ticker, period, cache_dir)
            metadata["cache_status"] = "stale_disk_fallback"
            if metadata.get("retrieved_at"):
                retrieved = datetime.fromisoformat(metadata["retrieved_at"].replace("Z", "+00:00"))
                metadata["cache_age_seconds"] = max(
                    0.0,
                    (datetime.now(timezone.utc) - retrieved.astimezone(timezone.utc)).total_seconds(),
                )
            with _CACHE_LOCK:
                _LAST_METADATA[key] = metadata
            return cached, True
        raise MarketDataUnavailable(f"{live_error} No local cache is available.") from live_error


def frame_to_records(frame: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    """Serialize a price frame with ISO dates and finite JSON-safe numbers."""
    data = frame.tail(limit) if limit else frame
    records: list[dict[str, Any]] = []
    for date, row in data.iterrows():
        records.append({
            "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
            **{name.lower(): (float(value) if pd.notna(value) and np.isfinite(value) else None) for name, value in row.items()},
        })
    return records
