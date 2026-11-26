"""Small yfinance intraday poller with local cache and daily fallback."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, time as time_of_day, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from src.data import MarketDataUnavailable, get_price_metadata, get_prices_with_cache
from src.live.scheduler import IST, market_session_state, validate_poll_interval


LIVE_DIR = Path(__file__).resolve().parents[2] / "data" / "live"
_LOCK = threading.RLock()
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_TTL = 60.0
_SUPPORTED = {"^NSEI", "^NSEBANK"}


def get_live_snapshot(
    symbol: str,
    interval_seconds: int = 60,
    now: datetime | None = None,
    cache_dir: Path = LIVE_DIR,
) -> dict[str, Any]:
    """Fetch 5-minute bars during NSE hours; use cache/daily bars outside hours."""
    validate_poll_interval(interval_seconds)
    if symbol not in _SUPPORTED:
        raise ValueError("Live-feed ticker is not in the supported index list.")
    state = market_session_state(now)
    if not state["is_open"]:
        return _daily_fallback(symbol, state)
    with _LOCK:
        cached = _CACHE.get(symbol)
        if cached and time.monotonic() - cached[0] < _TTL:
            response = dict(cached[1])
            response["cache_status"] = "fresh_process_cache"
            response["cache_age_seconds"] = max(0.0, time.monotonic() - cached[0])
            return response
    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        frame = None
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                frame = ticker.history(period="1d", interval="5m", auto_adjust=False)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.25)
        if last_error is not None:
            raise last_error
        if frame is None or frame.empty:
            return _daily_fallback(symbol, state, "Yahoo returned no intraday bars for this session.")
        clean = frame.dropna(subset=["Close"])
        if clean.empty:
            return _daily_fallback(symbol, state, "Yahoo intraday bars had no valid close.")
        stamp = pd.Timestamp(clean.index[-1])
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(IST)
        local_stamp = stamp.tz_convert(IST)
        last = clean.iloc[-1]
        result = {
            "symbol": symbol,
            "status": "delayed_intraday",
            "source": "Yahoo Finance via yfinance",
            "provider_interval": "5m",
            "price": float(last["Close"]),
            "open": float(last["Open"]) if pd.notna(last.get("Open")) else None,
            "high": float(last["High"]) if pd.notna(last.get("High")) else None,
            "low": float(last["Low"]) if pd.notna(last.get("Low")) else None,
            "volume": float(last["Volume"]) if pd.notna(last.get("Volume")) else None,
            "timestamp": local_stamp.isoformat(),
            "age_seconds": max(0.0, (datetime.now(IST) - local_stamp.to_pydatetime()).total_seconds()),
            "market_session": state,
            "cache_status": "provider_fetch",
            "cache_age_seconds": 0.0,
            "warning": "Yahoo intraday bars may be delayed; this is not an exchange-certified real-time feed.",
        }
        cache_dir.mkdir(parents=True, exist_ok=True)
        _persist(result, symbol, cache_dir)
        with _LOCK:
            _CACHE[symbol] = (time.monotonic(), result)
        return result
    except Exception as exc:
        cached = _load_disk(symbol, cache_dir)
        if cached:
            cached.update({
                "status": "stale_intraday_cache",
                "cache_status": "stale_disk_fallback",
                "provider_error": f"{type(exc).__name__}: {exc}",
                "warning": "Live intraday refresh failed. Displayed cached intraday data is stale.",
            })
            return cached
        return _daily_fallback(symbol, state, f"Intraday request failed: {type(exc).__name__}: {exc}")


def _persist(result: dict[str, Any], symbol: str, cache_dir: Path) -> None:
    safe = symbol.replace("^", "_")
    path = cache_dir / f"{safe}_5m.json"
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _load_disk(symbol: str, cache_dir: Path) -> dict[str, Any] | None:
    path = cache_dir / f"{symbol.replace('^', '_')}_5m.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _daily_fallback(symbol: str, state: dict[str, Any], reason: str | None = None) -> dict[str, Any]:
    try:
        frame, stale = get_prices_with_cache(symbol, "1mo")
        metadata = get_price_metadata(symbol, "1mo")
        last = frame.iloc[-1]
        session_date = frame.index[-1].date()
        timestamp = session_date.strftime("%Y-%m-%d")
        session_close = datetime.combine(session_date, time_of_day(15, 30), IST)
        bar_age_seconds = max(0.0, (datetime.now(IST) - session_close).total_seconds())
        return {
            "symbol": symbol,
            "status": "stale_daily_fallback" if stale else "daily_only",
            "source": metadata.get("source", "Yahoo Finance via yfinance"),
            "provider_interval": "1d",
            "price": float(last["Close"]),
            "open": float(last["Open"]),
            "high": float(last["High"]),
            "low": float(last["Low"]),
            "volume": float(last["Volume"]) if last["Volume"] > 0 else None,
            "timestamp": timestamp,
            "age_seconds": bar_age_seconds,
            "market_session": state,
            "cache_status": "stale_disk_fallback" if stale else metadata.get("cache_status"),
            "cache_age_seconds": metadata.get("cache_age_seconds"),
            "provider_error": reason,
            "warning": "Market closed or intraday data unavailable; showing last available daily candle, not a live quote.",
        }
    except MarketDataUnavailable as exc:
        return {
            "symbol": symbol,
            "status": "unavailable",
            "source": "Yahoo Finance via yfinance",
            "price": None,
            "timestamp": None,
            "market_session": state,
            "provider_error": reason or str(exc),
            "warning": "No current or cached daily data is available.",
        }
