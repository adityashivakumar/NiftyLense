"""FastAPI routes for current market data, research forecasts, and headlines."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.data import (
    TIME_SERIES_SYMBOLS,
    MarketDataUnavailable,
    frame_to_records,
    get_price_metadata,
    get_prices_with_cache,
    get_time_series_prices,
)
from src.models.ml import fit_ridge_forecast
from src.models.arima_lab import analyze_arima_lab
from src.news import align_headlines, get_cached_headlines
from src.options import IndexOptionChainProvider, YFinanceOptionChainProvider, calculate_expiry_payoff
from src.options.chain import list_snapshots, load_snapshot, save_snapshot
from src.options.strikes import select_contract
from src.scenarios import analyze_scenarios
from src.syllabus import syllabus_coverage
from src.technical import analyze_technical_context
from src.levels.support_resistance import analyze_support_resistance
from src.volatility import forecast_volatility
from src.alerts.anomaly import detect_anomalies
from src.live.market_feed import get_live_snapshot
from src.live.scheduler import market_session_state
from src.signals.engine import build_signal
from src.trading.backtest import walk_forward_backtest
from src.trading.paper_broker import PaperBroker

APP_DIR = Path(__file__).resolve().parent / "app"
SYMBOL_NAMES = {"^NSEI": "Nifty 50", "^NSEBANK": "Bank Nifty"}
PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y"}
OPTION_CHAIN_PROVIDER = IndexOptionChainProvider()
YFINANCE_OPTION_PROVIDER = YFinanceOptionChainProvider()
PAPER_BROKER = PaperBroker()
app = FastAPI(title="Nifty Lens API", version="1.0.0", description="Research dashboard; not financial advice.")


class PayoffLeg(BaseModel):
    kind: Literal["call", "put"]
    side: Literal["long", "short"]
    strike: float = Field(gt=0)
    premium: float = Field(ge=0)
    quantity: int = Field(default=1, ge=1, le=100)


class PayoffRequest(BaseModel):
    spot: float = Field(gt=0)
    legs: list[PayoffLeg] = Field(min_length=1, max_length=4)
    points: int = Field(default=61, ge=21, le=201)
    range_fraction: float = Field(default=0.20, gt=0, le=0.5)


class ContractPayoffRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=32)
    expiry: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    contract_symbol: str = Field(min_length=1, max_length=64)
    side: Literal["long", "short"] = "long"
    points: int = Field(default=61, ge=21, le=201)
    range_fraction: float = Field(default=0.20, gt=0, le=0.5)


class PaperOpenRequest(BaseModel):
    symbol: Literal["^NSEI", "^NSEBANK"]
    side: Literal["long", "short"]
    stop_price: float = Field(gt=0)
    target_price: float = Field(gt=0)
    risk_fraction: float = Field(default=0.01, gt=0, le=0.02)
    multiplier: float = Field(default=1, gt=0)
    reason: str = Field(min_length=8, max_length=1000)


class PaperCloseRequest(BaseModel):
    trade_id: int = Field(gt=0)
    reason: str = Field(default="manual paper close", min_length=3, max_length=300)


def _validate_symbol(symbol: str) -> str:
    if symbol not in SYMBOL_NAMES:
        raise HTTPException(status_code=400, detail="Choose a supported index: ^NSEI or ^NSEBANK.")
    return symbol


def _load_prices(symbol: str, period: str, refresh: bool = False):
    try:
        return get_prices_with_cache(symbol, period, refresh=refresh)
    except MarketDataUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _load_requested_prices(symbol: str, period: str, refresh: bool):
    # Keep the no-refresh call shape simple for test and application overrides.
    return _load_prices(symbol, period, refresh=True) if refresh else _load_prices(symbol, period)


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return API health and data-provider descriptions."""
    return {
        "status": "ok",
        "service": "Nifty Lens",
        "market_provider": "Yahoo Finance via yfinance",
        "news_provider": "GDELT DOC API with Google News RSS fallback",
        "options_provider_status": (
            "Yahoo Finance options are ticker/expiry dependent; chains verified for AAPL, MSFT, SPY. "
            "No expiries observed for ^NSEI, ^NSEBANK, or RELIANCE.NS in the provider check."
        ),
        "as_of_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/live")
def live(symbol: str = Query("^NSEI"), interval_seconds: int = Query(60, ge=60, le=300)) -> dict[str, Any]:
    """Return a delayed 5-minute provider bar during NSE hours or cached daily data."""
    symbol = _validate_symbol(symbol)
    try:
        return get_live_snapshot(symbol, interval_seconds)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/live/status")
def live_status() -> dict[str, Any]:
    """Expose the current weekday/session polling policy."""
    return market_session_state()


@app.get("/api/syllabus")
def syllabus() -> dict[str, Any]:
    """Return coverage of the actual attached course syllabus."""
    return syllabus_coverage()


@app.get("/arima", include_in_schema=False)
def arima_lab_page() -> FileResponse:
    """Serve the dedicated classical time-series analysis dashboard view."""
    return FileResponse(APP_DIR / "index.html")


@app.get("/api/market")
def market(
    symbol: str = Query("^NSEI"),
    period: str = Query("6mo"),
    refresh: bool = Query(False),
) -> dict[str, Any]:
    """Return latest OHLCV and chart history from live data or explicitly stale cache."""
    symbol = _validate_symbol(symbol)
    if period not in PERIODS:
        raise HTTPException(status_code=400, detail=f"Unsupported period; choose from {', '.join(sorted(PERIODS))}.")
    frame, stale = _load_requested_prices(symbol, period, refresh)
    if len(frame) < 2:
        raise HTTPException(status_code=503, detail="At least two daily candles are required.")
    provenance = get_price_metadata(symbol, period)
    last, previous = frame.iloc[-1], frame.iloc[-2]
    latest_date = frame.index[-1]
    age = (datetime.now().date() - latest_date.date()).days
    chart_limit = {"1mo": 23, "3mo": 70, "6mo": 140, "1y": 260, "2y": 520, "5y": 1300}[period]
    return {
        "symbol": symbol,
        "name": SYMBOL_NAMES[symbol],
        "period": period,
        "source": provenance["source"],
        "stale": stale,
        "cache_status": provenance["cache_status"],
        "cache_age_seconds": provenance["cache_age_seconds"],
        "age_days": age,
        "retrieved_at": provenance["retrieved_at"],
        "latest": {
            "date": latest_date.strftime("%Y-%m-%d"),
            **{key.lower(): (float(value) if math.isfinite(float(value)) else None) for key, value in last.items()},
        },
        "previous": {"date": frame.index[-2].strftime("%Y-%m-%d"), "close": float(previous["Close"])},
        "history": frame_to_records(frame, chart_limit),
    }


@app.get("/api/forecast")
def forecast(symbol: str = Query("^NSEI"), refresh: bool = Query(False)) -> dict[str, Any]:
    """Return next-session Ridge estimate and identical-window holdout metrics."""
    symbol = _validate_symbol(symbol)
    frame, stale = _load_requested_prices(symbol, "5y", refresh)
    provenance = get_price_metadata(symbol, "5y")
    try:
        result = fit_ridge_forecast(frame)
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=f"Not enough usable daily data to fit the model: {exc}") from exc
    return {
        "symbol": symbol,
        "model": "Ridge regression on lagged daily log returns",
        "baseline": "Zero return / last close",
        "data_stale": stale,
        "cache_status": provenance["cache_status"],
        "cache_age_seconds": provenance["cache_age_seconds"],
        "retrieved_at": provenance["retrieved_at"],
        "forecast": {
            "target_date": result.target_date,
            "predicted_return": result.predicted_return,
            "predicted_close": result.predicted_close,
            "reference_close": float(frame["Close"].iloc[-1]),
            "reference_date": frame.index[-1].strftime("%Y-%m-%d"),
            "lower_80_percent": result.predicted_close * math.exp(result.residual_quantiles["lower_10_percent"]),
            "upper_80_percent": result.predicted_close * math.exp(result.residual_quantiles["upper_90_percent"]),
            "prediction_interval_method": (
                "10th–90th percentiles of errors from the chronological holdout, applied in log-return space; "
                "empirical interval, not guaranteed coverage"
            ),
            "interval_residual_observations": result.residual_quantiles["observations"],
        },
        "holdout_metrics": result.holdout_metrics,
        "baseline_metrics": result.baseline_metrics,
        "test_size": result.test_size,
        "warning": "Educational estimate, not financial advice. Daily market data and exchange calendars may be delayed or incomplete.",
    }


@app.get("/api/time-series")
def time_series_analysis(
    symbol: str = Query("^NSEI"),
    period: str = Query("5y"),
    refresh: bool = Query(False),
) -> dict[str, Any]:
    """Run stationarity, ARIMA-family fitting, and chronological holdout evaluation."""
    if symbol not in TIME_SERIES_SYMBOLS:
        raise HTTPException(status_code=400, detail="Choose a symbol from the supported Nifty, Bank Nifty, or supplied-stock datasets.")
    if period not in {"1y", "2y", "5y"}:
        raise HTTPException(status_code=400, detail="Choose a time-series sample period of 1y, 2y, or 5y.")
    try:
        frame, stale, provenance = get_time_series_prices(symbol, period, refresh=refresh)
    except MarketDataUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Time-series data unavailable: {exc}") from exc
    try:
        result = analyze_arima_lab(frame["Close"])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Time-series analysis unavailable: {exc}") from exc
    result.update({
        "symbol": symbol,
        "source": provenance.get("source"),
        "data_stale": stale,
        "cache_status": provenance.get("cache_status"),
        "cache_age_seconds": provenance.get("cache_age_seconds"),
        "retrieved_at": provenance.get("retrieved_at"),
        "provider_symbol": provenance.get("provider_symbol"),
        "provider_error": provenance.get("provider_error"),
        "dataset_modified_at": provenance.get("dataset_modified_at"),
        "name": TIME_SERIES_SYMBOLS[symbol]["name"],
    })
    return result


@app.get("/api/time-series/symbols")
def time_series_symbols() -> dict[str, Any]:
    """List symbols available through Yahoo plus supplied local CSV fallbacks."""
    return {
        "symbols": [
            {"symbol": symbol, "name": item["name"], "provider_symbol": item["yahoo"], "local_csv": item["csv"]}
            for symbol, item in TIME_SERIES_SYMBOLS.items()
        ]
    }


@app.get("/api/analysis")
def analysis(symbol: str = Query("^NSEI"), refresh: bool = Query(False)) -> dict[str, Any]:
    """Return empirical market-move scenarios, analytical levels, and strike ladder."""
    symbol = _validate_symbol(symbol)
    frame, stale = _load_requested_prices(symbol, "2y", refresh)
    provenance = get_price_metadata(symbol, "2y")
    try:
        result = analyze_scenarios(frame, symbol)
        technical = analyze_technical_context(frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Market analysis unavailable: {exc}") from exc
    result["technical_context"] = technical
    result["source"] = provenance["source"]
    result["data_stale"] = stale
    result["cache_status"] = provenance["cache_status"]
    result["cache_age_seconds"] = provenance["cache_age_seconds"]
    result["retrieved_at"] = provenance["retrieved_at"]
    result["age_days"] = max(0, (datetime.now().date() - datetime.strptime(result["latest_session"], "%Y-%m-%d").date()).days)
    result["data_warning"] = "Daily index candles may be delayed or revised; historical outcomes are not live odds."
    return result


@app.get("/api/levels")
def levels(symbol: str = Query("^NSEI"), refresh: bool = Query(False)) -> dict[str, Any]:
    """Return price-derived S/R and genuine-chain OI levels when available."""
    symbol = _validate_symbol(symbol)
    frame, stale = _load_requested_prices(symbol, "2y", refresh)
    chain = OPTION_CHAIN_PROVIDER.fetch_chain(symbol)
    try:
        result = analyze_support_resistance(frame, None if stale else chain)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Support/resistance unavailable: {exc}") from exc
    metadata = get_price_metadata(symbol, "2y")
    result.update({
        "symbol": symbol,
        "data_stale": stale,
        "retrieved_at": metadata.get("retrieved_at"),
        "source": metadata.get("source"),
        "option_chain_status": chain.get("status"),
    })
    return result


@app.get("/api/volatility")
def volatility(symbol: str = Query("^NSEI"), horizon: int = Query(1, ge=1, le=20)) -> dict[str, Any]:
    symbol = _validate_symbol(symbol)
    frame, stale = _load_requested_prices(symbol, "2y", False)
    try:
        result = forecast_volatility(frame, horizon=horizon)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Volatility estimate unavailable: {exc}") from exc
    result.update({"symbol": symbol, "data_stale": stale})
    return result


@app.get("/api/alerts")
def alerts(symbol: str = Query("^NSEI"), refresh: bool = Query(False)) -> dict[str, Any]:
    symbol = _validate_symbol(symbol)
    frame, stale = _load_requested_prices(symbol, "2y", refresh)
    result = detect_anomalies(frame)
    result.update({"symbol": symbol, "data_stale": stale})
    return result


@app.get("/api/signal")
def signal(symbol: str = Query("^NSEI"), refresh: bool = Query(False)) -> dict[str, Any]:
    """Build a paper-only directional research signal with a valid NO TRADE state."""
    symbol = _validate_symbol(symbol)
    frame, stale = _load_requested_prices(symbol, "5y", refresh)
    metadata = get_price_metadata(symbol, "5y")
    try:
        forecast_result = fit_ridge_forecast(frame)
        technical = analyze_technical_context(frame)
        level_result = analyze_support_resistance(frame)
        volatility_result = forecast_volatility(frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Signal inputs unavailable: {exc}") from exc
    chain = OPTION_CHAIN_PROVIDER.fetch_chain(symbol)
    result = build_signal(
        model_return=forecast_result.predicted_return,
        model_directional_accuracy=forecast_result.holdout_metrics.get("directional_accuracy"),
        levels=level_result,
        technical=technical,
        option_chain=chain,
        volatility=volatility_result,
        stale=stale,
    )
    expected_move = float(volatility_result["spot"]) * float(volatility_result["daily_volatility"])
    result["model"] = "Ridge lagged-return model on daily bars"
    result["forecast_return"] = forecast_result.predicted_return
    result["forecast_close"] = forecast_result.predicted_close
    result["expected_move_points"] = expected_move
    result["price_levels"] = level_result
    result["option_chain_status"] = chain.get("status")
    result["option_candidate"] = (
        select_contract(
            chain,
            "up" if forecast_result.predicted_return >= 0 else "down",
            risk_budget=2000.0,
            expected_move=expected_move,
        )
        if result["action"] != "NO TRADE" and chain.get("status") == "available"
        else {"status": "no_candidate", "reason": "No current real NSE index option chain is available or the signal abstained."}
    )
    if result["action"].startswith("PAPER BUY") and result["option_candidate"].get("status") != "paper_candidate":
        result["action"] = "PAPER DIRECTIONAL BIAS"
        result["reasons"].append("No option contract passed the real-data strike filter; no contract is selected.")
    result["source"] = metadata.get("source")
    result["retrieved_at"] = metadata.get("retrieved_at")
    result["paper_trading_only"] = True
    return result


@app.get("/api/backtest")
def backtest(symbol: str = Query("^NSEI"), refresh: bool = Query(False)) -> dict[str, Any]:
    symbol = _validate_symbol(symbol)
    frame, stale = _load_requested_prices(symbol, "5y", refresh)
    try:
        result = walk_forward_backtest(frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Backtest unavailable: {exc}") from exc
    result.update({"symbol": symbol, "data_stale": stale})
    return result


def _attach_option_snapshot_changes(symbol: str, chain: dict[str, Any]) -> dict[str, Any]:
    """Compare only with an earlier saved response for the same provider expiry."""
    summary = chain.setdefault("summary", {})
    provider_reason = chain.get("provider_reason") or chain.get("reason", "")
    chain["provider_reason"] = provider_reason
    summary["open_interest_change"] = None
    summary["volume_change"] = None
    chain["snapshot_change"] = {"status": "unavailable", "reason": "No earlier comparable local snapshot."}
    current_as_of = chain.get("as_of")
    current_expiry = chain.get("expiry")
    if not current_as_of or not current_expiry:
        return chain
    previous_item = next(
        (
            item for item in list_snapshots(symbol)
            if item.get("expiry") == current_expiry
            and item.get("as_of")
            and item["as_of"] < current_as_of
        ),
        None,
    )
    if previous_item is None:
        return chain
    try:
        previous = load_snapshot(symbol, previous_item["file"])
    except (ValueError, RuntimeError) as exc:
        chain["snapshot_change"] = {"status": "unavailable", "reason": f"Prior snapshot could not be read: {exc}"}
        return chain
    if previous is None:
        return chain
    current_summary = chain["summary"]
    previous_summary = previous.get("summary", {})
    current_oi = current_summary.get("open_interest")
    previous_oi = previous_summary.get("open_interest")
    oi_delta = current_oi - previous_oi if isinstance(current_oi, (int, float)) and isinstance(previous_oi, (int, float)) else None
    same_provider_date = current_as_of[:10] == previous_item["as_of"][:10]
    current_volume = current_summary.get("volume")
    previous_volume = previous_summary.get("volume")
    volume_delta = (
        current_volume - previous_volume
        if same_provider_date and isinstance(current_volume, (int, float)) and isinstance(previous_volume, (int, float))
        else None
    )
    prior_contracts = {
        row.get("contract_symbol"): row
        for row in previous.get("calls", []) + previous.get("puts", [])
        if row.get("contract_symbol")
    }
    contract_deltas = []
    for row in chain.get("calls", []) + chain.get("puts", []):
        old = prior_contracts.get(row.get("contract_symbol"))
        if old is None:
            continue
        old_oi, now_oi = old.get("open_interest"), row.get("open_interest")
        old_volume, now_volume = old.get("volume"), row.get("volume")
        contract_deltas.append({
            "contract_symbol": row["contract_symbol"],
            "open_interest_change": now_oi - old_oi if isinstance(now_oi, (int, float)) and isinstance(old_oi, (int, float)) else None,
            "volume_change": now_volume - old_volume if same_provider_date and isinstance(now_volume, (int, float)) and isinstance(old_volume, (int, float)) else None,
        })
    current_summary["open_interest_change"] = oi_delta
    current_summary["volume_change"] = volume_delta
    chain["snapshot_change"] = {
        "status": "available",
        "basis": "Current Yahoo response minus immediately prior saved response for the same ticker/expiry; not exchange-published change.",
        "previous_as_of": previous_item["as_of"],
        "open_interest_change": oi_delta,
        "volume_change": volume_delta,
        "volume_change_status": "same-provider-day" if same_provider_date else "unavailable-across-provider-days",
        "contracts": contract_deltas,
    }
    chain["reason"] = (
        f"{provider_reason} Local OI/volume differences compare this response with the prior saved snapshot "
        "for the same expiry; they are not exchange-published change fields."
    )
    return chain


@app.get("/api/options")
def options(
    symbol: str = Query("^NSEI", min_length=1, max_length=32),
    expiry: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    refresh: bool = Query(False),
    replay: bool = Query(False),
    snapshot: str | None = Query(None, max_length=128),
) -> dict[str, Any]:
    """Return an actual Yahoo chain when present; NSE index chains remain explicitly unavailable."""
    if replay:
        try:
            result = load_snapshot(symbol, snapshot)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if result is None:
            raise HTTPException(status_code=404, detail=f"No saved provider option snapshots exist for {symbol}.")
        return result
    if symbol in SYMBOL_NAMES:
        return OPTION_CHAIN_PROVIDER.fetch_chain(symbol)
    if not YFinanceOptionChainProvider._ticker_pattern.fullmatch(symbol):
        raise HTTPException(status_code=400, detail="Invalid Yahoo Finance ticker format.")
    result = YFINANCE_OPTION_PROVIDER.fetch_chain(symbol, expiry=expiry, refresh=refresh)
    if (
        result.get("status") == "available"
        and result.get("symbol") == symbol
        and result.get("provider") == YFinanceOptionChainProvider.provider_name
    ):
        _attach_option_snapshot_changes(symbol, result)
        save_snapshot(symbol, result)
    return result


@app.get("/api/paper/portfolio")
def paper_portfolio() -> dict[str, Any]:
    """Mark virtual positions with the latest provider bar available per index."""
    initial = PAPER_BROKER.portfolio()
    quotes: dict[str, dict[str, Any]] = {}
    data_status = {}
    for symbol in {row["symbol"] for row in initial["open_positions"] if row["symbol"] in SYMBOL_NAMES}:
        try:
            quote = get_live_snapshot(symbol, 60)
            if quote.get("price") is None:
                data_status[symbol] = f"unavailable: {quote.get('provider_error', 'no quote')}"
                continue
            data_status[symbol] = quote.get("status", "unknown")
            if quote.get("status") not in {"delayed_intraday", "daily_only"}:
                continue
            quotes[symbol] = {
                "price": float(quote["price"]),
                "timestamp": quote.get("timestamp"),
            }
        except ValueError as exc:
            data_status[symbol] = f"unavailable: {exc}"
    PAPER_BROKER.mark_positions(quotes)
    result = PAPER_BROKER.portfolio({symbol: quote["price"] for symbol, quote in quotes.items()})
    result["mark_data_status"] = data_status
    result["warning"] += " Marks use the latest observed provider bar, which may be a delayed 5-minute bar or the last daily close. Price paths between observations are unknown."
    return result


@app.post("/api/paper/open")
def paper_open(request: PaperOpenRequest) -> dict[str, Any]:
    """Open a virtual position at the latest non-stale provider bar."""
    quote = get_live_snapshot(request.symbol, 60)
    if quote.get("status") not in {"delayed_intraday", "daily_only"} or quote.get("price") is None:
        raise HTTPException(status_code=503, detail="A fresh provider quote is unavailable; stale cache cannot open a paper position.")
    entry = float(quote["price"])
    try:
        trade = PAPER_BROKER.open_position(
            symbol=request.symbol,
            side=request.side,
            entry_price=entry,
            stop_price=request.stop_price,
            target_price=request.target_price,
            reason=request.reason,
            risk_fraction=request.risk_fraction,
            multiplier=request.multiplier,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    trade["entry_source"] = f"Yahoo {quote.get('provider_interval', 'provider')} bar at {quote.get('timestamp')}; delayed and not an execution price"
    trade["paper_only"] = True
    return trade


@app.post("/api/paper/close")
def paper_close(request: PaperCloseRequest) -> dict[str, Any]:
    """Close a virtual position at its latest available daily close."""
    try:
        trade = PAPER_BROKER.get_trade(request.trade_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if trade["status"] != "open":
        raise HTTPException(status_code=409, detail="Paper position is already closed.")
    quote = get_live_snapshot(trade["symbol"], 60)
    if quote.get("price") is None:
        raise HTTPException(status_code=503, detail="No provider bar is available to value this paper close.")
    exit_price = float(quote["price"])
    try:
        result = PAPER_BROKER.close_position(request.trade_id, exit_price, request.reason)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["exit_source"] = f"Yahoo {quote.get('provider_interval', 'provider')} bar at {quote.get('timestamp')}; delayed and not an execution price"
    result["market_data_stale"] = quote.get("status") not in {"delayed_intraday", "daily_only"}
    result["paper_only"] = True
    return result


@app.get("/api/options/snapshots")
def option_snapshots(symbol: str = Query(..., min_length=1, max_length=32)) -> dict[str, Any]:
    try:
        return {"symbol": symbol, "snapshots": list_snapshots(symbol)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/options/strike-selection")
def option_strike_selection(
    symbol: str = Query(..., min_length=1, max_length=32),
    direction: Literal["up", "down"] = Query(...),
    risk_budget: float = Query(1000, gt=0, le=10_000_000),
    desired_abs_delta: float = Query(0.4, ge=0.1, le=0.9),
    expiry: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    refresh: bool = Query(False),
) -> dict[str, Any]:
    """Filter real Yahoo contracts by returned IV/derived delta and premium budget."""
    if not YFinanceOptionChainProvider._ticker_pattern.fullmatch(symbol):
        raise HTTPException(status_code=400, detail="Invalid Yahoo Finance ticker format.")
    chain = YFINANCE_OPTION_PROVIDER.fetch_chain(symbol, expiry=expiry, refresh=refresh)
    if chain.get("status") == "available" and chain.get("provider") == YFinanceOptionChainProvider.provider_name:
        _attach_option_snapshot_changes(symbol, chain)
        save_snapshot(symbol, chain)
    if chain.get("status") != "available" or chain.get("provider") != YFinanceOptionChainProvider.provider_name:
        return {
            "status": "no_candidate",
            "reason": chain.get("reason", "No current real provider chain is available."),
            "symbol": symbol,
            "direction": direction,
            "option_chain_status": chain.get("status", "unavailable"),
            "quote_freshness": chain.get("quote_freshness"),
            "paper_only": True,
        }
    summary = chain.get("summary", {})
    iv = summary.get("implied_volatility")
    spot = chain.get("spot")
    selected_expiry = chain.get("expiry")
    if not isinstance(iv, (int, float)) or iv <= 0 or not isinstance(spot, (int, float)) or spot <= 0 or not selected_expiry:
        candidate = {"status": "no_candidate", "reason": "The chain lacks a usable real IV, spot, or expiry."}
        expected_move = None
        target = stop = None
    else:
        try:
            expiry_date = datetime.strptime(selected_expiry, "%Y-%m-%d").date()
        except ValueError as exc:
            raise HTTPException(status_code=502, detail="Provider returned an invalid expiry date.") from exc
        days = max((expiry_date - datetime.now(timezone.utc).date()).days, 0.5)
        expected_move = float(spot) * float(iv) * math.sqrt(days / 365)
        target = float(spot) + expected_move if direction == "up" else float(spot) - expected_move
        stop = float(spot) - expected_move if direction == "up" else float(spot) + expected_move
        candidate = select_contract(
            chain,
            direction,
            risk_budget,
            expected_move,
            target=target,
            stop=stop,
            desired_abs_delta=desired_abs_delta,
        )
    if candidate.get("status") == "paper_candidate":
        candidate["quote_currency"] = next(
            (
                row.get("currency")
                for row in chain.get("calls", []) + chain.get("puts", [])
                if row.get("contract_symbol") == candidate.get("contract_symbol")
            ),
            None,
        )
    return {
        **candidate,
        "symbol": symbol,
        "direction": direction,
        "underlying_spot": spot,
        "expiry": selected_expiry,
        "expected_move_reference": expected_move,
        "target_reference": target,
        "stop_reference": stop,
        "iv_basis": "Yahoo reported IV; expected-move reference uses the chain's OI-weighted mean IV and calendar time to expiry.",
        "delta_basis": "Black–Scholes delta derived from returned Yahoo IV and last daily underlying close.",
        "provider_snapshot_at": chain.get("as_of"),
        "quote_freshness": chain.get("quote_freshness"),
        "paper_only": True,
        "caveat": "Educational filter only. Not a calibrated probability, recommendation, order, execution quote, or profit claim.",
    }


@app.post("/api/options/payoff")
def options_payoff(request: PayoffRequest) -> dict[str, Any]:
    """Calculate expiration payoff from explicit hypothetical user inputs."""
    try:
        return calculate_expiry_payoff(
            spot=request.spot,
            legs=[leg.model_dump() for leg in request.legs],
            points=request.points,
            range_fraction=request.range_fraction,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/options/contract-payoff")
def contract_options_payoff(request: ContractPayoffRequest, refresh: bool = Query(False)) -> dict[str, Any]:
    """Calculate an illustrative payoff from a currently returned real contract quote."""
    if not YFinanceOptionChainProvider._ticker_pattern.fullmatch(request.symbol):
        raise HTTPException(status_code=400, detail="Invalid Yahoo Finance ticker format.")
    chain = YFINANCE_OPTION_PROVIDER.fetch_chain(request.symbol, expiry=request.expiry, refresh=refresh)
    if chain.get("status") != "available":
        raise HTTPException(status_code=422, detail=chain.get("reason", "No live contract chain is available."))
    contract = next(
        (
            row
            for row in chain.get("calls", []) + chain.get("puts", [])
            if row.get("contract_symbol") == request.contract_symbol
        ),
        None,
    )
    if contract is None:
        raise HTTPException(status_code=422, detail="Contract was not present in the current displayed provider response.")
    bid, ask = contract.get("bid"), contract.get("ask")
    if isinstance(bid, (int, float)) and isinstance(ask, (int, float)) and bid > 0 and ask >= bid and ask > 0:
        premium = (bid + ask) / 2
        premium_basis = "Yahoo bid/ask midpoint"
    else:
        last_price = contract.get("last_price")
        if not isinstance(last_price, (int, float)) or last_price <= 0:
            raise HTTPException(status_code=422, detail="Contract has no usable two-sided quote or positive last trade.")
        premium = last_price
        premium_basis = "Yahoo last trade; may be stale"
    try:
        result = calculate_expiry_payoff(
            spot=chain["spot"],
            legs=[{
                "kind": contract["kind"],
                "side": request.side,
                "strike": contract["strike"],
                "premium": premium,
            }],
            points=request.points,
            range_fraction=request.range_fraction,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["source"] = f"{YFinanceOptionChainProvider.provider_name} contract {request.contract_symbol}"
    result["valuation"] = (
        f"Expiration intrinsic value less/plus {premium_basis}; quote currency per underlying share/unit; "
        "provider contract multiplier omitted."
    )
    result["premium_basis"] = premium_basis
    result["quote_currency"] = contract.get("currency") or "provider quote currency not supplied"
    result["contract_size"] = contract.get("contract_size") or "provider contract size not supplied"
    result["expiry"] = request.expiry
    result["contract_symbol"] = request.contract_symbol
    result["provider_snapshot_at"] = chain.get("as_of")
    result["contract_last_trade_at"] = contract.get("last_trade_at")
    result["quote_freshness"] = chain.get("quote_freshness")
    result["caveat"] = (
        f"Illustrative expiration payoff using {premium_basis} from Yahoo Finance and the latest underlying daily close. "
        "Yahoo quotes may be delayed and the selected contract's last trade may be stale. Assumes intrinsic value at "
        "expiry; excludes time value, lot size, fees, taxes, slippage, early exercise, and margin. Not trade advice."
    )
    return result


@app.get("/api/news")
def news(symbol: str = Query("^NSEI"), refresh: bool = Query(False)) -> dict[str, Any]:
    """Return recent finance headlines mapped to the next observed trading day."""
    symbol = _validate_symbol(symbol)
    try:
        sessions, sessions_stale = _load_requested_prices(symbol, "1y", refresh)
    except HTTPException as exc:
        raise HTTPException(status_code=503, detail=f"News alignment needs trading-session dates: {exc.detail}") from exc
    session_provenance = get_price_metadata(symbol, "1y")
    try:
        query = "Nifty stock market India" if symbol == "^NSEI" else "Bank Nifty banking India"
        articles, stale, collected_at, provider = get_cached_headlines(query=query, max_records=30, force_refresh=refresh)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    aligned = align_headlines(articles, sessions.index)
    aligned_by_key = {(item["title"], item["published_at"]): item for item in aligned}
    latest_observed = sessions.index[-1].date()
    result = []
    pending_count = 0
    for item in aligned:
        published = item.get("published_at", "")
        try:
            parsed = datetime.fromisoformat(published.replace("Z", "+00:00"))
            time_label = parsed.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%d %b")
        except ValueError:
            time_label = "RECENT"
        result.append({
            "title": item["title"],
            "url": item["url"],
            "source": item["source"],
            "published_at": published,
            "time_label": time_label,
            "feature_date": item["feature_date"],
            "alignment_pending": False,
        })
    for article in articles:
        key = (article.get("title", ""), article.get("published_at", ""))
        if key in aligned_by_key:
            continue
        try:
            published = datetime.fromisoformat(key[1].replace("Z", "+00:00"))
            local_published = published.astimezone(ZoneInfo("Asia/Kolkata"))
            if local_published.date() < latest_observed:
                continue
        except ValueError:
            continue
        pending_count += 1
        result.append({
            "title": article["title"],
            "url": article["url"],
            "source": article["source"],
            "published_at": key[1],
            "time_label": local_published.strftime("%d %b"),
            "feature_date": "NEXT SESSION PENDING",
            "alignment_pending": True,
        })
    return {
        "symbol": symbol,
        "source": provider,
        "stale": stale,
        "collected_at": collected_at,
        "session_data_stale": sessions_stale,
        "session_data_retrieved_at": session_provenance["retrieved_at"],
        "session_data_cache_status": session_provenance["cache_status"],
        "items": result[:12],
        "pending_count": pending_count,
        "message": "No finance headlines matched the filter or current observed session coverage.",
        "alignment": "Headlines without a later observed trading session are shown as pending, never assigned a guessed training date.",
    }


if APP_DIR.exists():
    app.mount("/", StaticFiles(directory=str(APP_DIR), html=True), name="dashboard")
