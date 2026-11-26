"""Leakage-aware classical ARIMA analysis for the interactive course lab."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from src.metrics import mae, rmse


MIN_OBSERVATIONS = 80
SEASONAL_PERIOD = 5


def _stationarity(values: pd.Series) -> dict[str, Any]:
    cleaned = values.dropna().astype(float)
    if len(cleaned) < 30:
        return {
            "observations": int(len(cleaned)),
            "adf": None,
            "kpss": None,
            "stationary_consensus": None,
            "error": "At least 30 observations are required for ADF/KPSS guidance.",
        }
    if float(cleaned.std(ddof=0)) < 1e-12:
        return {
            "observations": int(len(cleaned)),
            "adf": None,
            "kpss": None,
            "stationary_consensus": None,
            "error": "The series is constant; ADF/KPSS are undefined.",
        }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_result = adfuller(cleaned, autolag="AIC")
            kpss_result = kpss(cleaned, regression="c", nlags="auto")
        adf = {"statistic": float(adf_result[0]), "p_value": float(adf_result[1])}
        kpss_test = {"statistic": float(kpss_result[0]), "p_value": float(kpss_result[1])}
        consensus = adf["p_value"] < 0.05 and kpss_test["p_value"] >= 0.05
        return {
            "observations": int(len(cleaned)),
            "adf": adf,
            "kpss": kpss_test,
            "stationary_consensus": consensus,
            "error": None,
        }
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {
            "observations": int(len(cleaned)),
            "adf": None,
            "kpss": None,
            "stationary_consensus": None,
            "error": f"Stationarity tests failed: {exc}",
        }


def _correlation_plot_values(values: pd.Series, max_lags: int = 20) -> dict[str, list[float]]:
    cleaned = values.dropna().astype(float)
    lag_limit = min(max_lags, max(1, len(cleaned) // 2 - 1))
    if len(cleaned) < 5 or lag_limit < 1:
        return {"lags": [], "acf": [], "pacf": []}
    if float(cleaned.std(ddof=0)) < 1e-12:
        return {"lags": [], "acf": [], "pacf": []}
    acf_values = acf(cleaned, nlags=lag_limit, fft=True)
    pacf_values = pacf(cleaned, nlags=lag_limit, method="ywm")
    if not np.isfinite(acf_values).all() or not np.isfinite(pacf_values).all():
        return {"lags": [], "acf": [], "pacf": []}
    return {
        "lags": list(range(lag_limit + 1)),
        "acf": [float(value) for value in acf_values],
        "pacf": [float(value) for value in pacf_values],
    }


def _finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _fit_candidate(
    name: str,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    train: pd.Series,
    holdout: pd.Series,
    seasonal: bool = False,
) -> dict[str, Any]:
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitted = ARIMA(
                train,
                order=order,
                seasonal_order=seasonal_order if seasonal else (0, 0, 0, 0),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(method_kwargs={"maxiter": 200})
        forecast = np.asarray(fitted.forecast(steps=len(holdout)), dtype=float)
        if len(forecast) != len(holdout) or not np.isfinite(forecast).all():
            raise ValueError("Model returned non-finite holdout forecasts.")
        residuals = np.asarray(fitted.resid, dtype=float)
        residuals = residuals[np.isfinite(residuals)]
        model_df = order[0] + order[2] + (seasonal_order[0] + seasonal_order[2] if seasonal else 0)
        diagnostic_lags = min(10, max(1, len(residuals) // 5))
        ljung_box = acorr_ljungbox(
            residuals,
            lags=[diagnostic_lags],
            model_df=min(model_df, diagnostic_lags - 1),
            return_df=True,
        )
        parameters = {
            str(key): _finite_or_none(value)
            for key, value in zip(fitted.param_names, fitted.params)
        }
        converged = bool(getattr(fitted, "mle_retvals", {}).get("converged", True))
        return {
            "name": name,
            "order": list(order),
            "seasonal_order": list(seasonal_order) if seasonal else None,
            "status": "fitted" if converged else "fitted_with_warnings",
            "holdout_forecast": forecast.tolist(),
            "holdout_metrics": {"mae": mae(holdout, forecast), "rmse": rmse(holdout, forecast)},
            "aic": _finite_or_none(fitted.aic),
            "bic": _finite_or_none(fitted.bic),
            "parameters": parameters,
            "diagnostics": {
                "ljung_box_lag": diagnostic_lags,
                "ljung_box_statistic": _finite_or_none(ljung_box["lb_stat"].iloc[-1]),
                "ljung_box_p_value": _finite_or_none(ljung_box["lb_pvalue"].iloc[-1]),
                "residual_observations": int(len(residuals)),
                "residual_tail": residuals[-100:].tolist(),
                "converged": converged,
                "warnings": [str(item.message)[:240] for item in caught[:3]],
            },
        }
    except Exception as exc:
        return {
            "name": name,
            "order": list(order),
            "seasonal_order": list(seasonal_order) if seasonal else None,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}"[:400],
            "holdout_metrics": None,
            "aic": None,
            "bic": None,
            "parameters": {},
            "diagnostics": None,
        }


def analyze_arima_lab(close: pd.Series, dates: pd.Index | None = None) -> dict[str, Any]:
    """Compare classical models on a chronological fixed-origin holdout.

    Stationarity tests, differencing choice, ACF/PACF, and model parameters use
    only the training partition. The holdout is forecast from one fixed origin.
    """
    series = pd.Series(close, index=dates if dates is not None else close.index, dtype=float)
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(series) < MIN_OBSERVATIONS:
        raise ValueError(f"At least {MIN_OBSERVATIONS} valid daily closes are required; received {len(series)}.")
    if (series <= 0).any():
        raise ValueError("Close prices must be positive to use log-price models.")

    observed_dates = pd.DatetimeIndex(series.index)
    log_close_values = np.log(series.to_numpy(dtype=float))
    # Daily market dates are irregular (weekends and exchange holidays). Model
    # time is the observation sequence, so use an explicit integer index and
    # preserve source dates separately for the UI/evaluation labels.
    log_close = pd.Series(log_close_values, index=pd.RangeIndex(len(log_close_values)))
    holdout_size = max(20, min(60, int(round(len(log_close) * 0.2))))
    train, holdout = log_close.iloc[:-holdout_size], log_close.iloc[-holdout_size:]
    if len(train) < 60:
        raise ValueError("At least 60 training observations are required after the chronological split.")

    raw_stationarity = _stationarity(train)
    differenced = train.diff().dropna()
    difference_stationarity = _stationarity(differenced)
    if raw_stationarity["stationary_consensus"] is True:
        d = 0
        guidance = "ADF rejects a unit root and KPSS does not reject stationarity on training log-prices; use d=0 as a compact starting point."
    else:
        d = 1
        if difference_stationarity["stationary_consensus"] is True:
            guidance = "Training log-prices do not satisfy the ADF/KPSS stationarity consensus; their first difference does, so use d=1."
        else:
            guidance = "Training tests do not establish stationarity consensus; d=1 is a conservative first-difference starting point. Inspect plots and residuals."

    stationary_train = train.diff().dropna() if d == 1 else train
    correlations = _correlation_plot_values(stationary_train)
    specification: list[tuple[str, tuple[int, int, int], tuple[int, int, int, int], bool]] = [
        ("AR(1)", (1, 0, 0), (0, 0, 0, 0), False),
        ("MA(1)", (0, 0, 1), (0, 0, 0, 0), False),
        ("ARMA(1,1)", (1, 0, 1), (0, 0, 0, 0), False),
        (f"ARIMA(1,{d},1)", (1, d, 1), (0, 0, 0, 0), False),
    ]
    if len(train) >= 100:
        specification.append(
            (f"SARIMA(1,{d},1)x(1,0,1,5)", (1, d, 1), (1, 0, 1, SEASONAL_PERIOD), True)
        )

    model_results = [
        _fit_candidate(name, order, seasonal_order, train, holdout, seasonal)
        for name, order, seasonal_order, seasonal in specification
    ]
    successful = [item for item in model_results if item["status"].startswith("fitted")]
    baseline = np.repeat(float(train.iloc[-1]), len(holdout))
    for model in successful:
        log_forecast = np.asarray(model.pop("holdout_forecast"), dtype=float)
        close_forecast = np.exp(log_forecast)
        model["holdout_metrics"] = {
            "mae": mae(np.exp(holdout), close_forecast),
            "rmse": rmse(np.exp(holdout), close_forecast),
        }
        model["holdout_forecast_close"] = close_forecast.tolist()
    actual_close = np.exp(holdout.to_numpy(dtype=float))
    baseline_close = np.exp(baseline)
    selectable = [
        item for item in successful
        if item["bic"] is not None and item["order"][1] == d and item["diagnostics"]["converged"]
    ]
    best = min(selectable, key=lambda item: item["bic"]) if selectable else None
    if best:
        refit_order = tuple(best["order"])
        refit_seasonal = tuple(best["seasonal_order"]) if best["seasonal_order"] else (0, 0, 0, 0)
        try:
            refit = ARIMA(
                log_close,
                order=refit_order,
                seasonal_order=refit_seasonal,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(method_kwargs={"maxiter": 200})
            next_close = float(np.exp(np.asarray(refit.forecast(steps=1), dtype=float)[0]))
            best_name = best["name"]
            refit_status = "refit on full available history"
        except Exception as exc:
            next_close = float(series.iloc[-1])
            best_name = best["name"]
            refit_status = f"selected model full-history refit failed; no-change fallback: {type(exc).__name__}: {exc}"[:400]
    else:
        next_close = float(series.iloc[-1])
        best_name = None
        refit_status = "No candidate with a finite training BIC is available; next-session estimate is unavailable."

    return {
        "symbol_data": {
            "observations": int(len(series)),
            "training_observations": int(len(train)),
            "holdout_observations": int(len(holdout)),
            "training_start": str(observed_dates[0].date()),
            "training_end": str(observed_dates[len(train) - 1].date()),
            "holdout_start": str(observed_dates[len(train)].date()),
            "holdout_end": str(observed_dates[-1].date()),
            "reference_date": str(observed_dates[-1].date()),
            "reference_close": float(np.exp(log_close.iloc[-1])),
        },
        "transformation": "Natural log of daily close; forecasts and errors are reported in price units.",
        "stationarity": {
            "raw_log_close": raw_stationarity,
            "first_difference_log_close": difference_stationarity,
            "selected_d": d,
            "guidance": guidance,
            "training_only": True,
        },
        "identification": {
            **correlations,
            "series": stationary_train.tail(120).tolist(),
            "series_label": "Training log-price" if d == 0 else "First difference of training log-price",
            "confidence_band_95": 1.96 / np.sqrt(len(stationary_train)),
        },
        "seasonality": {
            "used": len(train) >= 100,
            "period": SEASONAL_PERIOD if len(train) >= 100 else None,
            "assumption": "Five observed trading sessions (weekly trading pattern), not calendar-week or intraday seasonality."
            if len(train) >= 100 else "Seasonal candidate omitted because the training sample is too short.",
        },
        "baseline": {
            "name": "Naive last training close, held fixed over the same holdout",
            "holdout_metrics": {
                "mae": mae(actual_close, baseline_close),
                "rmse": rmse(actual_close, baseline_close),
            },
            "holdout_close": baseline_close.tolist(),
        },
        "holdout_series": {
            "dates": [str(pd.Timestamp(value).date()) for value in observed_dates[len(train):]],
            "actual_close": actual_close.tolist(),
        },
        "models": model_results,
        "selected_model": best_name,
        "selection_method": f"Lowest training BIC among successfully fitted candidates with the selected differencing order d={d}; holdout metrics are not used for selection.",
        "next_session_forecast": {
            "predicted_close": next_close if best_name else None,
            "target_date": str((pd.Timestamp(observed_dates[-1]) + pd.offsets.BDay(1)).date()),
            "model": best_name,
            "refit_status": refit_status,
            "caveat": "Statistical estimate from log-close models; no guarantee, no execution signal, and business-day target is not an exchange calendar.",
        },
        "evaluation": {
            "method": "Fixed-origin multi-step chronological holdout; all holdout targets are later than training data.",
            "metric_units": "index points",
            "no_lookahead": True,
        },
        "diagnostic_caveat": "Ljung-Box tests residual autocorrelation, not overall model validity. A high p-value does not prove a model is correct.",
    }
