"""Leakage-aware classical ML estimators for daily return prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import make_price_features
from src.metrics import directional_accuracy, mae, mape, rmse


@dataclass
class ForecastResult:
    """A model prediction paired with an identical-window baseline evaluation."""

    predicted_return: float
    predicted_close: float
    target_date: str | None
    holdout_metrics: dict[str, float]
    baseline_metrics: dict[str, float | int | None]
    test_size: int
    residual_quantiles: dict[str, float]


def _scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = actual - predicted
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "directional_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted))),
        "n_observations": int(len(actual)),
    }


def fit_ridge_forecast(prices: pd.DataFrame) -> ForecastResult:
    """Evaluate ridge vs zero-return on a chronological holdout, then refit."""
    features = make_price_features(prices)
    if len(features) < 45:
        raise ValueError("At least 65 daily prices are needed for a reliable feature window.")
    x = features.drop(columns="target_return")
    y = features["target_return"]
    split = max(1, int(len(features) * 0.8))
    split = min(split, len(features) - 1)
    model = make_pipeline(StandardScaler(), Ridge(alpha=2.0))
    model.fit(x.iloc[:split], y.iloc[:split])
    predictions = model.predict(x.iloc[split:])
    actual = y.iloc[split:].to_numpy()
    residuals = actual - predictions
    baseline = np.zeros_like(actual)
    test_dates = x.index[split:]
    previous_close = prices["Close"].reindex(test_dates).to_numpy(dtype=float)
    actual_close = prices["Close"].shift(-1).reindex(test_dates).to_numpy(dtype=float)
    predicted_close = previous_close * np.exp(predictions)
    baseline_close = previous_close * np.exp(baseline)
    holdout = {
        "mae": mae(actual_close, predicted_close),
        "rmse": rmse(actual_close, predicted_close),
        "mape": mape(actual_close, predicted_close),
        "directional_accuracy": directional_accuracy(actual_close, predicted_close, previous_close),
        "n_observations": int(len(actual_close)),
    }
    baseline_scores = {
        "mae": mae(actual_close, baseline_close),
        "rmse": rmse(actual_close, baseline_close),
        "mape": mape(actual_close, baseline_close),
        # A flat last-close forecast has no directional prediction to score.
        "directional_accuracy": None,
        "n_observations": int(len(actual_close)),
    }
    final_model = make_pipeline(StandardScaler(), Ridge(alpha=2.0))
    final_model.fit(x, y)
    next_return = float(final_model.predict(x.tail(1))[0])
    last_close = float(prices["Close"].iloc[-1])
    last_date = pd.Timestamp(prices.index[-1])
    target_date = None
    # Weekends are skipped; exchange holidays remain provider/calendar dependent.
    candidate = last_date + pd.offsets.BDay(1)
    target_date = candidate.strftime("%Y-%m-%d")
    return ForecastResult(
        predicted_return=next_return,
        predicted_close=last_close * float(np.exp(next_return)),
        target_date=target_date,
        holdout_metrics=holdout,
        baseline_metrics=baseline_scores,
        test_size=int(len(actual)),
        residual_quantiles={
            "lower_10_percent": float(np.quantile(residuals, 0.10)),
            "upper_90_percent": float(np.quantile(residuals, 0.90)),
            "observations": int(len(residuals)),
        },
    )


def compare_ridge_and_forest(prices: pd.DataFrame, test_fraction: float = 0.2) -> pd.DataFrame:
    """Compare Ridge and Random Forest on the same chronological holdout."""
    features = make_price_features(prices)
    x, y = features.drop(columns="target_return"), features["target_return"]
    split = min(max(int(len(features) * (1 - test_fraction)), 1), len(features) - 1)
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=2.0)),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=4, min_samples_leaf=4, random_state=42, n_jobs=-1),
    }
    rows = []
    for name, model in models.items():
        model.fit(x.iloc[:split], y.iloc[:split])
        prediction = model.predict(x.iloc[split:])
        rows.append({"model": name, **_scores(y.iloc[split:].to_numpy(), prediction)})
    rows.append({"model": "Zero-return baseline", **_scores(y.iloc[split:].to_numpy(), np.zeros(len(y) - split))})
    return pd.DataFrame(rows)
