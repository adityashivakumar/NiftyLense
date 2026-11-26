"""Transparent mapping from the attached CS3216 syllabus to project evidence."""

from __future__ import annotations


SYLLABUS = {
    "course": "CS3216 — Time Series Analysis and Forecasting",
    "source": "Attached CS3216 - TSAF - Syllabus.pdf",
    "modules": [
        {
            "id": "M1",
            "title": "Time-series data and components",
            "status": "covered_with_gaps",
            "covered": [
                "Real daily index series, plots, trend and returns",
                "Additive/multiplicative decomposition",
                "ADF/KPSS stationarity checks and ACF/PACF dependence plots",
                "Moving trend summaries and technical context",
            ],
            "gaps": [
                "Vector-valued and multivariate time-series dependence is not implemented as a course lab.",
                "Time-series database design is discussed conceptually, not implemented.",
            ],
            "evidence": ["notebooks/01_eda_decomposition.ipynb", "src/technical.py"],
        },
        {
            "id": "M2",
            "title": "Smoothing and classical forecasting",
            "status": "covered",
            "covered": [
                "Last-value, seasonal-naive and moving-average baselines",
                "SES, Holt and additive Holt-Winters implementations",
                "MAE, RMSE and MAPE on chronological evaluation windows",
                "Additive/multiplicative decomposition in the EDA lab",
            ],
            "gaps": [],
            "evidence": ["notebooks/01_eda_decomposition.ipynb", "notebooks/02_smoothing_baselines.ipynb", "src/models/classical.py", "src/metrics.py"],
        },
        {
            "id": "M3",
            "title": "ARIMA and statistical models",
            "status": "covered_with_gaps",
            "covered": [
                "Training-only ADF/KPSS stationarity tests and first-difference guidance",
                "Training-only ACF/PACF identification plots",
                "Standalone AR(1), MA(1), ARMA(1,1), selected-d ARIMA and five-session SARIMA candidates",
                "Parameter estimates, AIC/BIC, Ljung-Box residual autocorrelation test and residual plot",
                "Fixed-origin chronological holdout comparison against a naive baseline using MAE/RMSE",
            ],
            "gaps": [
                "The dashboard uses a small predeclared candidate set rather than broad automated order selection.",
                "Seasonal differencing/order search, exogenous regressors and rolling refit evaluation are not implemented; five sessions is an explicit weekly-trading assumption.",
            ],
            "evidence": ["app/index.html · ARIMA lab tab", "api.py · /api/time-series", "src/models/arima_lab.py", "notebooks/03_arima_sarima.ipynb"],
        },
        {
            "id": "M4",
            "title": "Machine learning and applications",
            "status": "covered_with_gaps",
            "covered": [
                "Lagged regression and Random Forest forecasting",
                "Prophet optional workflow and chronological validation",
                "LSTM sequence-model lab and fixed random seeds",
                "Price-only robust-return anomaly flag in the dashboard",
            ],
            "gaps": [
                "XGBoost is an overview only; it is not installed or scored.",
                "GRU intuition, multivariate forecasting, and IoT/energy/health applications are not complete labs.",
                "Prophet and LSTM require optional packages and have not been fully benchmarked in the reported comparison.",
            ],
            "evidence": [
                "notebooks/04_ml_regression_trees.ipynb",
                "notebooks/05_prophet.ipynb",
                "notebooks/06_lstm.ipynb",
                "src/technical.py",
            ],
        },
        {
            "id": "M5",
            "title": "Multimodal time-series systems",
            "status": "partial",
            "covered": [
                "Leakage-safe next-session headline alignment and text sentiment/embedding helpers",
                "Price/text early and late fusion experiment scaffold",
                "Attention-based architecture smoke test",
            ],
            "gaps": [
                "Historical headline overlap is insufficient for a verified fused forecast result.",
                "Hybrid fusion, image-CNN, audio features, CNN-LSTM, and Transformer comparisons are not implemented.",
                "Healthcare, activity-recognition, and intelligent-transport examples are not project datasets.",
            ],
            "evidence": ["notebooks/07_multimodal_early_fusion.ipynb", "notebooks/08_multimodal_attention.ipynb", "src/news.py"],
        },
    ],
    "labs": [
        {"number": 1, "topic": "Real-series visualization and decomposition", "evidence": "notebooks/01_eda_decomposition.ipynb", "status": "implemented"},
        {"number": 2, "topic": "Moving-average and exponential-smoothing forecasts", "evidence": "notebooks/02_smoothing_baselines.ipynb", "status": "implemented"},
        {"number": 3, "topic": "MAE, RMSE and MAPE evaluation", "evidence": "notebooks/02_smoothing_baselines.ipynb; src/metrics.py", "status": "implemented"},
        {"number": 4, "topic": "ARIMA forecasting", "evidence": "ARIMA lab page: training-only stationarity/identification, AR/MA/ARMA/ARIMA fits and chronological holdout", "status": "implemented"},
        {"number": 5, "topic": "SARIMA forecasting", "evidence": "ARIMA lab page: predeclared (1,d,1)x(1,0,1,5) candidate when sample size allows; five observed trading sessions", "status": "implemented"},
        {"number": 6, "topic": "Regression and tree-based forecasting", "evidence": "notebooks/04_ml_regression_trees.ipynb", "status": "implemented"},
        {"number": 7, "topic": "Prophet forecasting", "evidence": "notebooks/05_prophet.ipynb", "status": "optional_dependency"},
        {"number": 8, "topic": "LSTM time-series prediction", "evidence": "notebooks/06_lstm.ipynb", "status": "optional_dependency"},
        {"number": 9, "topic": "Early multimodal fusion", "evidence": "notebooks/07_multimodal_early_fusion.ipynb", "status": "scaffolded_data_dependent"},
        {"number": 10, "topic": "Attention-based multimodal model", "evidence": "notebooks/08_multimodal_attention.ipynb", "status": "architecture_smoke_test_only"},
    ],
    "outcomes": [
        {"id": "CO1", "outcome": "Analyze time series, identify components, assess stationarity with visual/statistical tools.", "coverage": "covered", "evidence": "Notebook 01 and technical dashboard."},
        {"id": "CO2", "outcome": "Apply smoothing/classical forecasts and evaluate accuracy.", "coverage": "covered", "evidence": "Notebook 02 and shared metrics."},
        {"id": "CO3", "outcome": "Build and interpret ARIMA/SARIMA models.", "coverage": "covered_with_gaps", "evidence": "Interactive ARIMA lab and Notebook 03; compact candidate set without broad seasonal-order search."},
        {"id": "CO4", "outcome": "Evaluate ML/DL models on multimodal time series.", "coverage": "partial", "evidence": "Notebooks 04–08; optional/dependent paths lack a complete measured multimodal benchmark."},
    ],
    "addendum_features": [
        {"id": "F1", "name": "Live/delayed market feed", "status": "partial", "evidence": "Yahoo 5-minute bars during weekday session hours; cached/daily fallback is labelled; no official holiday calendar or exchange-certified feed."},
        {"id": "F2", "name": "Option-chain adapter, cache and replay", "status": "partial", "evidence": "Yahoo ticker-dependent chains and saved stale replay; NSE index chain is unsupported and no exchange restrictions are bypassed."},
        {"id": "F3", "name": "Support/resistance and OI levels", "status": "partial", "evidence": "Classic pivots, confirmed swings and close-density clusters; OI levels require a genuine currently available chain."},
        {"id": "F4", "name": "Price prediction", "status": "partial", "evidence": "Daily next-session Ridge estimate and holdout interval; no intraday model or guaranteed forecast."},
        {"id": "F5", "name": "Volatility forecast", "status": "partial", "evidence": "Past-only rolling standard deviation and expected-move range; GARCH is not implemented."},
        {"id": "F6", "name": "Strike selection", "status": "partial", "evidence": "Delta/IV and premium-budget filter over actual returned Yahoo contracts; no candidate when the chain or contract inputs are missing."},
        {"id": "F7", "name": "Explainable weighted signal / NO TRADE", "status": "implemented", "evidence": "Model holdout score, RSI, MACD, levels, chain PCR when present, stale-data and volatility abstention filters."},
        {"id": "F8", "name": "SQLite paper broker and journal", "status": "partial", "evidence": "Local virtual positions, risk sizing, estimated costs, marks, stop/target exits at observed closes and journal; no broker or order connection."},
        {"id": "F9", "name": "Walk-forward backtest", "status": "implemented", "evidence": "Chronological daily close rule with next-session exposure, turnover costs, win rate, profit factor, drawdown, Sharpe and equity curve."},
        {"id": "F10", "name": "Dashboard workspaces", "status": "implemented", "evidence": "Live, Chain, S/R, Signal, Paper Portfolio, Model Comparison and the dedicated ARIMA Lab tab."},
        {"id": "F11", "name": "Anomaly alerts", "status": "implemented", "evidence": "Past-only robust return-shock and provider-volume spike flags; descriptive, not causal."},
    ],
}


def syllabus_coverage() -> dict:
    """Return a JSON-safe course coverage map without overstating completion."""
    return SYLLABUS
