# Multimodal Forecasting of the Indian Stock Market

## Abstract

This project studies daily Nifty 50 and Bank Nifty observations using descriptive time-series analysis, classical baselines, regression models and an optional news modality. The included browser demo retrieves current provider data and exposes its provenance and limitations. Forecasts are evaluated against a chronological zero-return baseline; results are educational and no profitability claim is made.

## Data and provenance

Price history is downloaded from Yahoo Finance (`^NSEI`, `^NSEBANK`) with `yfinance` and cached as daily OHLCV CSV files under `data/raw/`. The provider may revise data and does not guarantee real-time quotes. Headline metadata is requested from GDELT's public DOC API, with Google News RSS as a rate-limit fallback, and filtered for finance terms. Include retrieval timestamps and observed date coverage when reporting an experiment. Coverage is incomplete and is not equivalent to a curated Indian finance corpus.

The dashboard also estimates trailing historical scenario frequencies conditioned on the current volatility regime, reports Wilson uncertainty intervals, and displays one-standard-deviation reference levels. Technical context includes moving averages, RSI/MACD, realized volatility, a robust-return anomaly flag, swing support/resistance, and trailing empirical return quantiles. These are derived observations, not causal explanations or calibrated future probabilities. Yahoo Finance does not expose a usable NSE index option chain for the configured index symbols, so expiry, premium, open interest, volume, implied volatility, PCR, and max pain are intentionally unavailable. The nearby strike ladder is approximate arithmetic, not a valid-contract list. A separate hypothetical payoff tool takes user-entered premiums; it is not a market quote.

## Method

1. Inspect price, log-return, volume, rolling moments and missing observations; compare additive and multiplicative decomposition. Run ADF/KPSS on price and return series, and inspect ACF/PACF before choosing a small ARIMA/SARIMA search.
2. Benchmark last-value and seasonal-naive forecasts alongside moving average, SES/Holt/Holt-Winters and regression. Use chronological expanding-window evaluation; never shuffle rows.
3. Generate lagged-return, rolling volatility, RSI, MACD, volume-change and calendar features from information available at prediction time. Fit scalers only inside the training fold.
4. Align text observations to the next observed trading session. News after the 15:30 IST close and weekend/holiday news must not enter same-day features. Compare price-only, text-only and fused models on identical dates before claiming additional signal.

## Results (live run on 2026-11-26)

The table below was generated from a live Yahoo Finance 5-year Nifty 50 download. Each model was evaluated one step at a time over the same 242-session test window, 2025-12-02 through 2026-11-26. Ridge and Random Forest were refit on each expanding training prefix. The baseline predicts the previous close. Scores are in index points except MAPE and directional accuracy.

| Model | MAE (points) | RMSE (points) | MAPE | Directional accuracy |
|---|---:|---:|---:|---:|
| Ridge on lagged returns | 167.797 | 221.589 | 0.696% | 47.5% |
| Last-close baseline | 168.198 | 221.590 | 0.698% | N/A (flat forecast) |
| Random Forest | 169.218 | 226.502 | 0.702% | 52.9% |

The measured CSV, including source, retrieval timestamp and exact test dates, is `results/final_comparison.csv`. These numbers are a reproducible snapshot, not permanent ground truth: Yahoo may revise historical data. A flat last-close forecast has no direction, so its directional accuracy is not applicable rather than zero. Ridge's small MAE improvement comes with effectively unchanged RMSE and weaker directional accuracy; this is weak evidence, not a robust predictive or trading edge. The current headline feed contains recent stories only; because those have no later observed session in the price history, they are marked pending and deliberately excluded from historical model scoring. Do not claim that news fusion improved performance without overlapping, historically aligned headline data.

## Discussion and limitations

Daily index returns are noisy, non-stationary across regimes and difficult to predict. A complex model may fail to beat the naive baseline; that is a valid result. Headline sentiment can add no measurable value because of source selection, sparse coverage, publication-time ambiguity, the efficient incorporation of public information and regime changes. News alignment uses observed sessions, so an article with no later observed session is intentionally marked pending rather than assigned to a guessed date. The small lexicon feature is a baseline only; FinBERT and sentence embeddings require separately validated, optional dependencies.

## Syllabus mapping

The attached CS3216 syllabus has five modules, four outcomes, and ten Part A lab programs. The interactive coverage map is available in the dashboard and from `/api/syllabus`; it names evidence and gaps for every module. Labs 1–10 map to notebooks 01, 02, 02, 03, 03, 04, 05, 06, 07, and 08, with notebook 09 used for the final comparison.

| Course module | Covered evidence | Gaps / evidence limits |
|---|---|---|
| M1: Time-series data and components | Notebook 01 plots, trend, decomposition, ADF/KPSS, ACF/PACF; dashboard rolling indicators | Vector/multivariate dependence and time-series database design are not implemented as labs |
| M2: Smoothing and classical forecasts | Moving average, SES, Holt, Holt-Winters helpers; chronological MAE/RMSE/MAPE | Full treatment of all decomposition/model variants is not claimed |
| M3: ARIMA and statistical models | Notebook 03 compact ARIMA/SARIMA selection and residual diagnostics | Small predeclared candidate set; no exhaustive standalone AR/MA/ARMA catalogue |
| M4: ML and applications | Ridge/tree, optional Prophet/LSTM, expanding time-series validation, anomaly flag | XGBoost overview only; GRU, multivariate and non-finance application labs absent; Prophet/LSTM not fully benchmarked |
| M5: Multimodal systems | Next-session news alignment, text features, early/late fusion scaffold, attention smoke test | No overlapping historical headline benchmark; no image/audio/CNN-LSTM/Transformer implementation or healthcare/activity/transport examples |
| CO1–CO3 | EDA/stationarity, smoothing/metrics, ARIMA/SARIMA evidence above | CO3 remains compact rather than exhaustive |
| CO4 | ML/DL and multimodal notebooks | Partial: optional, architecture-only and data-dependent paths have no complete measured multimodal benchmark |

Part B is evidenced by the real-world daily-index comparison in notebook 09 and the measured results above. It is not evidence of a trading edge.

## Market-context and payoff features

Swing zones use unique 3-left/3-right local extrema confirmed by candles already observed, grouped within 0.4% of spot; support comes from swing lows below spot and resistance from swing highs above spot. The range panel translates trailing daily log-return 10th/90th percentiles to current spot. The anomaly flag uses a median/MAD robust z-score against the prior 60 returns. All are descriptive heuristics and may be absent with short or incomplete OHLC data. Headline links provide reported context only; the app does not state that headlines caused price movements.

The payoff calculator computes expiration intrinsic value from user-supplied spot, strikes, premiums, sides and quantities. It excludes contract multiplier/lot size, fees, taxes, slippage, early exercise, margin and liquidity; its best/worst values are limited to the displayed underlying-price interval. It does not import or fabricate live option-chain data.

## Deployment

The Docker image uses a non-root runtime user, minimal runtime requirements, a health endpoint, and a persistent named cache volume. `docker compose up --build -d` starts the local container. Public hosting still requires an operator-managed TLS/reverse proxy, request controls, monitoring, and an authorized market-data/option-chain provider; no production host or exchange feed is provisioned by this project.

## Conclusion

The project is a reproducible experimental framework, not a market recommendation. In this measured price-only comparison, Ridge slightly improves MAE but does not consistently improve the broader metrics. Multimodal benefit remains unmeasured until a historical headline corpus overlaps the price training and test periods. Historical scenario frequencies and volatility bands are not calibrated market probabilities or personalized targets/stops.
