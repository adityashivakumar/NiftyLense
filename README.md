# Nifty Lens — Indian market forecasting lab

A course-aligned research dashboard and forecasting pipeline for Nifty 50 and Bank Nifty. The browser UI is plain HTML, CSS and JavaScript; the API and reusable research code are Python. Daily candles and delayed 5-minute bars are fetched from Yahoo Finance through `yfinance`, cached locally and labelled with source/session provenance. Headlines come from GDELT with a Google News RSS fallback. Technical context, empirical scenarios, ranked support/resistance, a next-session forecast and interval, OHLCV activity proxies, a ticker-dependent Yahoo options explorer, a historical option snapshot replay, explainable research signals, anomaly alerts, and a SQLite paper portfolio/backtest are available. The project is for learning—not investment advice or live trading.

## Run it

Python 3.10+ is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Use the dashboard views—Live, Chain, S/R, Signal, Paper Portfolio, Model Comparison and ARIMA Lab—to inspect the daily chart and latest available quote, volatility-conditioned historical scenarios, linked headlines, levels, holdout-evaluated forecasts, option data and backtest. The ARIMA Lab is a dedicated page at [http://127.0.0.1:8000/arima](http://127.0.0.1:8000/arima) and is also available as a dashboard tab. Select an index and history window to run stationarity tests, differencing guidance, ACF/PACF, classical model fits, residual diagnostics and chronological holdout comparison. The options explorer displays only contracts returned by Yahoo for a selected ticker/expiry. A direct provider check observed chains for AAPL/MSFT/SPY, but no expiries for `^NSEI`, `^NSEBANK` or `RELIANCE.NS`; this can change and is not a guarantee of current availability. The paper portfolio is local and virtual. The first live request needs internet access; provider errors and stale cache fallbacks remain visible.

### Optional API checks

```powershell
python -m pytest
```

API endpoints: `/api/health`, `/api/live?symbol=%5ENSEI`, `/api/live/status`, `/api/market`, `/api/forecast`, `/api/time-series?symbol=%5ENSEI&period=5y`, `/api/analysis`, `/api/levels`, `/api/volatility`, `/api/signal`, `/api/alerts`, `/api/backtest`, `/api/options`, `/api/options/snapshots`, `POST /api/options/contract-payoff`, `POST /api/options/payoff`, `GET /api/paper/portfolio`, `POST /api/paper/open`, `POST /api/paper/close`, `/api/news`, and `/api/syllabus`.

### Interactive ARIMA Lab

The dedicated ARIMA Lab uses the cached Yahoo daily-close feed first. It supports `^NSEI`, `^NSEBANK`, ITC, LT, SBIN, HDFCBANK, ICICIBANK, INFY, BANKNIFTY, RELIANCE, TCS, and NIFTY50; stock Yahoo symbols are mapped to their `.NS` tickers. The **Refresh Yahoo & run** button bypasses the normal five-minute fetch cache. Yahoo returns daily history here, not a guaranteed real-time/intraday exchange feed. If Yahoo cannot return usable data and there is no usable provider cache, the lab falls back to the corresponding supplied file in `data/raw/` and displays that provenance, the last observation date, local file timestamp, and Yahoo error. These ten CSVs are included in the Docker image; refresh only replaces downloaded provider caches and never overwrites the supplied source files.

The lab logs the positive close series, creates a chronological 80/20-style split (holdout capped at 60 sessions and no smaller than 20), then runs ADF and KPSS on training log-prices and their first difference. Daily dates are irregular because weekends and market holidays are skipped, so model fitting uses an explicit integer observation index; original source dates are preserved for train/holdout labels and charts. This removes statsmodels' unsupported-date-index forecast error without inventing trading dates. Differencing guidance is a training-only heuristic: d=0 when both tests support stationarity; otherwise d=1, with the disagreement explained. ACF/PACF are calculated only on the training transformation. The fixed candidate set includes ARIMA(1,0,0) as AR(1), ARIMA(0,0,1) as MA(1), ARIMA(1,0,1) as ARMA(1,1), ARIMA(1,d,1), and, when there are at least 100 training observations, SARIMA(1,d,1)x(1,0,1,5). The seasonal period means five observed trading sessions; it is an assumption, not a discovered or guaranteed market cycle.

Parameters, AIC/BIC, optimizer status, residual tail, and Ljung-Box statistics/p-values are returned per candidate. Fits that produce forecasts but do not confirm optimizer convergence are explicitly marked `fitted_with_warnings`, shown with their warning, and excluded from next-model selection. Holdout forecasts are fixed-origin multi-step estimates and are compared in index points with the naive last training close on exactly the same future observations. The next-session candidate is selected by training-only BIC among successfully fitted, converged candidates sharing the selected differencing order (never holdout MAE), then refitted on all available history; holdout metrics therefore remain reserved for out-of-sample comparison. AIC/BIC should be compared only for models fit to a compatible target/sample. Failed model fits are returned explicitly; fewer than 80 valid closes produce an HTTP 422 instead of placeholder output. The small predeclared candidate set is educational, not exhaustive order search. There is no seasonal differencing/order search, exogenous-variable model, intraday seasonality, calibrated prediction interval, or rolling parameter refit. ADF/KPSS have limited power on short/regime-changing financial data, and Ljung-Box only tests residual autocorrelation; none of these diagnostics validate future performance.

### Addendum F1–F11 feature coverage

The syllabus endpoint and Coursework panel report the implementation status feature by feature. F1 uses Yahoo 5-minute bars during weekday NSE hours, with bounded 60–300 second browser polling, a process/disk cache, daily fallback outside session, and explicit delayed/stale/unavailable labels. The weekday clock is not an official exchange calendar; Yahoo is not an exchange-certified real-time feed. F2 saves only successful Yahoo option-chain responses as local snapshots and supports an explicitly stale replay. There is deliberately no NSE scraping or restriction bypass. F3 combines previous-session classic pivots, confirmed 2-left/2-right swing extrema and close-density clusters; top OI levels use provider aggregate OI only when a genuine chain exists. F4 is a daily Ridge next-session forecast with chronological holdout errors and empirical residual interval. F5 uses past-only trailing 20-session realized volatility and square-root-of-time expected ranges; GARCH is not installed or claimed.

F6 filters actual returned contracts by available Black–Scholes delta, reported IV and a premium-risk budget; this is a paper-analysis filter, not an execution recommendation, and returns no candidate if required real inputs are missing. F7 combines model holdout score, RSI, MACD, nearby levels and provider PCR when available; stale inputs, extreme volatility, insufficient independent evidence or low agreement produce NO TRADE. Its confidence is a heuristic score, not a calibrated probability. F8 stores virtual positions and journal notes in `data/paper_trades.db`, sizes by risk/capital after estimated costs, and marks/exits against observed bars only when the Paper Portfolio view polls. Gaps between bars, realistic fills, lot sizes, taxes and exchange fees are not modeled; the account is single-user local state. F9 is a chronological price-only next-session exposure rule with costs and win rate, profit factor, drawdown, Sharpe and equity curve; it does not backtest options or claim live fills. F10 now includes Live, Chain, S/R, Signal, Paper Portfolio, Model Comparison and the dedicated ARIMA Lab tab. F11 flags past-only robust return shocks and provider-volume spikes. Alerts and signals describe observations; they do not establish why a market moved.

Paper endpoints accept only Nifty 50/Bank Nifty indices, take entry/exit marks from the latest eligible Yahoo provider bar, and do not accept broker orders or connect accounts. Opening a paper position is rejected when a stale/unavailable quote is returned. Closing a paper position can use a stale last provider bar and returns a stale marker. Stop/target checks are based on observed bars, not hidden intrabar paths. To keep the SQLite state across container restarts, preserve the existing `data` volume; do not share the database between concurrent app instances.

### Options and scenario analysis

Scenario percentages are empirical trailing one-day frequencies conditioned on whether current 20-session volatility is above or below the aligned historical median. Each historical event threshold uses volatility known before that session. Wilson 95% intervals and sample counts are shown. Up/down/range are mutually exclusive; the high-volatility frequency overlaps these buckets and is separate. These are descriptive conditional frequencies, not calibrated forward probabilities. The technical panel reports price/volume observations only: it does not infer a causal reason for a market move. Support/resistance is the nearest confirmed three-left/three-right swing clusters within 0.4% of spot; those are reference zones, not guarantees. A trailing empirical 10th–90th return-quantile envelope is historical and not calibrated future coverage. Target and stop/invalidation values remain symmetric one-standard-deviation references, not trade instructions. The nearby strike ladder uses illustrative 50-point Nifty / 100-point Bank Nifty arithmetic and is not a verified contract list.

The options provider uses Yahoo's actual ticker/expiry chain response. Direct checks on 2026-11-26 returned expiries and populated chains for AAPL, MSFT and SPY, but no expiry list for `^NSEI`, `^NSEBANK`, or `RELIANCE.NS`; this can change and does not guarantee future provider availability. For a returned chain, displayed strike contracts are actual rows nearest the underlying daily close; summary OI, volume, PCR, IV, max pain, ATM and top-OI strikes use the full returned expiry. Yahoo supplies no direct OI/volume change fields; after multiple successful local snapshots the app calculates differences against the previous saved same-expiry snapshot. OI deltas are snapshot-to-snapshot; volume deltas are only shown when both captures share the same provider calendar date because volume resets by session. Without a comparable saved snapshot, changes remain unavailable. Bid/ask/last and per-contract trade times are source fields; Yahoo data can be delayed. Greeks are explicitly derived Black–Scholes European approximations using Yahoo IV, last daily close, calendar days, a 4% risk-free-rate assumption and zero dividends; they are not provider Greeks and omit American exercise and other market details. Strike filtering uses actual returned contract premium, reported IV and derived delta, with a user-entered budget and an expected-move reference; it returns no candidate when required inputs are absent. No figures are synthesized when a ticker or expiry has no chain. Each actual contract row can produce an illustrative single-leg expiry payoff using a bid/ask midpoint (or last trade when no usable two-sided quote exists), the provider's underlying daily close, and the selected contract. It still assumes execution at that observed mark and excludes contract multiplier, fees, time value, and other market details. The separate manual payoff tool continues to use user-entered assumptions. Headlines are source-linked context and are not treated as measured causal drivers or as features in the current price-only probabilities/forecast.

## What the forecast means

The demo fits a ridge regression to lagged daily log returns, compares reconstructed close forecasts with a last-close baseline on the same chronological holdout, and refits on all currently available observations for the next-session estimate. Its displayed empirical 80% interval applies the 10th/90th percentile log-return residuals from that out-of-sample holdout to the estimate; it is not guaranteed coverage, and the holdout is not a large-sample calibration study. MAE/RMSE are in index points; MAPE and directional accuracy are reported too. The forecast is a statistical illustration, not a promise or a recommendation. Test metrics use only the holdout; feature construction uses past values only. Yahoo index data is daily, not a real-time exchange feed, and may be delayed or revised.

## Project map

```text
app/                    Responsive HTML/CSS/JS dashboard
src/data.py             Download, cache, clean and split OHLCV data
src/news.py             GDELT/RSS collection, finance filtering and safe alignment
src/technical.py        Indicators, confirmed swing levels, empirical ranges/anomaly flags
src/scenarios.py        Volatility-regime conditional frequencies and reference levels
src/options/__init__.py Provider boundary and hypothetical payoff calculations
src/options/            Real Yahoo chains, saved snapshots, Black–Scholes and strike filters
src/levels/             Pivot, confirmed swing, density and available OI levels
src/live/                Bounded Yahoo polling policy and cached daily fallback
src/signals/             Explainable weighted paper signal and abstention
src/trading/             SQLite paper broker, costs and walk-forward backtest
src/alerts/              Past-only return/volume anomaly detection
src/syllabus.py         Coverage map for the attached CS3216 syllabus
src/features.py         Leakage-aware indicators and lagged features
src/validation.py       Chronological and expanding-window splits
src/metrics.py          MAE, RMSE, safe MAPE and directional accuracy
src/models/             Classical and ML forecasting helpers
src/models/arima_lab.py Training-only AR/MA/ARMA/ARIMA/SARIMA identification and holdout diagnostics
notebooks/              Nine syllabus/lab notebooks
tests/                  Unit and API contract tests
report/                 Coursework methodology and result template
data/raw/               Ten supplied CSV datasets plus ignored Yahoo-download caches
data/live/              Intraday provider cache (ignored by git)
data/options/           Actual provider snapshots and replay (ignored by git)
data/paper_trades.db    Local virtual account and journal (ignored by git)
```

## Attached syllabus and honest coverage

The attached CS3216 syllabus has five 9-hour modules, four course outcomes, and ten Part A lab programs. The UI shows the mapping; `GET /api/syllabus` returns machine-readable details. Labs 1–10 map respectively to notebooks 01, 02, 02, 03, 03, 04, 05, 06, 07, and 08. Notebook 09 is the shared final comparison. The course map distinguishes implemented labs from optional dependencies, architecture-only smoke tests, and data-dependent work.

Module 1 covers visualization, decomposition, trends, dependence plots, and stationarity tests; vector/multivariate dependence and time-series database design remain gaps. Module 2 covers naive/moving-average baselines, SES/Holt/Holt-Winters helpers, additive/multiplicative decomposition, and accuracy metrics. Module 3 covers compact ARIMA/SARIMA experiments and residual diagnostics; it is not an exhaustive AR/MA/ARMA search. Module 4 includes regression, Random Forest, Prophet and LSTM notebooks; Prophet/LSTM remain optional and have not been fully benchmarked, and XGBoost/GRU/multivariate and non-finance application labs are gaps. Module 5 includes safe text alignment, fusion scaffolding and an attention architecture smoke test; there is no verified fusion score without overlapping historical news, and hybrid/image/audio/CNN-LSTM/Transformer or healthcare/activity/transport examples are not implemented. See the API/UI coverage map for the exact topic-level evidence and gaps.

Run notebooks from the repository root after installing the requirements. Some model libraries (Prophet, TensorFlow, FinBERT and sentence-transformers) are intentionally optional: the core dashboard and tests do not require heavyweight downloads. The notebooks explain optional paths and must report missing dependencies rather than silently fabricate results.

To run a particular deep-learning/text lab, install only its extra, for example `python -m pip install torch transformers sentence-transformers prophet tensorflow`. The first transformer/embedding call downloads model weights and requires internet access; fit PCA and all scalers on training data only.

## Data and limitations

- Yahoo Finance is a third-party source with no uptime or freshness guarantee. `^NSEI` and `^NSEBANK` provide daily candles, not an exchange-certified real-time quote. Scenario endpoints return whether the candle history came from a stale cache.
- Volume-based "directional imbalance" and price-volume trend are OHLCV proxies only; volume signed by close-to-close movement is not order-book imbalance, actual participant supply/demand, or a forecast of future flows. NSE index volume may be missing/zero, in which case these proxies are explicitly unavailable. No future supply/demand is claimed.
- Successful market responses are reused for `MARKET_CACHE_TTL_SECONDS` (default 300 seconds) to reduce repeated upstream calls; the dashboard refresh control bypasses that TTL. Provider retrieval time and cache status are returned separately from the latest trading-session date.
- Yahoo option-chain availability and contract responses are cached in-process for five minutes; the options panel separates API snapshot/cache age from each contract's last-trade timestamp. Refresh bypasses the cached response.
- Data and source-retrieval metadata are cached in `data/raw/`. A cache is not reported as fresh when a live request fails; disk fallback is marked stale, and its original retrieval timestamp is preserved where available.
- GDELT's public news service has coverage and rate limitations; Google News RSS is used as a fallback. Recent article metadata is cached under `data/processed/`. For historical experiments, provide `data/raw/headlines.csv` with `title` and `published_at` columns. Headlines published after 15:30 Asia/Kolkata, and headlines on non-trading days, are assigned to the next available observed trading session. This mapping is tested. Collection failures are visible.
- An empty news result is not evidence that no news exists. Sentiment is a transparent lexicon proxy in the core pipeline; FinBERT/embeddings are optional research extensions.
- Stock returns are noisy and regime-dependent. A more complex model can lose to the naive baseline; discuss that honestly. Do not use this project as financial advice.

## Reproducibility

Seeds are fixed where randomness is used. Splits are chronological and scalers fit to training data only. Raw provider responses are not guaranteed immutable; record the source and retrieval timestamp when presenting results. No credentials are needed.

## Container deployment

The repository includes a non-root Docker image and persistent local data volume configuration for a small single-instance deployment:

```powershell
docker compose up --build -d
docker compose logs -f
```

The service listens on port 8000 and exposes `/api/health` for container health checks. For public hosting, terminate TLS at a managed reverse proxy, configure request limits and provider-specific caching, monitor upstream failures, and persist the `data` volume. The included container is a production-oriented packaging baseline, not a managed public deployment: upstream providers have no SLA, daily Yahoo data is not real-time, and no exchange option-chain API credentials/provider are configured.
