# Market Time-Series Forecasting (yfinance)

Streamlit application that loads live OHLCV for a chosen ticker and range via
`yfinance`, applies user-selected transforms, trains an LSTM or Transformer
under a chronological split, and reports test metrics against a naive baseline
and an optional walk-forward ARIMA baseline. A long/flat backtest and a
one-step forecast are included.

The transform, windowing, model, and evaluation logic live in `src/` and are
independent of any single ticker. The app is a UI over that library.

## Network requirement

Outbound access to Yahoo Finance (`query1` / `query2.finance.yahoo.com`) is
required at fetch time. No dataset is bundled. Automated tests cover everything
downstream of the fetch with a synthetic OHLCV fixture (`tests/test_pipeline.py`).

## Repository layout

```
yfinance-forecast-app/
├── src/
│   ├── config.py          # hyperparameters, training presets, period map
│   ├── data_loader.py     # yfinance fetch and column normalization
│   ├── transforms.py      # returns, differencing, features, ADF, decomposition
│   ├── dataset.py         # chronological split, train-only scaling, windows
│   ├── model.py           # LSTM, Transformer (dynamic input size)
│   └── evaluate.py        # train loop, metrics, ARIMA, backtest
├── app/
│   └── streamlit_app.py   # UI (six tabs)
├── tests/
│   └── test_pipeline.py
└── requirements.txt
```

## Run

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Example tickers: `AAPL`, `MSFT`, `TSLA`, `^GSPC`, `BTC-USD`.

## Sidebar controls

| Control | Options |
|---------|---------|
| Period | 1mo, 3mo, 6mo, YTD, 1y, 2y, 3y, 5y, 10y, max, or custom dates |
| Interval | 1d, 1wk, 1mo |
| Target | log return or percent return; optional differencing order \(d\in\{0,1,2\}\) |
| Features | rolling mean/vol (3, 12), momentum 12 |
| Sequence length \(L\) | 5–60 |
| Network | LSTM or Transformer |
| Training budget | Fast (12 ep / patience 4), Standard (25 / 6), Full (40 / 8) |
| ARIMA | optional walk-forward baseline (default on) |

Identical fetch requests are cached for one hour. Pipeline results are kept in
session state so tabs remain populated after the first successful run. A banner
is shown when sidebar settings diverge from the stored run.

## Tabs

1. **Price** — OHLC and volume.
2. **Stationarity** — transformed target, ADF test, additive decomposition.
3. **Training** — loss curve, test RMSE / MAE / directional accuracy vs baselines.
4. **Backtest** — long/flat equity vs buy-and-hold; Sharpe annualization matched to interval (\(A\in\{252,52,12\}\)).
5. **Forecast** — one-step network forecast and implied next price.
6. **Methodology** — equations and leakage rules used by the pipeline.

## Leakage rules

1. Split is chronological (70% / 15% / 15%), never a random shuffle.
2. Feature mean and standard deviation are estimated on the training block only.
3. Windows may use earlier history across a boundary; labels stay within the owning split.

These behaviors are covered in `tests/test_pipeline.py`.

## Tests

```bash
pytest tests/
```

Coverage: transform identities, ADF on controlled series, NaN-free feature frames,
chronological ordering, train-only scaler, window label bounds, LSTM/Transformer
forward shapes. The live `yfinance` call is not mocked in CI.

## Limits

- Thin or short listings can yield too few bars for the chosen \(L\) and split.
- Training is CPU-bound inside the Streamlit session with capped epochs.
- ARIMA order is fixed \((2,0,1)\) with fallback \((1,0,0)\), not auto-selected.
- The backtest is a single-signal, fixed-cost illustration, not a trading system.
- Forecasts are model outputs, not investment advice.
