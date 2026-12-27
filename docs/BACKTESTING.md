# Cost-aware walk-forward backtesting

`backtester.py` evaluates the bot without connecting to MT5 or placing orders.
It uses chronological expanding folds: each fold trains only on data before its
test window, then evaluates the next unseen window. Signals are filled on the
next bar open, which avoids using the signal candle's close as an execution
price.

The shared feature pipeline uses price-relative EMA distance, percentage
momentum, ATR/price, and MACD/price rather than raw price-unit values. It also
adds ADX plus three leak-safe higher-timeframe features: trend direction,
fast/slow EMA gap, and higher-timeframe return. Labels use a dynamic price
hurdle of `label_atr_multiplier * ATR + spread_cost_pips_estimate`, with the
legacy `threshold` retained only as a compatibility floor.

On H4 and D1 configurations, `hour` and `day_of_week` are excluded from model
inputs because those calendar fields do not provide useful intraday timing
information at those bar sizes.

Risk sizing starts at `risk_per_trade` and automatically scales down from the
equity peak according to `drawdown_risk_steps`. The default schedule is 75% of
normal risk after 2% drawdown, 50% after 5%, and 25% after 8%, with a 25% risk
floor. This is applied in both the research simulator and live lot sizing.

## Input CSV

Export historical bars from MT5 with these columns:

```text
time,open,high,low,close,tick_volume
```

`time` may be epoch seconds or an ISO timestamp. At least 250 bars are required
for the feature warm-up and walk-forward training.

## Run

From the project directory:

```powershell
python backtester.py --csv EURUSD_M15.csv --symbol EURUSD --output backtest_report.json
```

Useful overrides:

```powershell
python backtester.py `
  --csv EURUSD_M15.csv `
  --symbol EURUSD `
  --folds 5 `
  --spread-pips 1.5 `
  --slippage-pips 0.2 `
  --min-confidence 0.55 `
  --output reports\eurusd_m15.json
```

## Reading the report

The JSON contains:

- **`folds`**: each train/test period, macro-F1, trade count, net pips,
  return, win rate, profit factor, drawdown, and ending balance.
- **`aggregate`**: the same trade metrics across all out-of-sample folds plus
  mean macro-F1.
- **`trades`**: every simulated trade and its exit reason (`target`, `stop`, or
  `horizon`).

Spread is charged on both sides of a round trip and slippage is charged on both
entry and exit. If a bar touches both stop and target, the stop is taken first
as a conservative assumption. Trades are single-position and risk is modeled
at `risk_per_trade` using the stop distance; this is a research backtest, not a
broker execution simulator.

## One-command multi-symbol cost stress (Increment 5)

`evaluate.py` runs walk-forward evaluation for every symbol CSV in a folder and
repeats trade simulation at 1x, 2x and 3x spread and slippage:

```powershell
python evaluate.py --data-dir data --output reports/increment5_evaluation.json
```

Data files must be MT5-exported CSVs named `<SYMBOL>_M15.csv`. Optionally put
`<SYMBOL>_H1.csv` next to them; if it is missing, H1 is resampled from M15.
Each fold trains the model once, then simulates the same out-of-sample
predictions at each cost level, so level-to-level differences come only from
costs. The report has per-symbol, per-cost aggregates and per-fold profit
factor, expectancy in R, max drawdown and trade count. `tools/make_synthetic_data.py`
can generate fake multi-year, multi-symbol files to test the harness only; do
not use synthetic data for a real go/no-go decision.

Do not enable live trading based on one report. Compare multiple symbols and
time periods, and require positive net return **after costs** across most folds
before moving to demo validation.
