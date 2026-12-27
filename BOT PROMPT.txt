# Task: Evolve my MT5 bot into a cost-aware scalping system, delivered incrementally

## Context
My MT5 bot is a single-symbol M15 system with H1 higher-timeframe features, a deterministic breakout/EMA/ADX gate, and an AI filter. A code review found correctness problems: an H1 lookahead leak, a too-short H1 fetch, backtest/live mismatch, and optimistic costs.

I want to move toward scalping (M1/M5), using ideas from three kinds of sources: trading-education videos, the BabyPips School of Pipsology, and a DayTrading.com scalping overview. None of these sources provides backtest evidence. Their labels such as "best" or "highest win rate" are marketing, not results. Every idea is a **hypothesis to test**. Most retail scalping strategies fail after costs. The goal is a system that survives honest testing, not one that looks good in a backtest. A "this has no edge" result is valid and valuable.

The live engine needs Windows MT5 and can't run here. Verify through unit tests, synthetic data and the backtester. Say explicitly when something can only be checked on live MT5.

## Domain facts the system must respect
- **Retail FX is quoted by my broker, not by "the" market.** Prices, spreads and fills come from my broker's feed. Backtest on broker data and broker costs, never generic data.
- **Spread is a real cost and varies.** It widens at rollover, in the quiet Sydney/early-Asian hours, and around news. Buys fill at the ask and sells at the bid, and stops trigger on the side actually quoted. A short stop can be hit early by the spread alone, so never model stops on mid prices.
- **Costs set the break-even win rate.** With risk of 1R, a reward of RR, and a round-trip cost of c in R, the break-even win rate is (1 + c) / (1 + RR). A 2R target needs more than 33% wins before costs, and more after. Scalps have small stops, so c is large.
- **Stops can slip or gap.** Model slippage and gap fills on stops, and distinguish market, limit and stop orders.
- **Sessions matter.** Liquidity and volatility differ by session and overlap, and by day of week. Measure this in my data first, then gate on it only if the data supports it.
- **Instruments differ.** Pip size, digits, pip value, contract size, minimum lot, stops level and freeze level differ across FX pairs, JPY pairs, gold and indices. Read them from MT5 `symbol_info`. Never hard-code pip assumptions.
- **Execution quality varies by broker.** Brokers may route trades differently (A-Book, B-Book, hybrid), and labels like DD/NDD/STP/ECN say little. Measure real fills (slippage, rejections, requotes, latency, spread at entry) instead of trusting the label.
- **Volume in forex is incomplete.** FX is decentralised, so MT5 tick volume is only a proxy for activity at my broker. Treat any volume signal as weak and test it against a no-volume baseline.
- **Repainting traps.** Swing highs/lows, the ZigZag indicator, fractals, divergences, Fibonacci swings, daily pivots and Heikin Ashi all have confirmation lag, may redraw the latest point, or depend on the day boundary. Each must be built so it uses only information available at the decision bar's close.
- **Heikin Ashi hides real prices.** Use it only as a trend/filter input. Stops, entries and fills always use real OHLC and bid/ask.
- **Drawdown is asymmetric.** A 50% loss needs a 100% gain to recover. Set risk limits with that math in mind.

## Prerequisite
The correctness work must be done and green first: H1 fetch fix, close-time H1 merge (no leak), one shared feature/gate pipeline for backtest and live, a live-matching simulator, and an honest walk-forward harness. If anything is missing, do it first and tell me. Scalping results on a broken backtester are meaningless.

## Hard rules
1. `live_trading` stays `false`. No code path may place real orders.
2. One increment at a time, in order. Don't start the next until the current gate passes.
3. One commit or change set per increment.
4. Tests first for bug fixes. Every new feature or signal gets a **lookahead test** proving it uses only information available at the decision bar's close.
5. Reserve the most recent ~20% of data as a final holdout. Don't touch it before Increment 11, and tell me each time it is used.
6. Judge every candidate **after costs** at 1x, 2x and 3x spread/slippage. A result that only works at 1x is a fail.
7. Control for data-snooping: log every variant tested and report the count. Never present the best of many as if it were the only one tried.
8. Don't change strategy parameters unless an increment says to. Flag consequences before acting, especially on saved model files, config schema and any change that makes backtest numbers worse. Worse-but-honest numbers are the expected outcome. Report them.
9. After each increment, send the report below and stop. Continue without asking only if the gate passed and there are no open risks.
10. **Canonical first.** Implement each published strategy exactly as its source describes, with the source's own parameters, and record it as the canonical version. Test the canonical version before trying variants. Variants count toward the variant total. Never tune a canonical rule just to rescue a failing result.

## Report format after every increment
- **Changed:** files and what changed (3-5 bullets)
- **Tests:** added/updated, pass/fail counts
- **Gate:** the condition and the evidence
- **Metrics (after costs, 1x/2x/3x):** profit factor, expectancy in R, max drawdown, trades per day, actual win rate **and the break-even win rate after costs**, average cost as % of average stop distance
- **Variants tested so far:** running count
- **Risks / decisions for me**

## Increments

### 0. Trading plan, baseline and safety
- Write `SPEC.md`: instruments, timeframes, sessions, max risk per trade/day/week, the list of strategy hypotheses, the definition of success, and **kill criteria** (the results at which a hypothesis is dropped).
- Confirm `live_trading: false`. Fix any failing tests. Save a baseline backtest to a results file. Add `GLOSSARY.md`.
- **Gate:** tests green, baseline saved, `SPEC.md` exists and I've approved it.

### 1. Instrument-aware, timeframe-generic engine
- Read pip size, digits, tick value, contract size, volume limits, stops level and freeze level from MT5 symbol info, behind an interface that can be mocked in tests.
- Make timeframe a config parameter (M1, M5, M15) through features, labels, backtester and live engine. Remove hard-coded 15-minute assumptions.
- Keep H1 (and optionally M15) as higher-timeframe context with close-time merging.
- **Gate:** M15 results reproduce exactly. M5 and M1 run end to end on a sample. Position-size tests pass for an FX pair, a JPY pair, gold and an index, and match an independent pip-value/position-size calculation.

### 2. Realistic cost and fill model
- Use real bid/ask or tick data if the broker provides it. If not, tell me, and use a conservative variable-spread model by time of day.
- Model: spread widening at rollover and around news, stops filled on the correct side, slippage and gap fills on stops, entry latency, commission and swap.
- Report cost per trade as a fraction of the average stop distance, per timeframe, and the resulting break-even win rate for a 1R:1R, 1R:1.5R and 1R:2R trade.
- **Gate:** tests on scripted trades show costs and fill sides applied correctly, including a stop triggered by spread alone. If costs exceed about 25-30% of the average stop on a timeframe, flag it as likely unprofitable.

### 3. Measure sessions, then gate on them
- First **describe**, don't gate: tables of trade count, spread, ATR and expectancy by hour, session, overlap and day of week (broker time, DST-correct) for a simple baseline strategy.
- Then add gating only where the data supports it: session windows, rollover blackout, news blackout (explicit no-trade default if the calendar fetch fails), and a spread gate (skip when spread exceeds a set fraction of the expected move).
- Add a regime filter against consolidation and false breakouts: ADX with Wilder smoothing, Bollinger band-width percentile, ATR percentile, range compression.
- **Gate:** each filter must improve expectancy per trade after costs out of sample, not just cut the trade count. Report removed trades vs expectancy change per filter.

### 4. Strategy module library (each tested alone)
Use a common interface: each module returns direction, stop distance and target distance per bar. Evaluate each separately through the walk-forward harness. Start with the canonical versions:

- **a. RSI + 200-EMA pullback (M1, and M5 as a second test).** Buy: price above the 200-EMA, RSI falls below 40 (but not below 25), then crosses back above 40; enter at the close of the crossing candle. Stop at the swing low of the preceding move, target 2x the risk. Sell is the mirror: price below the 200-EMA, RSI rises above 60 (but not above 75), then crosses back below 60; stop at the swing high, target 2x the risk. Use only confirmed swing points, and skip trades whose stop distance is too small relative to the spread.
- **b. EMA 7/14 crossover with support/resistance break (M5).** Buy when the EMA-7 crosses above the EMA-14 and a support/resistance level breaks. Stop behind the nearest local low (high for sells). Exit when the EMA-7 crosses back. Treat this as a **baseline to beat**, since other sources report that plain MA crossovers fail.
- **c. Volume and price-action spike.** Buy or sell on a tick-volume spike with confirming price action after a quiet range. Test against the same signal with no volume condition. Keep it only if the volume condition adds expectancy.
- **d. ZigZag swing direction.** Only a **non-repainting, confirmed-pivot** version is allowed (a pivot counts only after N bars confirm it). Use it to define trend direction, combined with a separate entry trigger. Never use the live, redrawing last leg.
- **e. Session-open breakout** (pre-open range, breakout with retest)
- **f. Range mean reversion** (Bollinger extremes plus RSI/Stochastic RSI, only in range regime)
- **g. Trend pullback** (trend bias plus pullback to a short EMA)
- **h. Heikin Ashi trend filter** (real OHLC for execution)
- **i. Divergence** (RSI/MACD, with swing points used only after their confirmation lag)
- **j. Candlestick triggers** (hammer, three line strike) as confirmation features only
- **k. Fibonacci and pivot levels** as location features (prior-day pivots with a broker-time day boundary)
- **l. Breakout and false-breakout fade** (failed break of a range, immediate reversal)
- Elliott wave and harmonic patterns are out of scope unless I ask, because they are subjective and prone to repainting.
- **Gate:** a table of all modules per symbol and fold, after costs, showing actual vs break-even win rate. Drop any module not positive at 2x costs in a majority of folds. Report how many variants were tried.

### 5. Multi-timeframe and cross-asset context
- Higher-timeframe trend state with strict close-time alignment.
- Optional hypotheses if data allows: currency strength computed from my own data, correlation between pairs, USD-index proxy. Each is a candidate feature to ablate, not an assumption.
- **Gate:** every context feature passes a lookahead test. Keep only those that improve out-of-sample expectancy.

### 6. Scalp-specific exits
- Compare, under the same harness: fixed R:R (including the 2R used by the canonical RSI strategy), ATR-scaled targets, time stops, partial close plus breakeven, and trailing stops.
- Choose on training folds only and report sensitivity to each parameter.
- **Gate:** profit factor stays stable if each parameter moves ±20%.

### 7. Labels and model
- Triple-barrier labels matched to the real stop, target and time stop of the surviving strategy.
- Calibrated probabilities, with the threshold chosen out of sample (no fixed 0.55).
- Ablation: strategy alone vs strategy + AI filter. If the filter doesn't beat the strategy alone out of sample, remove it and tell me.
- Retrain on a daily or weekly schedule. Promote a new model only if it beats the current one on walk-forward expectancy.
- **Gate:** the improvement holds on all folds' out-of-sample data.

### 8. Execution robustness
- Fetch bars incrementally with a cache instead of re-downloading history every cycle.
- Check live spread before sending. Use explicit max deviation and handle requotes, rejections, partial fills and stale data with logged retries. Respect stops-level and freeze-level limits.
- Log per trade: intended vs filled price, slippage, spread at entry, latency, rejection reason.
- **Gate:** tests with a mocked MT5 interface for each failure mode.

### 9. Risk layer
- Per-trade risk, daily and weekly loss limits, max trades per day, and a consecutive-loss circuit breaker.
- Check margin and leverage before entry, and stop-out distance.
- Cap exposure per currency across correlated pairs and total open risk.
- A kill switch that flattens positions and disables entries when drawdown or error-rate limits trip.
- Make limits configurable so they can mimic a prop-firm style daily/max-drawdown rule if I choose.
- Add an offline Kelly/ATR sizing cross-check (not in the live path).
- **Gate:** tests that every limit blocks entries correctly, including at the boundary.

### 10. Robustness
- Parameter-sensitivity surfaces for the main parameters.
- Monte Carlo resampling of trade order and costs to estimate drawdown distribution and risk of ruin.
- **Gate:** results are stable across resamples and not dependent on one narrow parameter peak.

### 11. Final holdout
- Run the frozen system once on the untouched holdout.
- **Gate:** I judge pass/fail. Suggested bar (tell me if you'd change it): profit factor above 1.2 after 2x costs, positive expectancy in a majority of folds and symbols, a few hundred trades behind each headline number, and the holdout within a reasonable range of walk-forward results. If it fails, say so plainly.

### 12. Demo run and journal
- Per-trade journal comparing each demo trade with its backtest equivalent.
- Runbook for a minimum 4-week demo on a VPS, with a weekly review template (slippage, rejections, spread, drift from backtest).
- You do not decide to go live. I do, based on demo vs backtest match, starting at 0.1-0.25% risk at most. Treat demo fills as a best case: live execution may be worse.

## Start
Check the prerequisite and report its status. Then do Increment 0. Don't start Increment 1 until you've sent me the Increment 0 report.