# Increment 0 Trading Specification

## Instruments
- Primary validation instrument: EURUSD.
- Later instruments must use MT5 `symbol_info` for pip size, digits, tick value,
  contract size, volume limits, stops level, and freeze level.
- Candidate classes: FX majors, JPY pairs, gold, and indices.
- No instrument assumption may be hard-coded in sizing or stop logic.

## Timeframes
- Baseline and initial strategy work: M15.
- Scalping candidates: M1 and M5.
- Higher-timeframe context: H1, with M15 as an optional context.
- H1 and M15 features must be aligned at completed-bar close time.

## Sessions
- Sessions are measured in broker time with DST handled by the broker feed.
- Initial work will compare Sydney, Tokyo, London, New York, overlaps,
  rollover-adjacent periods, and day of week.
- No session gate is enabled until out-of-sample expectancy improvement is shown.
- If a news calendar cannot be fetched, any configurable news blackout default
  is fail-safe: no entries.

## Risk Limits
- Maximum per-trade risk: 1% of equity, initially configurable.
- Maximum daily loss: 3% of equity.
- Maximum weekly loss: 4% of equity.
- Maximum concurrent positions: 3.
- Maximum total open risk: 5% of equity.
- Kill switches must flatten positions and disable entries for configured
  drawdown or error-rate limits.
- Live trading remains disabled: `live_trading: false`.

## Strategy Hypotheses
1. RSI plus 200-EMA pullback on M1 and M5.
2. EMA 7/14 crossover with support/resistance break on M5.
3. Tick-volume spike with price-action confirmation, tested against no-volume baseline.
4. Confirmed, non-repainting ZigZag swing direction.
5. Session-open breakout with pre-open range and retest.
6. Bollinger-extreme/RSI/Stochastic range mean reversion.
7. Trend pullback to a short EMA.
8. Heikin Ashi as a trend filter only; real OHLC for execution.
9. Confirmed-swing RSI/MACD divergence.
10. Hammer and three-line-strike confirmation features.
11. Prior-day pivot and Fibonacci location features.
12. Range-failure breakout fade.

All hypotheses are unproven candidates. Elliott wave and harmonic patterns are
out of scope unless explicitly requested.

## Definition of Success
- Results are reported after 1x, 2x, and 3x spread/slippage costs.
- A headline result must include profit factor, expectancy in R, max drawdown,
  trades per day, actual win rate, and break-even win rate.
- A fold is positive only when profit factor is above 1.0 and expectancy is
  positive.
- A candidate is retained only if it remains positive at 2x costs in a majority
  of walk-forward folds.
- The suggested final holdout bar is profit factor above 1.2 after 2x costs,
  positive expectancy in a majority of folds and symbols, several hundred trades
  behind the headline result, and holdout behavior reasonably close to the
  walk-forward result. The final pass/fail decision remains mine.

## Kill Criteria
- Any result only profitable at 1x costs is dropped.
- A strategy not positive at 2x costs in a majority of folds is dropped.
- A 1R:1R, 1R:1.5R, or 1R:2R result is dropped if actual win rate is below
  the corresponding cost-adjusted break-even win rate.
- Cost above roughly 25-30% of average stop distance flags the timeframe as
  likely unprofitable.
- A live versus backtest mismatch, H1 lookahead leak, missing holdout isolation,
  or shared-pipeline failure stops further increments.
- Poor live/demo fill matching can invalidate the strategy even if backtest
  metrics pass.

## Increment 0 Baseline
- Baseline report: `reports/baseline_increment0.json`
- Synthetic EURUSD M15 data is baseline validation data, not broker data.
- Live engine results require real MT5 demo/live fills and broker historical
  data; Windows MT5 cannot be validated in this environment.
- The most recent 20% of available data is reserved for Increment 11 and must
  not be used before then.

## Increment 0 Approval Gate
This gate requires:
1. Existing tests to pass.
2. `reports/baseline_increment0.json` to exist.
3. This specification to exist.
4. Explicit user approval of this specification.

## Increment 1 Status
- Instrument metadata is normalized behind `instrument.SymbolInfoProvider`.
- MT5 symbol fields include point/digits, pip size, tick size/value, contract
  size, volume limits and step, stops level, and freeze level.
- Base timeframes M1, M5, M15, M30, H1, H4, and D1 are config-driven.
- H1 close-time merging remains shared by live and backtest feature pipelines.
- M15 reproduction is saved in `reports/increment1_m15_reproduction.json`.
- M5/M1 synthetic smoke reports are saved separately and do not represent edge.

## Increment 2 Status
- Realistic cost/fill primitives are implemented in `cost_model.py`.
- The simulator applies entry spread/slippage, quoted-side stop triggers,
  adverse stop fills, rollover and quiet-session spread widening, commission,
  and swap hooks.
- Reports now include actual win rate, break-even win rate, trades per day,
  and average cost as a fraction of stop distance.
- Broker tick/bid/ask data is still required for live validation.

## Increment 3 Status
- Session tables are produced for broker-time session and day-of-week
  measurement; spread, ATR, and trade expectancy are reported.
- Wilder ADX, ATR percentile, Bollinger-width percentile, and range compression
  are available as filters.
- Rollover, news, session, spread, and regime gates remain disabled until
  out-of-sample evidence supports them.

## Increment 4 Status
- Twelve canonical strategy modules use a common direction/stop/target interface.
- Canonical RSI, EMA crossover, volume spike, confirmed ZigZag, session breakout,
  range reversion, trend pullback, Heikin Ashi, divergence, candlestick,
  pivot location, and false-breakout fade modules are implemented.
- Module evaluation is isolated from the AI model and runs in 1x/2x/3x cost stress.
- Synthetic module results are not evidence of edge; real broker data is required.

## Increment 5 Status
- Strict close-time H1 context remains the established higher-timeframe feature.
- Owned-data currency-strength and USD-proxy candidates are implemented without
  external assumptions.
- Pair correlation is available behind the same close-time alignment interface.
- Synthetic ablations did not retain a candidate feature: the lone HTF-return
  2x positive result came from only one trade and is not statistically robust.

## Increment 6 Status
- Fixed-R, ATR-scaled, time-stop, partial/breakeven, and trailing exits are
  compared under the same walk-forward folds and cost levels.
- Time-stop support and ±20% parameter variant generation are implemented.
- Synthetic exit comparison is not an edge result; every current model failed
  at 2x costs on the available synthetic slice.

## Increment 7 Status
- Triple-barrier labels use stop, target, and time barriers with real OHLC.
- Probability calibration and out-of-sample threshold selection are available.
- Strategy-only versus strategy-plus-AI ablation is reported at 1x/2x/3x.
- Daily or weekly retraining is configurable; model promotion uses expectancy
  rather than a fixed confidence threshold.

## Increment 8 Status
- Live bar fetching is cached incrementally behind a symbol/timeframe key.
- Entry checks reject stale ticks and spreads above the configured maximum.
- Requotes, rejections, partial fills, slippage, and filling mode retries are
  logged with intended and filled price/volume fields.
- Stops-level and freeze-level handling remains broker-side and tested through
  mocked order retry behavior.

## Increment 9 Status
- Per-trade, daily, weekly, consecutive-loss, currency exposure, and total open
  risk limits are implemented with exact-boundary tests.
- The kill switch supports drawdown and error-rate limits and disables entries.
- Limits are configurable for prop-firm-style rules.
- Kelly/ATR cross-checking is offline-only and remains outside the live path.

## Increment 10 Status
- Parameter surfaces vary main ATR stop/target parameters at ±20%.
- Monte Carlo resampling shuffles synthetic trade returns reproducibly.
- Drawdown percentiles and 20% drawdown risk-of-ruin are reported.
- The synthetic 2x-cost surface was unstable and is not promoted.

## Increment 11 Status
- The latest 20% chronological slice is reserved and executed only once.
- Synthetic holdout machinery ran once but the gate failed.
- Real broker/MT5 data is required before this gate can pass.

## Increment 12 Status
- Per-trade demo-to-backtest comparison fields are implemented.
- The minimum four-week demo runbook and weekly review template are included.
- Demo fills are treated as a best case, not evidence of live-fill quality.
- Live trading remains disabled and requires an explicit future user decision.

## Revised Task Prerequisite Status
- Existing unit suite: 152 tests pass.
- H1 close-time merge, shared feature pipeline, mockable instrument interface,
  cost/fill model, and walk-forward harness are present.
- Missing for this revised task:
  - `reference/turtle_breakout.pine` is not present in the worktree.
  - DST-safe 17:00-17:00 New York trading-day aggregation is not implemented.
  - Broker server offset derivation and US/server DST transition tests are not
    implemented.
- Until the Pine source is supplied, canonical Turtle implementation and
  Pine parity testing cannot begin.

## Revised Increment 0 Plan
### Instruments and Timeframes
- FX majors, JPY pairs, gold, indices, M1/M5/M15/M30.
- Instrument metadata comes only from MT5 `symbol_info`.

### Trading-Day Rules
- Trading day: 17:00 New York to 17:00 New York.
- Broker offset must be derived from broker timestamps, never fixed.
- Zone information must handle US DST and broker-server DST independently.
- Discard the partial first loaded trading day.

### Hypotheses
1. Canonical Daily Donchian Turtle breakout, canonical 20/10 bands and 20-day
   Wilder ATR with 2x ATR stop.
2. RSI plus 200-EMA pullback.
3. EMA 7/14 crossover with support/resistance break.
4. Tick-volume and price-action spike.
5. Confirmed-pivot ZigZag trend.
6. Session-open breakout.
7. Range mean reversion.
8. Trend pullback.
9. Heikin Ashi filter.
10. Divergence.
11. Candlestick confirmation.
12. Fibonacci/pivot location.
13. Breakout false-breakout fade.

### Fill Models
- Idealized: signal/indicator level.
- Conservative: executable bid/ask after confirmed-bar alert.
- Both 1x/2x/3x cost levels must be reported.

### Success and Kill Criteria
- 2x-cost positive expectancy in a majority of walk-forward folds.
- No candidate with positive performance only at 1x proceeds.
- Turtle stops at 2x ATR and 10-day channel exit are separate from scalps.
- Real broker bid/ask/tick data is required for holdout validity.
- Synthetic data is not evidence of edge.

### Safety
- `live_trading` remains false.
- The most recent 20% remains reserved for Increment 11.

## Increment 1 Revised Status
- M1, M5, M15, and M30 are config-timeframe values across synthetic/export paths.
- `trading_day.py` provides DST-safe 17:00 New York day keys and completed-day
  aggregation.
- Broker offset derivation uses paired UTC/broker timestamps from the same data.
- DST transitions and partial first trading-day behavior have unit coverage.

## Increment 2 Revised Status
- Cost reporting has separate idealized and conservative fill modes.
- Idealized fills use signal/bar levels; conservative fills use executable
  spread/slippage after confirmation.
- Commission and rollover swap are separate cost fields.
- The conservative result is the risk gate; idealized is reported as the
  indicator-style comparison.

## Increment 3 Revised Status
- Session tables include broker-time hour, overlap, day-of-week, spread, ATR,
  trade count, and expectancy.
- NY trading-day and broker-offset utilities are used rather than fixed UTC
  offsets.
- No session, rollover, news, spread, or consolidation gate is enabled.

## Increment 4 Turtle Status
- Canonical rules are implemented provisionally from the user-published
  20-day high/10-day low/20-day Wilder ATR specification.
- `reference/turtle_breakout.pine` is still absent, so Pine/TradingView parity
  is unverified.
- The long-only Turtle has not produced synthetic trades and has not passed
  the 2x-cost positive-gate.

## Increment 5 Revised Status
- H1 strict close-time alignment is the established context implementation.
- Currency strength, correlation, and USD proxy remain disabled candidates.
- Synthetic conservative 2x ablation did not retain any feature.

## Increment 6 Revised Status
- Fixed R:R, ATR-scaled, time-stop, partial/breakeven, trailing, and 10-day
  Turtle channel exits are compared under one harness.
- Channel exits use the higher active level and fill open-through-channel bars
  at the open in conservative mode.
- Exit parameters and channel windows are varied only at ±20%.

## Increment 7 Revised Status
- Triple-barrier labels support real stop, optional fixed target, time horizon,
  and Turtle channel exit arrays.
- Threshold selection is computed only from out-of-sample probability samples.
- Strategy-plus-AI ablation keeps AI only if expectancy improves.
- Conservative synthetic ablation kept strategy alone; no model threshold or
  live promotion setting was changed.

## Increment 8 Revised Status
- Incremental bar cache, stale-tick gate, spread gate, requote/rejection/fill
  logging, and filling-mode retry remain implemented.
- Market, limit, stop-entry, and stop-loss order types are classified separately.
- Confirmed-bar entries use the next executable bid/ask side.
- Real MT5 pending-order activation, stop-side quote fills, and partial-fill
  behavior remain live-only checks.

## Increment 9 Revised Status
- Per-trade, daily, weekly, trade count, consecutive-loss, currency exposure,
  total open-risk, drawdown, and error-rate limits are boundary-tested.
- Leverage and stop-out-distance helpers are implemented and exact-boundary
  tested.
- Margin, leverage, account stop-out level, and live notional values require
  real MT5 account data and cannot be verified in this environment.

## Increment 10 Revised Status
- Parameter surfaces and trade-order/cost Monte Carlo resampling are
  implemented.
- Conservative synthetic 1x/2x/3x resampling median drawdown is 11.85%;
  95th percentile is 14.91%; 20% risk-of-ruin is 0.0.
- Surface stability is false, so the Increment 10 gate fails.

## Add-on Increment 1: Reproducible Runs
- Every run record stores exact input SHA256, frozen CSV copy, full config,
  cost-model settings, code commit, seeds, metrics, and per-cost trade list.
- Replay runs from the frozen copy and does not refetch or use the original data
  path.

## Add-on Increment 2: Independent Ledger
- A separate trade-list ledger recomputes running cash, equity, and maximum
  drawdown without importing the simulator or cost model.
- Trade records now carry exact spread, slippage, commission, and swap fields;
  the ledger flags component mismatches rather than hiding them.

## Add-on Increment 3: Bug-Class Audit
- RSI and ADX use Wilder smoothing; Bollinger bands use population standard
  deviation.
- OHLC normalization rejects malformed, non-finite, duplicate, out-of-order,
  non-positive, and high-below-low data.
- Sharpe returns unavailable status for empty or zero-dispersion results.
- Margin and stop-out helpers plus rollover/triple-swap timing are test-covered.
