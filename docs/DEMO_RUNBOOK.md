# MT5 Four-Week Demo Runbook

## Safety
- Keep `live_trading: false` until the user explicitly decides otherwise.
- Demo fills are a best case: live execution may be worse.
- Do not use the synthetic holdout as evidence of edge.
- Start at 0.1-0.25% risk per trade if and only if the user later enables live trading.

## VPS Setup
1. Install the MT5 terminal and confirm Windows AutoTrading.
2. Install the bot and verify the demo account is selected.
3. Confirm spread, stop level, freeze level, and symbol availability.
4. Start paused with `live_trading: false`; manually review status and logs.

## Minimum Four-Week Schedule
- **Week 1:** Run demo only. Compare entry, spread, slippage, rejection, and latency.
- **Week 2:** Continue unchanged. Review drift from backtest and rejection/requote rates.
- **Week 3:** Continue unchanged. Check drawdown, session behavior, and cost fraction.
- **Week 4:** Stop changes. Compare demo and backtest equivalents, then summarize.

## Per-Trade Demo Journal
Record:
- Timestamp, symbol, intended entry, filled entry, backtest equivalent entry
- Entry/exit spread, slippage, rejection reason, requote count, latency
- Real stop/target, intended stop/target, partial fills, commission, swap
- Backtest equivalent P&L and R multiple

## Weekly Review Template
- Total trades and trades by symbol/session
- Realized expectancy in R and win rate
- Spread, slippage, requotes, rejection, and latency distributions
- Demo versus backtest entry/exit drift
- Max drawdown and recovery
- Data/model drift warnings
- Changes made this week: none unless a safety issue requires it

## Go-Live Decision
Only the user decides to go live. A demo result is not sufficient alone;
require broker fill matching, stable cost-adjusted performance, and explicit
approval. This runbook does not authorize live trading.
