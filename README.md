# BOT: MT5 AI trading bot

A regime-filtered AI trading bot for MetaTrader 5, with a desktop app and a
cost-aware walk-forward backtester. Live trading is **off** on every launch.
Test on a demo account first.

## Run

```powershell
python MT5AIBot.py      # desktop app
python -m pytest        # tests
python build_exe.py     # Windows executable in dist\MT5AIBot_App\
```

Needs Windows with a MetaTrader 5 terminal for trading. Settings, state, logs
and models are stored in `%APPDATA%\MT5AIBot\`.

## Layout

| Path | What is in it |
|---|---|
| `MT5AIBot.py`, `desktop_app.py` | App entry point and interface |
| `bot_engine.py`, `deriv_engine.py` | MT5 and Deriv trading engines |
| `app_config.py` | Default settings and file locations |
| `feature_pipeline.py`, `indicators.py`, `context_features.py`, `model_labels.py` | Model inputs and labels |
| `strategy_modules.py`, `turtle_strategy.py`, `exit_models.py`, `trading_day.py`, `session_analysis.py` | Strategy research |
| `risk_layer.py`, `instrument.py`, `execution_robustness.py` | Risk limits, sizing, execution checks |
| `backtester.py`, `evaluate.py`, `cost_model.py`, `robustness.py`, `holdout.py`, `run_records.py`, `independent_ledger.py`, `demo_journal.py` | Backtesting and validation |
| `tools/` | Export MT5 data, make synthetic data, view the trade database |
| `tests/` | Tests |
| `docs/` | [Spec](docs/SPEC.md), [backtesting](docs/BACKTESTING.md), [demo runbook](docs/DEMO_RUNBOOK.md), [glossary](docs/GLOSSARY.md), [original brief](docs/PROMPT.md) |
| `legacy/` | Older standalone bot and control panel. It does **not** have the newer risk limits. Keep its `config.json` in this folder and run it from here. |
