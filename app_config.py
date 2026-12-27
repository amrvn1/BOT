"""
app_config.py — Centralized configuration, storage, and path management for MT5 AI Bot.

Ensures all writable files (settings, logs, SQLite DB, model cache, state) reside
in %APPDATA%\\MT5AIBot\\ on Windows, preventing permission errors when running
from installed or read-only directories.
"""

import os
import sys
import json
import shutil
from pathlib import Path


APP_NAME = "MT5AIBot"


def get_app_data_dir() -> str:
    """
    Returns the persistent application directory in %APPDATA%\\MT5AIBot\\
    Creates the directory if it does not exist. Falls back to local directory
    if APPDATA is inaccessible.
    """
    appdata = os.environ.get("APPDATA")
    if appdata and os.path.isdir(appdata):
        target_dir = os.path.join(appdata, APP_NAME)
    else:
        # Fallback to local user home or current folder
        user_home = os.path.expanduser("~")
        target_dir = os.path.join(user_home, f".{APP_NAME.lower()}")

    try:
        os.makedirs(target_dir, exist_ok=True)
        return target_dir
    except Exception:
        fallback = os.path.abspath(".")
        return fallback


APP_DIR = get_app_data_dir()
SETTINGS_FILE = os.path.join(APP_DIR, "settings.json")
STATE_FILE = os.path.join(APP_DIR, "bot_state.json")
TRADE_LOG_FILE = os.path.join(APP_DIR, "trade_log.csv")
DRIFT_LOG_FILE = os.path.join(APP_DIR, "model_monitor.csv")
SLIPPAGE_LOG_FILE = os.path.join(APP_DIR, "slippage_log.csv")
DASHBOARD_FILE = os.path.join(APP_DIR, "dashboard.html")
SQLITE_DB_FILE = os.path.join(APP_DIR, "bot_trades.db")
MODELS_ARCHIVE_DIR = os.path.join(APP_DIR, "models_archive")

os.makedirs(MODELS_ARCHIVE_DIR, exist_ok=True)

DEFAULT_SETTINGS = {
    "symbols": ["EURUSD"],
    "timeframe": "M15",

    # Regime-aware deterministic entry layer.
    "strategy_mode": "regime_hybrid",
    "regime_adx_trend_threshold": 25.0,
    "regime_adx_range_threshold": 20.0,
    "regime_ema_fast": 21,
    "regime_ema_slow": 89,
    "breakout_lookback": 20,
    "enable_mean_reversion_regime": False,
    "mean_reversion_rsi_low": 30.0,
    "mean_reversion_rsi_high": 70.0,
    "require_ai_confirmation": True,
    "enable_mtf_confirmation": True,
    # Which of the 5 Entry Strictness presets is active (1=loosest .. 5=strictest).
    # Only changes when the tier selector is used; hand-editing individual
    # settings afterwards does not update this number.
    "strictness_tier": 4,

    "bars": 10000,
    "horizon": 3,
    "threshold": 0.0003,
    "label_atr_multiplier": 0.5,
    "pip_size": None,

    "risk_per_trade": 0.01,
    # A trade may use at most this share of FREE margin. Risk-based sizing alone explodes the
    # lot size when the stop is tight (M1/M5 ATR), and the broker then answers "No money" (10019).
    "max_margin_use_pct": 0.25,
    "max_total_risk_pct": 0.05,
    "enable_drawdown_sizing": True,
    "drawdown_risk_floor": 0.25,
    "drawdown_risk_steps": [[0.02, 0.75], [0.05, 0.5], [0.08, 0.25]],

    "atr_sl_multiplier": 1.5,
    "atr_tp_multiplier": 3.0,
    "fallback_sl_pips": 20,
    "fallback_tp_pips": 40,

    "max_spread_points": 30,
    "max_daily_loss_pct": 0.03,
    "min_confidence": 0.55,
    "max_concurrent_positions": 3,
    "max_trades_per_day": 0,
    "max_weekly_loss_pct": 0.05,
    "consecutive_loss_limit": 0,
    "max_currency_exposure_pct": 0.10,
    "kill_switch_drawdown_pct": 0.10,
    "kill_switch_error_rate": 0.50,
    "max_leverage": 30.0,
    "stop_out_level": 0.10,
    "monte_carlo_ruin_fraction": 0.20,
    "monte_carlo_seed": 42,

    "magic_number": 20260927,
    "order_deviation": 20,
    "order_max_retries": 4,
    # Automatic order adjustment so the broker accepts the order (all bounded; see bot_engine)
    "auto_adjust_orders": True,
    "order_max_deviation": 50,             # max slippage tolerance (points) after requotes
    "order_max_chase_frac_of_sl": 0.25,    # never accept a price this far (x stop distance) worse than the signal
    "order_retry_delay_sec": 2,
    "max_tick_age_sec": 5.0,

    "retrain_every_candles": 20,
    "retrain_schedule": "daily",
    "model_promotion_tolerance": 0.9,
    "walk_forward_folds": 5,
    "walk_forward_test_size": None,
    "walk_forward_min_train_size": None,
    "walk_forward_purge_bars": None,      # None = use label horizon
    "walk_forward_embargo_bars": 5,

    "trading_session_start_hour": 0,
    "trading_session_end_hour": 24,
    "news_blackout_windows": [],

    "mtf_confirmation_timeframe": "H1",
    "mtf_ema_fast": 50,
    "mtf_ema_slow": 200,

    "drift_monitor_window": 50,
    "drift_hold_warning_ratio": 0.9,

    "spread_cost_pips_estimate": 1.5,
    "slippage_pips": 0.0,
    "rollover_spread_multiplier": 2.0,
    "quiet_session_spread_pips": 1.0,
    "news_spread_widening_pips": 2.0,
    "commission_pips_round_trip": 0.0,
    "swap_long_pips_per_day": 0.0,
    "swap_short_pips_per_day": 0.0,
    "fill_mode": "conservative",

    "enable_trailing_sl": True,
    "trailing_sl_activation_atr": 1.0,
    "trailing_sl_distance_atr": 1.0,

    "enable_partial_close": True,
    "partial_close_ratio": 0.5,
    "partial_close_atr": 1.5,

    "auto_news_blackout": True,
    "news_blackout_pre_mins": 15,
    "news_blackout_post_mins": 15,
    "news_calendar_fetched": False,
    "fail_closed_news_blackout": True,
    "enable_news_blackout": False,
    "broker_timezone": "UTC",
    "enable_session_filter": False,
    "session_windows": [],
    "enable_rollover_blackout": False,
    "enable_spread_gate": False,
    "spread_gate_fraction": 0.25,
    "enable_regime_filter": False,
    "adx_min": 25.0,
    "atr_percentile_min": 0.20,
    "bb_width_percentile_min": 0.20,

    "enable_ensemble": True,
    "enable_confidence_sizing": True,
    "loss_cooldown_candles": 3,
    "display_feature_importance": True,

    "enable_correlation_guard": True,
    "max_correlation_threshold": 0.8,
    "enable_context_currency_strength": False,
    "enable_context_usd_proxy": False,
    "enable_context_correlation": False,

    "enable_telegram_alerts": False,
    "telegram_bot_token": "",
    "telegram_chat_id": "",
    "telegram_poll_interval_sec": 5,

    "enable_discord_alerts": False,
    "discord_webhook_url": "",

    "enable_rest_api": True,
    "rest_api_host": "127.0.0.1",
    "rest_api_port": 8080,

    "reconnect_max_attempts": 5,
    "reconnect_delay_sec": 5,
    # Switch live trading OFF automatically after this many consecutive
    # failed order opens (0 = never). Protects you from repeatedly retrying
    # a broker-side problem (bad stops distance, no margin, etc.) unattended.
    "auto_off_after_order_failures": 3,

    "terminal_path": "",
    "block_live_on_non_demo": True,
    "close_to_tray": True,
    "theme": "dark",

    # Deriv Trader (DTrader) & Accumulators API settings
    "execution_backend": "MT5",               # "MT5" or "DERIV_API"
    "deriv_api_token": "",                   # Deriv API Token from deriv.com
    "deriv_app_id": 1089,                     # Official Deriv App ID
    "deriv_accumulator_enabled": True,        # Enable Accumulators trading
    "deriv_growth_rate": 0.03,                # 3% growth rate per tick
    "deriv_dynamic_cashout": True,            # Volatility & barrier dynamic cashout
    "deriv_stake_amount": 5.0,                # Stake in USD per contract

    # Safety switch: always starts FALSE on launch
    "live_trading": False,
}


def load_settings() -> dict:
    """Loads settings from settings.json in AppData, or local config.json migration."""
    config = dict(DEFAULT_SETTINGS)

    # Migrate from local config.json if AppData file does not exist yet
    if not os.path.isfile(SETTINGS_FILE) and os.path.isfile("config.json"):
        try:
            with open("config.json", "r", encoding="utf-8") as f:
                old_cfg = json.load(f)
                config.update(old_cfg)
            save_settings(config)
            return config
        except Exception:
            pass

    if os.path.isfile(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
                config.update(user_cfg)
        except Exception:
            pass

    # Safety enforcement: live_trading is NEVER restored True on launch
    config["live_trading"] = False
    return config


def save_settings(settings: dict) -> bool:
    """Saves settings to settings.json in AppData."""
    try:
        data = dict(settings)
        # Never persist live_trading=True
        data["live_trading"] = False
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return True
    except Exception as e:
        print(f"⚠️ Error saving settings: {e}")
        return False
