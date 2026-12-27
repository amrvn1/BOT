import sys
import os
import time
import json
import csv
import sqlite3
import threading
from datetime import datetime, timedelta
from http.server import HTTPServer, BaseHTTPRequestHandler

# Force UTF-8 output so emoji/unicode print correctly on Windows (cp1252 fix)
if hasattr(sys.stdout, "encoding") and sys.stdout.encoding != "utf-8":
    try:
        sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)
    except Exception:
        pass
if hasattr(sys.stderr, "encoding") and sys.stderr.encoding != "utf-8":
    try:
        sys.stderr = open(sys.stderr.fileno(), mode="w", encoding="utf-8", buffering=1)
    except Exception:
        pass

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


# ============================================================
# TIMEFRAME MAP
# ============================================================

TIMEFRAME_MAP = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}


# ============================================================
# CONFIGURATION & CONSTANTS
# ============================================================

CONFIG_FILE = "config.json"
STATE_FILE = "bot_state.json"
TRADE_LOG_FILE = "trade_log.csv"
DRIFT_LOG_FILE = "model_monitor.csv"
SLIPPAGE_LOG_FILE = "slippage_log.csv"
DASHBOARD_FILE = "dashboard.html"
STATUS_FILE = "status.json"     # Machine-readable snapshot for GUI / API
CONTROL_FILE = "control.json"   # External controls (GUI / CLI)
SQLITE_DB_FILE = "bot_trades.db"

DEFAULT_CONFIG = {
    "symbols": ["EURUSD"],
    "timeframe": "M15",

    # Deterministic regime-aware strategy layer. The AI model remains
    # available as confirmation, but entries must pass these gates.
    "strategy_mode": "regime_hybrid",
    "regime_adx_period": 14,
    "regime_adx_trend_threshold": 25.0,
    "regime_adx_range_threshold": 20.0,
    "regime_ema_fast": 21,
    "regime_ema_slow": 89,
    "breakout_lookback": 20,
    "enable_mean_reversion_regime": False,
    "mean_reversion_rsi_low": 30.0,
    "mean_reversion_rsi_high": 70.0,
    "require_ai_confirmation": True,

    "bars": 10000,
    "horizon": 3,
    "threshold": 0.0003,

    "risk_per_trade": 0.01,
    "max_total_risk_pct": 0.05,   # Cap on combined open risk across all bot positions

    "atr_sl_multiplier": 1.5,
    "atr_tp_multiplier": 3.0,
    "fallback_sl_pips": 20,
    "fallback_tp_pips": 40,

    "max_spread_points": 30,
    "max_daily_loss_pct": 0.03,
    "min_confidence": 0.55,
    "max_concurrent_positions": 3,

    "magic_number": 20260927,
    "order_deviation": 20,
    "order_max_retries": 3,
    "order_retry_delay_sec": 2,

    "retrain_every_candles": 20,
    "model_promotion_tolerance": 0.9,   # New model must reach >= 90% of old model's holdout F1
    "walk_forward_folds": 5,

    "trading_session_start_hour": 0,
    "trading_session_end_hour": 24,
    "news_blackout_windows": [],

    "mtf_confirmation_timeframe": "H1",
    "mtf_ema_fast": 50,
    "mtf_ema_slow": 200,

    "drift_monitor_window": 50,
    "drift_hold_warning_ratio": 0.9,

    "spread_cost_pips_estimate": 1.5,

    "enable_telegram_alerts": False,
    "telegram_bot_token": "",
    "telegram_chat_id": "",
    "telegram_poll_interval_sec": 5,

    "reconnect_max_attempts": 5,
    "reconnect_delay_sec": 5,

    "dashboard_refresh_every_loop": True,

    # --- ADVANCED V6 FEATURES ---
    # Feature 1: Trailing Stop Loss
    "enable_trailing_sl": True,
    "trailing_sl_activation_atr": 1.0,
    "trailing_sl_distance_atr": 1.0,

    # Feature 2: Partial Position Close (Scale Out)
    "enable_partial_close": True,
    "partial_close_ratio": 0.5,
    "partial_close_atr": 1.5,

    # Feature 4: Auto News Blackout via Economic Calendar
    "auto_news_blackout": True,
    "news_blackout_pre_mins": 15,
    "news_blackout_post_mins": 15,

    # Feature 5: Model Ensemble (RandomForest + HistGradientBoosting/XGBoost)
    "enable_ensemble": True,

    # Feature 6: Confidence-Based Position Sizing
    "enable_confidence_sizing": True,

    # Feature 9: Per-Symbol Cooldown After Loss
    "loss_cooldown_candles": 3,

    # Feature 10: Feature Importance & Reporting
    "display_feature_importance": True,

    # Feature 11: Correlation Guard (Multi-Symbol)
    "enable_correlation_guard": True,
    "max_correlation_threshold": 0.8,

    # Feature 13: Model Versioning & Archive
    "model_archive_dir": "models_archive",

    # Feature 14: Discord Webhook Alerts
    "enable_discord_alerts": False,
    "discord_webhook_url": "",

    # Feature 16: REST API Mode
    "enable_rest_api": True,
    "rest_api_host": "127.0.0.1",
    "rest_api_port": 8080,

    # SAFETY SWITCH. Keep False while testing. Only True on a DEMO
    # account, after verifying signals/orders.
    "live_trading": False,
}


def load_config():
    if not os.path.isfile(CONFIG_FILE):
        with open(CONFIG_FILE, "w") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        print(f"📝 Wrote default {CONFIG_FILE} — edit it to customize, then rerun.")
        return dict(DEFAULT_CONFIG)

    with open(CONFIG_FILE, "r") as f:
        try:
            user_cfg = json.load(f)
        except Exception:
            user_cfg = {}

    merged = dict(DEFAULT_CONFIG)
    merged.update(user_cfg)
    return merged


CFG = load_config()
_CONFIG_LAST_MTIME = os.path.getmtime(CONFIG_FILE) if os.path.isfile(CONFIG_FILE) else 0

FEATURES = [
    "return",
    "ema_10",
    "ema_20",
    "ema_50",
    "momentum",
    "volatility",
    "rsi",
    "atr",
    "volume_change",
    "bb_width",
    "macd_hist",
    "hour",
    "day_of_week",
]


# ============================================================
# PERSISTENT STATE & CONFIG HOT-RELOAD
# ============================================================

def load_state():
    if os.path.isfile(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass

    return {
        "day": None,
        "start_equity": None,
        "halted": False,
        "last_traded_candle": {},        # symbol -> iso timestamp string
        "partially_closed_tickets": [],  # tickets already scaled out
        "loss_cooldown": {},             # symbol -> iso timestamp string
    }


def save_state(state):
    try:
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2, default=str)
    except Exception as e:
        print(f"⚠️ Failed to save state: {e}")


STATE = load_state()
STATE.setdefault("partially_closed_tickets", [])
STATE.setdefault("loss_cooldown", {})

CONTROL_STATE = {"paused": False}


def read_control_file():
    """Reads external control.json flags from GUI or CLI."""
    if not os.path.isfile(CONTROL_FILE):
        return

    try:
        with open(CONTROL_FILE, "r") as f:
            data = json.load(f)

        if "paused" in data and data["paused"] != CONTROL_STATE["paused"]:
            CONTROL_STATE["paused"] = bool(data["paused"])
            print(f"{'⏸ Paused' if CONTROL_STATE['paused'] else '▶️ Resumed'} via control file.")
    except Exception:
        pass


def check_config_reload():
    """Feature 12: Hot-reloads config.json on disk modification without restarting."""
    global CFG, _CONFIG_LAST_MTIME
    if not os.path.isfile(CONFIG_FILE):
        return
    try:
        mtime = os.path.getmtime(CONFIG_FILE)
        if _CONFIG_LAST_MTIME == 0:
            _CONFIG_LAST_MTIME = mtime
            return
        if mtime > _CONFIG_LAST_MTIME:
            _CONFIG_LAST_MTIME = mtime
            new_cfg = load_config()
            CFG.update(new_cfg)
            print(f"🔄 [{datetime.now().strftime('%H:%M:%S')}] Configuration reloaded dynamically from {CONFIG_FILE}.")
    except Exception:
        pass


# ============================================================
# SQLITE DATABASE & STATUS EXPORTS
# ============================================================

def init_sqlite_db():
    """Feature 15: Initializes SQLite database for fast querying and logging."""
    try:
        conn = sqlite3.connect(SQLITE_DB_FILE)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                action TEXT,
                signal TEXT,
                symbol TEXT,
                volume REAL,
                price REAL,
                sl REAL,
                tp REAL,
                profit REAL,
                retcode INTEGER,
                comment TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                balance REAL,
                equity REAL
            )
        """)
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"⚠️ SQLite initialization warning: {e}")


init_sqlite_db()


def log_trade_sqlite(symbol, action, signal, volume, price, sl, tp, retcode, comment="", profit=0.0):
    try:
        conn = sqlite3.connect(SQLITE_DB_FILE, timeout=5)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO trades (timestamp, action, signal, symbol, volume, price, sl, tp, profit, retcode, comment)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (datetime.now().isoformat(), action, signal, symbol, volume, price, sl, tp, profit, retcode, comment))
        conn.commit()
        conn.close()
    except Exception:
        pass


def write_status_file():
    """Read-only snapshot for external tools (GUI, Web UI, REST API)."""
    try:
        account = mt5.account_info()
        positions = mt5.positions_get()
        bot_positions = [p for p in (positions or []) if p.magic == CFG["magic_number"]]

        status = {
            "timestamp": datetime.now().isoformat(),
            "balance": account.balance if account else None,
            "equity": account.equity if account else None,
            "halted": STATE.get("halted", False),
            "paused": CONTROL_STATE["paused"],
            "live_trading": CFG["live_trading"],
            "positions": [
                {
                    "symbol": p.symbol,
                    "type": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                    "volume": p.volume,
                    "price_open": p.price_open,
                    "sl": p.sl,
                    "tp": p.tp,
                    "profit": p.profit,
                    "ticket": p.ticket,
                }
                for p in bot_positions
            ],
        }

        with open(STATUS_FILE, "w") as f:
            json.dump(status, f, indent=2, default=str)

        # Snapshot equity to SQLite
        if account:
            try:
                conn = sqlite3.connect(SQLITE_DB_FILE, timeout=5)
                cur = conn.cursor()
                cur.execute("INSERT INTO equity_snapshots (timestamp, balance, equity) VALUES (?, ?, ?)",
                            (datetime.now().isoformat(), account.balance, account.equity))
                conn.commit()
                conn.close()
            except Exception:
                pass

    except Exception as e:
        print(f"⚠️ status.json write failed: {e}")


# ============================================================
# ALERTS & BROADCASTING (TELEGRAM & DISCORD)
# ============================================================

def send_telegram_alert(message):
    if not CFG.get("enable_telegram_alerts") or not HAS_REQUESTS:
        return

    token = CFG.get("telegram_bot_token")
    chat_id = CFG.get("telegram_chat_id")
    if not token or not chat_id:
        return

    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(url, data={"chat_id": chat_id, "text": message}, timeout=5)
    except Exception as e:
        print(f"⚠️ Telegram alert failed: {e}")


def send_discord_alert(message):
    """Feature 14: Discord Webhook alerts."""
    if not CFG.get("enable_discord_alerts") or not HAS_REQUESTS:
        return

    webhook_url = CFG.get("discord_webhook_url")
    if not webhook_url:
        return

    try:
        requests.post(webhook_url, json={"content": message}, timeout=5)
    except Exception as e:
        print(f"⚠️ Discord alert failed: {e}")


def broadcast_alert(message):
    """Dispatches alerts across Telegram and Discord."""
    send_telegram_alert(message)
    send_discord_alert(message)


def build_status_message():
    account = mt5.account_info()
    lines = ["📊 Bot status"]

    if account:
        lines.append(f"Balance: {account.balance:.2f} | Equity: {account.equity:.2f}")

    lines.append(f"Paused: {CONTROL_STATE['paused']}")
    lines.append(f"Daily-loss halted: {STATE.get('halted', False)}")

    positions = mt5.positions_get()
    bot_positions = [p for p in (positions or []) if p.magic == CFG["magic_number"]]

    lines.append(f"Open bot positions: {len(bot_positions)}")
    for p in bot_positions:
        direction = "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL"
        lines.append(f" • {p.symbol} {direction} {p.volume} lots (#{p.ticket}, P/L {p.profit:.2f})")

    return "\n".join(lines)


def generate_pnl_summary(days=7):
    """Feature 7: Generates trade and PnL performance summary over recent window."""
    lines = [f"📈 PERFORMANCE SUMMARY (Last {days} Days)"]
    lines.append("----------------------------------------")
    trades = []

    if os.path.isfile(SQLITE_DB_FILE):
        try:
            conn = sqlite3.connect(SQLITE_DB_FILE)
            cur = conn.cursor()
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            cur.execute("SELECT profit FROM trades WHERE action = 'CLOSE' AND timestamp >= ?", (cutoff,))
            rows = cur.fetchall()
            trades = [r[0] for r in rows if r[0] is not None]
            conn.close()
        except Exception:
            trades = []

    if not trades and os.path.isfile(TRADE_LOG_FILE):
        try:
            df = pd.read_csv(TRADE_LOG_FILE)
            if "profit" in df.columns:
                close_df = df[df["action"] == "CLOSE"]
                trades = close_df["profit"].dropna().tolist()
        except Exception:
            pass

    if not trades:
        lines.append("No closed trades recorded in this period.")
        return "\n".join(lines)

    total_trades = len(trades)
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t < 0]
    win_rate = (len(wins) / total_trades) * 100 if total_trades > 0 else 0
    net_pnl = sum(trades)
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (gross_profit if gross_profit > 0 else 1.0)

    lines.append(f"Total Trades   : {total_trades}")
    lines.append(f"Winning Trades : {len(wins)} ({win_rate:.1f}%)")
    lines.append(f"Losing Trades  : {len(losses)}")
    lines.append(f"Net PnL        : {net_pnl:+.2f}")
    lines.append(f"Gross Profit   : +{gross_profit:.2f}")
    lines.append(f"Gross Loss     : -{gross_loss:.2f}")
    lines.append(f"Profit Factor  : {profit_factor:.2f}")
    return "\n".join(lines)


def telegram_poll_loop():
    """
    Feature 3: Interactive Telegram bot loop supporting:
    /pause, /resume, /status, /summary, /close <symbol>, /closeall, /help
    """
    if not CFG.get("enable_telegram_alerts") or not HAS_REQUESTS:
        return

    token = CFG.get("telegram_bot_token")
    allowed_chat_id = str(CFG.get("telegram_chat_id", ""))
    if not token or not allowed_chat_id:
        return

    url = f"https://api.telegram.org/bot{token}/getUpdates"
    last_update_id = None

    while True:
        try:
            params = {"timeout": 20}
            if last_update_id is not None:
                params["offset"] = last_update_id + 1

            resp = requests.get(url, params=params, timeout=25)
            data = resp.json()

            for update in data.get("result", []):
                last_update_id = update["update_id"]
                message = update.get("message", {})
                chat_id = str(message.get("chat", {}).get("id", ""))
                text = message.get("text", "").strip()

                if chat_id != allowed_chat_id:
                    continue

                cmd_parts = text.split()
                cmd = cmd_parts[0].lower() if cmd_parts else ""

                if cmd == "/pause":
                    CONTROL_STATE["paused"] = True
                    send_telegram_alert("⏸ Bot paused. New trades skipped until /resume.")

                elif cmd == "/resume":
                    CONTROL_STATE["paused"] = False
                    send_telegram_alert("▶️ Bot resumed.")

                elif cmd == "/status":
                    send_telegram_alert(build_status_message())

                elif cmd == "/summary":
                    send_telegram_alert(generate_pnl_summary(7))

                elif cmd == "/closeall":
                    res = close_all_bot_positions()
                    send_telegram_alert(f"🛑 Emergency Close-All:\n{res}")

                elif cmd == "/close":
                    if len(cmd_parts) > 1:
                        target_sym = cmd_parts[1].upper()
                        res = close_symbol_bot_positions(target_sym)
                        send_telegram_alert(f"🛑 Close Symbol [{target_sym}]:\n{res}")
                    else:
                        send_telegram_alert("⚠️ Usage: /close <SYMBOL> (e.g. /close EURUSD)")

                elif cmd == "/help":
                    help_text = (
                        "🤖 MT5 AI Bot Commands:\n"
                        "/status - Live account & positions snapshot\n"
                        "/summary - Weekly PnL & win-rate metrics\n"
                        "/pause - Temporarily halt new entries\n"
                        "/resume - Resume trade evaluation\n"
                        "/close <SYM> - Close positions for a specific symbol\n"
                        "/closeall - Emergency close all bot positions\n"
                        "/help - List available commands"
                    )
                    send_telegram_alert(help_text)

        except Exception as e:
            time.sleep(CFG.get("telegram_poll_interval_sec", 5))


# ============================================================
# ECONOMIC CALENDAR & AUTO NEWS BLACKOUT (FEATURE 4)
# ============================================================

_CALENDAR_CACHE = {"timestamp": 0, "events": []}


def fetch_economic_calendar():
    """Fetches high-impact economic events from ForexFactory public JSON."""
    global _CALENDAR_CACHE
    if not HAS_REQUESTS:
        return _CALENDAR_CACHE["events"]

    now_ts = time.time()
    # Cache for 2 hours
    if now_ts - _CALENDAR_CACHE["timestamp"] < 7200 and _CALENDAR_CACHE["events"]:
        return _CALENDAR_CACHE["events"]

    try:
        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            _CALENDAR_CACHE["timestamp"] = now_ts
            _CALENDAR_CACHE["events"] = resp.json()
            return _CALENDAR_CACHE["events"]
    except Exception:
        pass

    return _CALENDAR_CACHE.get("events", [])


def in_news_blackout(symbol=None):
    """
    Checks both user-defined manual windows and automated calendar events.
    """
    now = datetime.now()

    # 1. Manual blackout windows (backwards compatible)
    for window in CFG.get("news_blackout_windows", []):
        try:
            start = datetime.fromisoformat(window[0])
            end = datetime.fromisoformat(window[1])
            if start <= now <= end:
                return True
        except Exception:
            continue

    # 2. Automated high-impact news calendar
    if CFG.get("auto_news_blackout", True):
        events = fetch_economic_calendar()
        if events:
            currencies = set()
            if symbol:
                sym_clean = symbol.upper()
                if len(sym_clean) >= 6:
                    currencies.add(sym_clean[:3])
                    currencies.add(sym_clean[3:6])
                else:
                    currencies.add(sym_clean)

            pre_mins = CFG.get("news_blackout_pre_mins", 15)
            post_mins = CFG.get("news_blackout_post_mins", 15)

            for ev in events:
                if ev.get("impact") == "High":
                    country = ev.get("country", "")
                    if not currencies or country in currencies or country == "USD":
                        date_str = ev.get("date", "")
                        try:
                            ev_time = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                            now_tz = now.astimezone() if ev_time.tzinfo else now
                            diff_sec = (now_tz - ev_time).total_seconds()
                            diff_mins = diff_sec / 60.0
                            if -pre_mins <= diff_mins <= post_mins:
                                return True
                        except Exception:
                            continue

    return False


# ============================================================
# CONNECT / RECONNECT TO MT5
# ============================================================

def connect_mt5():
    if not mt5.initialize():
        print("❌ MT5 initialization failed")
        print(mt5.last_error())
        return False

    print("✅ Connected to MetaTrader 5")
    account = mt5.account_info()

    if account:
        print("--------------------------------")
        print(f"Account : {account.login}")
        print(f"Balance : {account.balance}")
        print(f"Equity  : {account.equity}")
        print(f"Trade allowed (account) : {account.trade_allowed}")
        print("--------------------------------")

        if not account.trade_allowed:
            print("⚠️ Algo/manual trading is not allowed on this account "
                  "(check terminal settings). Orders will fail until enabled.")

    if CFG["live_trading"] and account is not None:
        if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            print("🚨 WARNING: live_trading is True and this account is "
                  "NOT flagged as a demo account. Aborting for safety.")
            return False

    for symbol in CFG["symbols"]:
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            print(f"❌ Symbol {symbol} not found")
            return False

        if not symbol_info.visible:
            if not mt5.symbol_select(symbol, True):
                print(f"❌ Could not enable symbol {symbol} in Market Watch")
                return False

    return True


def ensure_connection():
    if mt5.terminal_info() is not None:
        return True

    print("⚠️ MT5 connection appears to be down — attempting to reconnect...")
    mt5.shutdown()

    for attempt in range(1, CFG["reconnect_max_attempts"] + 1):
        time.sleep(CFG["reconnect_delay_sec"])
        if mt5.initialize():
            print(f"✅ Reconnected to MT5 (attempt {attempt}).")
            broadcast_alert("✅ MT5 connection restored.")
            return True

        print(f"❌ Reconnect attempt {attempt}/{CFG['reconnect_max_attempts']} failed: {mt5.last_error()}")

    print("🛑 Could not reconnect to MT5 after repeated attempts.")
    broadcast_alert("🛑 MT5 connection lost and reconnect attempts failed.")
    return False


def reconcile_state():
    positions = mt5.positions_get()
    bot_positions = [p for p in (positions or []) if p.magic == CFG["magic_number"]]

    print(f"🔍 Startup reconciliation: {len(bot_positions)} open bot position(s) found on the broker.")
    for p in bot_positions:
        direction = "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL"
        opened_str = datetime.fromtimestamp(p.time) if hasattr(p, "time") else "unknown"
        print(f"   • {p.symbol} {direction} {p.volume} lots (#{p.ticket}, opened {opened_str})")

    last_traded = STATE.get("last_traded_candle", {})
    stale_symbols = [s for s in last_traded if s not in CFG["symbols"]]
    for s in stale_symbols:
        del last_traded[s]

    if stale_symbols:
        print(f"🧹 Removed stale last-traded-candle entries for: {stale_symbols}")
        save_state(STATE)


# ============================================================
# MARKET DATA & FEATURE ENGINEERING
# ============================================================

def get_data(symbol):
    timeframe = TIMEFRAME_MAP[CFG["timeframe"]]
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, CFG["bars"])

    if rates is None:
        print(f"❌ [{symbol}] Could not retrieve market data")
        print(mt5.last_error())
        return None

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.iloc[:-1].reset_index(drop=True)
    return df


def create_features(df):
    df = df.copy()

    df["return"] = df["close"].pct_change()
    df["ema_10"] = df["close"].ewm(span=10, adjust=False).mean()
    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()

    df["momentum"] = df["close"] - df["close"].shift(10)
    df["volatility"] = df["return"].rolling(20).std()

    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))

    high_low = df["high"] - df["low"]
    high_close = abs(df["high"] - df["close"].shift())
    low_close = abs(df["low"] - df["close"].shift())

    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = true_range.rolling(14).mean()

    df["volume_change"] = df["tick_volume"].pct_change()

    sma20 = df["close"].rolling(20).mean()
    std20 = df["close"].rolling(20).std()
    bb_upper = sma20 + 2 * std20
    bb_lower = sma20 - 2 * std20
    df["bb_width"] = (bb_upper - bb_lower) / sma20

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = macd - macd_signal

    # Deterministic regime/entry features. Breakout levels are shifted so the
    # current completed candle cannot define the level it is breaking.
    df["regime_ema_fast"] = df["close"].ewm(
        span=int(CFG.get("regime_ema_fast", 21)), adjust=False
    ).mean()
    df["regime_ema_slow"] = df["close"].ewm(
        span=int(CFG.get("regime_ema_slow", 89)), adjust=False
    ).mean()
    df["regime_adx"] = calculate_adx(df, int(CFG.get("regime_adx_period", 14)))
    lookback = int(CFG.get("breakout_lookback", 20))
    df["breakout_high"] = df["high"].rolling(lookback).max().shift(1)
    df["breakout_low"] = df["low"].rolling(lookback).min().shift(1)

    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.dayofweek

    return df


def calculate_adx(df, period=14):
    """Return a chronological ADX series without future-data access."""
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100 * plus_dm.rolling(period).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.rolling(period).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(period).mean()


def regime_strategy_signal(df, ai_signal="HOLD", ai_confidence=0.0):
    """Return (signal, reason) after deterministic regime and AI confirmation."""
    required = {
        "close", "rsi", "regime_ema_fast", "regime_ema_slow",
        "regime_adx", "breakout_high", "breakout_low",
    }
    if df is None or len(df) == 0 or not required.issubset(df.columns):
        return "HOLD", "INSUFFICIENT_DATA"
    row = df.iloc[-1]
    if any(pd.isna(row.get(name)) for name in required):
        return "HOLD", "INSUFFICIENT_DATA"

    close = float(row["close"])
    fast = float(row["regime_ema_fast"])
    slow = float(row["regime_ema_slow"])
    adx = float(row["regime_adx"])
    rsi = float(row["rsi"])
    trend_threshold = float(CFG.get("regime_adx_trend_threshold", 25.0))
    range_threshold = float(CFG.get("regime_adx_range_threshold", 20.0))
    mode = str(CFG.get("strategy_mode", "regime_hybrid")).lower()

    if adx >= trend_threshold:
        if close > float(row["breakout_high"]) and fast > slow:
            candidate, reason = "BUY", "TREND_BREAKOUT_UP"
        elif close < float(row["breakout_low"]) and fast < slow:
            candidate, reason = "SELL", "TREND_BREAKOUT_DOWN"
        else:
            return "HOLD", "TREND_NO_CONFIRMED_BREAKOUT"
    elif (mode == "regime_hybrid" and
          CFG.get("enable_mean_reversion_regime", False) and adx < range_threshold):
        if rsi <= float(CFG.get("mean_reversion_rsi_low", 30.0)) and close < fast:
            candidate, reason = "BUY", "RANGE_MEAN_REVERSION_LOW"
        elif rsi >= float(CFG.get("mean_reversion_rsi_high", 70.0)) and close > fast:
            candidate, reason = "SELL", "RANGE_MEAN_REVERSION_HIGH"
        else:
            return "HOLD", "RANGE_NO_CONFIRMED_REVERSION"
    else:
        return "HOLD", "NON_TREND_REGIME"

    if CFG.get("require_ai_confirmation", True):
        if (ai_signal != candidate or
                float(ai_confidence) < float(CFG.get("min_confidence", 0.55))):
            return "HOLD", f"AI_CONFIRMATION_FAILED:{reason}"
    return candidate, reason


def create_target(df):
    df = df.copy()
    future_price = df["close"].shift(-CFG["horizon"])
    future_return = (future_price - df["close"]) / df["close"]

    df["target"] = 1
    df.loc[future_return > CFG["threshold"], "target"] = 2
    df.loc[future_return < -CFG["threshold"], "target"] = 0
    return df


def prepare_dataset(df):
    df = create_features(df)
    df = create_target(df)
    df = df.dropna()
    return df, df[FEATURES], df["target"]


# ============================================================
# MODEL ENSEMBLE, FEATURE IMPORTANCE & ARCHIVE (FEATURES 5, 10, 13)
# ============================================================

class EnsembleModel:
    """Ensemble wrapper taking soft-vote average between RF and secondary model."""
    def __init__(self, model_rf, model_secondary=None, use_ensemble=True):
        self.model_rf = model_rf
        self.model_secondary = model_secondary
        self.use_ensemble = use_ensemble and (model_secondary is not None)
        self.feature_importances_ = getattr(model_rf, "feature_importances_", None)

    def predict(self, X):
        probs = self.predict_proba(X)
        classes = np.array([0, 1, 2])
        return classes[np.argmax(probs, axis=1)]

    def predict_proba(self, X):
        p_rf = self.model_rf.predict_proba(X)
        if not self.use_ensemble:
            return p_rf

        try:
            p_sec = self.model_secondary.predict_proba(X)
            if p_rf.shape == p_sec.shape:
                return 0.5 * p_rf + 0.5 * p_sec
        except Exception:
            pass

        return p_rf


def display_feature_importance(symbol, model, feature_names):
    """Feature 10: Renders visual ASCII bar chart of feature importances."""
    if not CFG.get("display_feature_importance", True):
        return

    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return

    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    print(f"\n📊 [{symbol}] Feature Importances:")
    print("--------------------------------------------------")
    for feat, imp in pairs:
        bars = int(imp * 35)
        bar_str = "█" * bars + "░" * (35 - bars)
        print(f"  {feat:<14} : {imp:.4f} |{bar_str}|")
    print("--------------------------------------------------")


def save_model_versioned(symbol, model, metric):
    """Feature 13: Saves promoted models to timestamped archive and active runtime file."""
    archive_dir = CFG.get("model_archive_dir", "models_archive")
    os.makedirs(archive_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_file = os.path.join(archive_dir, f"model_{symbol}_{timestamp}_f1_{metric:.3f}.pkl")
    model_file = f"mt5_ai_model_{symbol}.pkl"

    joblib.dump(model, archive_file)
    joblib.dump(model, model_file)
    print(f"💾 Model saved: {model_file} (Archived: {archive_file})")


def train_model(symbol, X, y, save=True):
    print(f"\n🧠 [{symbol}] Training AI model ensemble...")

    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model_rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=10,
        random_state=42,
        class_weight="balanced"
    )
    model_rf.fit(X_train, y_train)

    display_feature_importance(symbol, model_rf, FEATURES)

    model_sec = None
    if CFG.get("enable_ensemble", True):
        try:
            if HAS_XGBOOST:
                model_sec = xgb.XGBClassifier(
                    n_estimators=150,
                    max_depth=6,
                    learning_rate=0.05,
                    random_state=42,
                    eval_metric="mlogloss"
                )
            else:
                model_sec = HistGradientBoostingClassifier(
                    max_iter=120,
                    max_depth=8,
                    random_state=42
                )
            model_sec.fit(X_train, y_train)
        except Exception as e:
            print(f"⚠️ Secondary model training fallback: {e}")
            model_sec = None

    ensemble = EnsembleModel(model_rf, model_sec, use_ensemble=CFG.get("enable_ensemble", True))
    predictions = ensemble.predict(X_test)
    metric = f1_score(y_test, predictions, average="macro", zero_division=0)

    print(f"\n[{symbol}] MODEL PERFORMANCE (holdout macro-F1: {metric:.3f})")
    print("=================")
    print(classification_report(
        y_test, predictions,
        target_names=["SELL", "HOLD", "BUY"],
        zero_division=0
    ))

    if save:
        save_model_versioned(symbol, ensemble, metric)

    return ensemble, metric


# ============================================================
# SIGNAL GENERATION & DRIFT MONITORING
# ============================================================

def get_signal(model, df):
    latest = df.iloc[-1]
    X = pd.DataFrame([[latest[f] for f in FEATURES]], columns=FEATURES)

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = max(probabilities)

    signal = {0: "SELL", 2: "BUY"}.get(prediction, "HOLD")
    return signal, confidence, probabilities


def display_signal(symbol, signal, confidence, df):
    latest = df.iloc[-1]
    print("\n" + "=" * 55)
    print(f"        🤖 AI MARKET SIGNAL — {symbol}")
    print("=" * 55)
    print(f"Time       : {latest['time']}")
    print(f"Price      : {latest['close']:.5f}")
    print(f"Signal     : {signal}")
    print(f"Confidence : {confidence * 100:.2f}%")
    print(f"RSI        : {latest['rsi']:.2f}")
    print(f"EMA 20     : {latest['ema_20']:.5f}")
    print(f"EMA 50     : {latest['ema_50']:.5f}")
    print(f"ATR        : {latest['atr']:.5f}")
    print(f"MACD hist  : {latest['macd_hist']:.6f}")
    print(f"BB width   : {latest['bb_width']:.5f}")
    print("=" * 55)


def log_model_monitor(symbol, signal, confidence, probabilities):
    file_exists = os.path.isfile(DRIFT_LOG_FILE)
    try:
        with open(DRIFT_LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "symbol", "signal", "confidence", "p_sell", "p_hold", "p_buy"])
            writer.writerow([
                datetime.now().isoformat(), symbol, signal, confidence,
                probabilities[0], probabilities[1], probabilities[2]
            ])
    except Exception:
        pass


def check_drift(symbol, recent_signals):
    window = CFG["drift_monitor_window"]
    if len(recent_signals) < window:
        return

    recent = recent_signals[-window:]
    hold_ratio = recent.count("HOLD") / len(recent)

    if hold_ratio >= CFG["drift_hold_warning_ratio"]:
        msg = (
            f"⚠️ [{symbol}] {hold_ratio * 100:.0f}% of the last {window} "
            f"signals were HOLD — model may be degenerating, or the "
            f"market is genuinely flat."
        )
        print(msg)
        broadcast_alert(msg)


# ============================================================
# SESSION, SPREAD, & MULTI-TIMEFRAME FILTERS
# ============================================================

def within_trading_session():
    start = CFG["trading_session_start_hour"]
    end = CFG["trading_session_end_hour"]

    if start == 0 and end == 24:
        return True

    hour = datetime.now().hour
    if start <= end:
        return start <= hour < end
    return hour >= start or hour < end


def spread_ok(symbol_info):
    if symbol_info.spread > CFG["max_spread_points"]:
        print(f"⚠️ [{symbol_info.name}] Spread too wide: "
              f"{symbol_info.spread} points (max {CFG['max_spread_points']}).")
        return False
    return True


def trading_allowed(symbol_info):
    if symbol_info.trade_mode == mt5.SYMBOL_TRADE_MODE_DISABLED:
        print(f"⚠️ Trading disabled for {symbol_info.name} right now.")
        return False
    return True


def get_mtf_trend(symbol):
    tf = TIMEFRAME_MAP.get(CFG["mtf_confirmation_timeframe"], mt5.TIMEFRAME_H1)
    slow = CFG["mtf_ema_slow"]
    rates = mt5.copy_rates_from_pos(symbol, tf, 1, slow + 50)

    if rates is None or len(rates) < slow + 5:
        return None

    df = pd.DataFrame(rates)
    ema_fast = df["close"].ewm(span=CFG["mtf_ema_fast"], adjust=False).mean().iloc[-1]
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean().iloc[-1]

    if ema_fast > ema_slow:
        return "UP"
    if ema_fast < ema_slow:
        return "DOWN"
    return None


def mtf_confirms(signal, symbol):
    trend = get_mtf_trend(symbol)
    if trend is None:
        return True
    if signal == "BUY" and trend != "UP":
        return False
    if signal == "SELL" and trend != "DOWN":
        return False
    return True


# ============================================================
# CORRELATION GUARD (FEATURE 11) & LOSS COOLDOWN (FEATURE 9)
# ============================================================

def check_correlation_guard(symbol, signal):
    """Feature 11: Avoids opening co-directional trades in highly correlated pairs."""
    if not CFG.get("enable_correlation_guard", True):
        return True

    positions = mt5.positions_get()
    bot_positions = [p for p in (positions or []) if p.magic == CFG["magic_number"] and p.symbol != symbol]
    if not bot_positions:
        return True

    threshold = CFG.get("max_correlation_threshold", 0.8)
    timeframe = TIMEFRAME_MAP.get(CFG.get("timeframe", "M15"), mt5.TIMEFRAME_M15)

    rates_curr = mt5.copy_rates_from_pos(symbol, timeframe, 0, 50)
    if rates_curr is None or len(rates_curr) < 30:
        return True

    df_curr = pd.DataFrame(rates_curr)["close"].pct_change().dropna()

    for p in bot_positions:
        rates_other = mt5.copy_rates_from_pos(p.symbol, timeframe, 0, 50)
        if rates_other is None or len(rates_other) < 30:
            continue

        df_other = pd.DataFrame(rates_other)["close"].pct_change().dropna()
        min_len = min(len(df_curr), len(df_other))
        if min_len < 20:
            continue

        corr = np.corrcoef(df_curr.iloc[-min_len:], df_other.iloc[-min_len:])[0, 1]
        other_dir = "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL"

        # Strong positive correlation in same trade direction
        if corr > threshold and signal == other_dir:
            print(f"⚠️ Correlation Guard: [{symbol}] {signal} strongly correlated ({corr:.2f}) with open position [{p.symbol}] {other_dir}.")
            return False

        # Strong inverse correlation in opposite trade directions
        if corr < -threshold and signal != other_dir:
            print(f"⚠️ Correlation Guard: [{symbol}] {signal} strongly inverse-correlated ({corr:.2f}) with open position [{p.symbol}] {other_dir}.")
            return False

    return True


def is_in_loss_cooldown(symbol):
    """Feature 9: Checks if symbol is within loss cooldown window."""
    cooldown_candles = CFG.get("loss_cooldown_candles", 3)
    if cooldown_candles <= 0:
        return False

    last_loss_iso = STATE.get("loss_cooldown", {}).get(symbol)
    if not last_loss_iso:
        return False

    try:
        loss_time = datetime.fromisoformat(last_loss_iso)
        timeframe = TIMEFRAME_MAP.get(CFG.get("timeframe", "M15"), mt5.TIMEFRAME_M15)
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, cooldown_candles + 2)
        if rates is None:
            return False

        elapsed = sum(1 for r in rates if datetime.fromtimestamp(r["time"]) > loss_time)
        if elapsed < cooldown_candles:
            return True
    except Exception:
        pass

    return False


def record_loss_cooldown(symbol):
    STATE.setdefault("loss_cooldown", {})[symbol] = datetime.now().isoformat()
    save_state(STATE)


# ============================================================
# POSITION SIZING & RISK MANAGEMENT (FEATURE 6)
# ============================================================

def get_pip_size(symbol_info):
    if symbol_info.digits in (3, 5):
        return symbol_info.point * 10
    return symbol_info.point


def compute_sl_tp_distance(atr_value, symbol_info):
    pip_size = get_pip_size(symbol_info)
    if atr_value and atr_value > 0:
        sl_dist = atr_value * CFG["atr_sl_multiplier"]
        tp_dist = atr_value * CFG["atr_tp_multiplier"]
    else:
        sl_dist = CFG["fallback_sl_pips"] * pip_size
        tp_dist = CFG["fallback_tp_pips"] * pip_size

    return sl_dist, tp_dist


def calculate_lot_size(balance, sl_distance_price, symbol_info, confidence=None):
    """
    Feature 6: Position sizing incorporating risk% and optional confidence multiplier.
    """
    risk_amount = balance * CFG["risk_per_trade"]

    tick_size = symbol_info.trade_tick_size
    tick_value = symbol_info.trade_tick_value

    if tick_size <= 0 or tick_value <= 0 or sl_distance_price <= 0:
        return symbol_info.volume_min

    loss_per_lot = (sl_distance_price / tick_size) * tick_value
    if loss_per_lot <= 0:
        return symbol_info.volume_min

    raw_lots = risk_amount / loss_per_lot

    # Confidence scaling (Feature 6)
    if CFG.get("enable_confidence_sizing", True) and confidence is not None:
        min_conf = CFG.get("min_confidence", 0.55)
        conf_clamped = max(min_conf, min(1.0, confidence))
        conf_ratio = (conf_clamped - min_conf) / max(0.01, (1.0 - min_conf))
        multiplier = 0.6 + 0.6 * conf_ratio  # Scales between 0.6x and 1.2x
        raw_lots *= multiplier

    step = symbol_info.volume_step
    lots = np.floor(raw_lots / step) * step
    lots = max(lots, symbol_info.volume_min)
    lots = min(lots, symbol_info.volume_max)
    return round(lots, 2)


def position_risk_amount(position, symbol_info):
    if not position.sl or symbol_info is None:
        return 0.0

    distance = abs(position.price_open - position.sl)
    tick_size = symbol_info.trade_tick_size
    tick_value = symbol_info.trade_tick_value

    if tick_size <= 0:
        return 0.0

    return (distance / tick_size) * tick_value * position.volume


def total_open_risk_amount():
    positions = mt5.positions_get()
    if not positions:
        return 0.0

    total = 0.0
    for p in positions:
        if p.magic != CFG["magic_number"]:
            continue
        info = mt5.symbol_info(p.symbol)
        total += position_risk_amount(p, info)

    return total


def within_total_risk_budget(new_trade_risk_amount, balance):
    if balance <= 0:
        return False

    current = total_open_risk_amount()
    projected_pct = (current + new_trade_risk_amount) / balance

    if projected_pct > CFG["max_total_risk_pct"]:
        print(f"⚠️ Adding this trade would put combined open risk at "
              f"{projected_pct * 100:.2f}%, above the "
              f"{CFG['max_total_risk_pct'] * 100:.1f}% cap.")
        return False

    return True


def refresh_daily_loss_guard():
    today = str(datetime.now().date())
    account = mt5.account_info()
    if account is None:
        return

    if STATE.get("day") != today:
        STATE["day"] = today
        STATE["start_equity"] = account.equity
        STATE["halted"] = False
        print(f"📅 New trading day. Baseline equity: {account.equity:.2f}")
        save_state(STATE)
    else:
        start_equity = STATE.get("start_equity")
        if start_equity:
            drawdown = (start_equity - account.equity) / start_equity
            if drawdown >= CFG["max_daily_loss_pct"] and not STATE.get("halted"):
                STATE["halted"] = True
                save_state(STATE)
                msg = (
                    f"🛑 Daily loss limit hit: {drawdown * 100:.2f}% down "
                    f"from {start_equity:.2f}. New trades halted until tomorrow."
                )
                print(msg)
                broadcast_alert(msg)


def daily_loss_ok():
    return not STATE.get("halted", False)


# ============================================================
# TRADE LOGGING & SLIPPAGE
# ============================================================

def log_trade(symbol, action, signal, volume, price, sl, tp, retcode, comment="", profit=0.0):
    file_exists = os.path.isfile(TRADE_LOG_FILE)
    try:
        with open(TRADE_LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "action", "signal", "symbol", "volume", "price", "sl", "tp", "retcode", "comment", "profit"])
            writer.writerow([
                datetime.now().isoformat(), action, signal, symbol,
                volume, price, sl, tp, retcode, comment, profit
            ])
    except Exception as e:
        print(f"⚠️ CSV trade logging error: {e}")

    log_trade_sqlite(symbol, action, signal, volume, price, sl, tp, retcode, comment, profit)


def log_slippage(symbol, requested_price, filled_price, symbol_info):
    if not symbol_info or symbol_info.point <= 0:
        return

    points = abs(filled_price - requested_price) / symbol_info.point
    file_exists = os.path.isfile(SLIPPAGE_LOG_FILE)

    try:
        with open(SLIPPAGE_LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "symbol", "requested_price", "filled_price", "slippage_points"])
            writer.writerow([datetime.now().isoformat(), symbol, requested_price, filled_price, points])
    except Exception:
        pass

    if points > 0:
        print(f"📏 [{symbol}] Slippage: {points:.1f} points (requested {requested_price}, filled {filled_price})")


# ============================================================
# ORDER EXECUTION & LIFECYCLE MANAGEMENT
# ============================================================

def get_open_bot_position(symbol):
    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return None
    for pos in positions:
        if pos.magic == CFG["magic_number"]:
            return pos
    return None


def count_bot_positions():
    positions = mt5.positions_get()
    if not positions:
        return 0
    return sum(1 for p in positions if p.magic == CFG["magic_number"])


def get_filling_mode(symbol_info):
    if symbol_info.filling_mode & mt5.SYMBOL_FILLING_FOK:
        return mt5.ORDER_FILLING_FOK
    if symbol_info.filling_mode & mt5.SYMBOL_FILLING_IOC:
        return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN


RETRYABLE_RETCODES = {
    getattr(mt5, "TRADE_RETCODE_REQUOTE", 10004),
    getattr(mt5, "TRADE_RETCODE_PRICE_CHANGED", 10020),
    getattr(mt5, "TRADE_RETCODE_PRICE_OFF", 10021),
    getattr(mt5, "TRADE_RETCODE_TIMEOUT", 10012),
    getattr(mt5, "TRADE_RETCODE_CONNECTION", 10031),
}


def send_order_with_retry(request, symbol):
    result = None
    for attempt in range(1, CFG["order_max_retries"] + 1):
        result = mt5.order_send(request)
        if result is None:
            print(f"❌ [{symbol}] order_send returned None (attempt {attempt}). {mt5.last_error()}")
            time.sleep(CFG["order_retry_delay_sec"])
            continue

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            return result

        if result.retcode in RETRYABLE_RETCODES and attempt < CFG["order_max_retries"]:
            print(f"↻ [{symbol}] Retryable retcode {result.retcode} ({result.comment}) — retrying ({attempt}/{CFG['order_max_retries']})")
            time.sleep(CFG["order_retry_delay_sec"])
            tick = mt5.symbol_info_tick(symbol)
            if tick:
                request["price"] = tick.ask if request["type"] == mt5.ORDER_TYPE_BUY else tick.bid
            continue

        return result

    return result


def close_position(symbol, position):
    symbol_info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)

    if symbol_info is None or tick is None:
        print(f"❌ [{symbol}] Could not fetch symbol/tick info to close position.")
        return False

    is_buy = position.type == mt5.ORDER_TYPE_BUY
    close_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
    price = tick.bid if is_buy else tick.ask

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": position.volume,
        "type": close_type,
        "position": position.ticket,
        "price": price,
        "deviation": CFG["order_deviation"],
        "magic": CFG["magic_number"],
        "comment": "AI_BOT_V6_CLOSE",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": get_filling_mode(symbol_info),
    }

    result = send_order_with_retry(request, symbol)
    if result is None:
        return False

    success = result.retcode == mt5.TRADE_RETCODE_DONE
    print(f"{'✅' if success else '❌'} [{symbol}] Close #{position.ticket}: "
          f"retcode {result.retcode} ({result.comment})")

    profit = getattr(position, "profit", 0.0)
    log_trade(symbol, "CLOSE", "SELL" if is_buy else "BUY",
              position.volume, price, position.sl, position.tp,
              result.retcode, result.comment, profit)

    if success:
        if profit < 0:
            record_loss_cooldown(symbol)
            print(f"⏳ [{symbol}] Recorded loss cooldown ({CFG.get('loss_cooldown_candles', 3)} candles).")

        filled_price = getattr(result, "price", price)
        log_slippage(symbol, price, filled_price, symbol_info)
        broadcast_alert(f"[{symbol}] Closed position #{position.ticket} (P/L: {profit:+.2f})")

    return success


def close_all_bot_positions():
    """Emergency close for all open bot positions."""
    positions = mt5.positions_get()
    bot_positions = [p for p in (positions or []) if p.magic == CFG["magic_number"]]
    if not bot_positions:
        return "No open bot positions found."

    closed = 0
    for p in bot_positions:
        if close_position(p.symbol, p):
            closed += 1
    return f"Closed {closed}/{len(bot_positions)} open positions."


def close_symbol_bot_positions(symbol):
    """Closes all bot positions for a specific symbol."""
    symbol = symbol.upper().strip()
    positions = mt5.positions_get(symbol=symbol)
    bot_positions = [p for p in (positions or []) if p.magic == CFG["magic_number"]]
    if not bot_positions:
        return f"No open bot positions found for {symbol}."

    closed = 0
    for p in bot_positions:
        if close_position(symbol, p):
            closed += 1
    return f"Closed {closed}/{len(bot_positions)} positions for {symbol}."


def send_order(symbol, signal, lots, symbol_info, tick, atr_value):
    is_buy = signal == "BUY"
    order_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL
    price = tick.ask if is_buy else tick.bid

    sl_dist, tp_dist = compute_sl_tp_distance(atr_value, symbol_info)

    if is_buy:
        sl, tp = price - sl_dist, price + tp_dist
    else:
        sl, tp = price + sl_dist, price - tp_dist

    digits = symbol_info.digits
    sl, tp = round(sl, digits), round(tp, digits)

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lots,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": CFG["order_deviation"],
        "magic": CFG["magic_number"],
        "comment": "AI_BOT_V6",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": get_filling_mode(symbol_info),
    }

    result = send_order_with_retry(request, symbol)
    if result is None:
        log_trade(symbol, "OPEN_FAILED", signal, lots, price, sl, tp, -1, "no result")
        return False

    success = result.retcode == mt5.TRADE_RETCODE_DONE
    print(f"{'✅' if success else '❌'} [{symbol}] {signal}: {lots} lots @ "
          f"{price:.5f}, SL {sl}, TP {tp} — retcode {result.retcode} ({result.comment})")

    log_trade(symbol, "OPEN", signal, lots, price, sl, tp, result.retcode, result.comment)

    if success:
        filled_price = getattr(result, "price", price)
        log_slippage(symbol, price, filled_price, symbol_info)
        broadcast_alert(f"[{symbol}] Opened {signal} {lots} lots @ {price:.5f} (SL {sl}, TP {tp})")

    return success


def get_latest_atr(symbol, fallback_pips=20):
    timeframe = TIMEFRAME_MAP.get(CFG.get("timeframe", "M15"), mt5.TIMEFRAME_M15)
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 30)
    symbol_info = mt5.symbol_info(symbol)
    pip_size = get_pip_size(symbol_info) if symbol_info else 0.0001

    if rates is None or len(rates) < 15:
        return fallback_pips * pip_size

    df = pd.DataFrame(rates)
    high_low = df["high"] - df["low"]
    high_close = abs(df["high"] - df["close"].shift())
    low_close = abs(df["low"] - df["close"].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = true_range.rolling(14).mean().iloc[-1]
    return atr if pd.notna(atr) and atr > 0 else fallback_pips * pip_size


def manage_open_positions():
    """
    Features 1 & 2:
    - Trailing Stop Loss
    - Partial Position Close (Scale Out)
    """
    positions = mt5.positions_get()
    if not positions:
        return

    bot_positions = [p for p in positions if p.magic == CFG["magic_number"]]
    if not bot_positions:
        return

    partially_closed = STATE.setdefault("partially_closed_tickets", [])

    for p in bot_positions:
        symbol = p.symbol
        symbol_info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if not symbol_info or not tick:
            continue

        pip_size = get_pip_size(symbol_info)
        atr_value = get_latest_atr(symbol)
        is_buy = p.type == mt5.ORDER_TYPE_BUY
        digits = symbol_info.digits
        min_stop_distance = max(symbol_info.trade_stops_level or 10, 10) * symbol_info.point

        # ----------------------------------------------------
        # Feature 2: Partial Position Close (Scale Out)
        # ----------------------------------------------------
        if CFG.get("enable_partial_close", True) and p.ticket not in partially_closed:
            profit_dist = (tick.bid - p.price_open) if is_buy else (p.price_open - tick.ask)
            target_scale_dist = atr_value * CFG.get("partial_close_atr", 1.5)

            if profit_dist >= target_scale_dist:
                close_volume = p.volume * CFG.get("partial_close_ratio", 0.5)
                step = symbol_info.volume_step
                close_volume = np.floor(close_volume / step) * step
                close_volume = max(close_volume, symbol_info.volume_min)

                if close_volume < p.volume and close_volume >= symbol_info.volume_min:
                    print(f"🎯 [{symbol}] Scaling out {close_volume:.2f} lots on position #{p.ticket} (+{profit_dist/pip_size:.1f} pips)")
                    req = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": symbol,
                        "volume": round(close_volume, 2),
                        "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
                        "position": p.ticket,
                        "price": tick.bid if is_buy else tick.ask,
                        "deviation": CFG["order_deviation"],
                        "magic": CFG["magic_number"],
                        "comment": "AI_SCALE_OUT",
                        "type_time": mt5.ORDER_TIME_GTC,
                        "type_filling": get_filling_mode(symbol_info),
                    }
                    res = send_order_with_retry(req, symbol)
                    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                        partially_closed.append(p.ticket)
                        save_state(STATE)
                        # Lock the original entry after TP1. The ticket flag
                        # makes this stage idempotent across polling cycles.
                        breakeven_sl = round(p.price_open, digits)
                        if is_buy:
                            valid_breakeven = breakeven_sl < tick.bid and (tick.bid - breakeven_sl) >= min_stop_distance
                        else:
                            valid_breakeven = breakeven_sl > tick.ask and (breakeven_sl - tick.ask) >= min_stop_distance
                        if valid_breakeven and (p.sl == 0 or (is_buy and breakeven_sl > p.sl) or (not is_buy and breakeven_sl < p.sl)):
                            be_req = {
                                "action": mt5.TRADE_ACTION_SLTP,
                                "symbol": symbol,
                                "position": p.ticket,
                                "sl": breakeven_sl,
                                "tp": p.tp,
                            }
                            be_res = mt5.order_send(be_req)
                            if not be_res or be_res.retcode != mt5.TRADE_RETCODE_DONE:
                                print(f"⚠️ [{symbol}] Partial close succeeded but breakeven update failed for #{p.ticket}.")
                        broadcast_alert(f"🎯 [{symbol}] Scaled out {close_volume:.2f} lots from #{p.ticket} at +{profit_dist/pip_size:.1f} pips.")

        # ----------------------------------------------------
        # Feature 1: Trailing Stop Loss
        # ----------------------------------------------------
        if CFG.get("enable_trailing_sl", True):
            activation_dist = atr_value * CFG.get("trailing_sl_activation_atr", 1.0)
            trail_dist = atr_value * CFG.get("trailing_sl_distance_atr", 1.0)

            if is_buy:
                profit_dist = tick.bid - p.price_open
                if profit_dist >= activation_dist:
                    proposed_sl = round(tick.bid - trail_dist, digits)
                    # Protect profit: must be above open price, above current SL, and respect stops level
                    if (proposed_sl > p.price_open) and (p.sl == 0 or proposed_sl > p.sl + (symbol_info.point * 5)) and (tick.bid - proposed_sl >= min_stop_distance):
                        req = {
                            "action": mt5.TRADE_ACTION_SLTP,
                            "symbol": symbol,
                            "position": p.ticket,
                            "sl": proposed_sl,
                            "tp": p.tp,
                        }
                        res = mt5.order_send(req)
                        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                            print(f"📈 [{symbol}] Trailed SL for #{p.ticket} -> {proposed_sl:.5f}")
                            broadcast_alert(f"📈 [{symbol}] Trailed SL for #{p.ticket} -> {proposed_sl:.5f}")
            else:
                profit_dist = p.price_open - tick.ask
                if profit_dist >= activation_dist:
                    proposed_sl = round(tick.ask + trail_dist, digits)
                    # Protect profit: must be below open price, below current SL, and respect stops level
                    if (proposed_sl < p.price_open) and (p.sl == 0 or proposed_sl < p.sl - (symbol_info.point * 5)) and (proposed_sl - tick.ask >= min_stop_distance):
                        req = {
                            "action": mt5.TRADE_ACTION_SLTP,
                            "symbol": symbol,
                            "position": p.ticket,
                            "sl": proposed_sl,
                            "tp": p.tp,
                        }
                        res = mt5.order_send(req)
                        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                            print(f"📉 [{symbol}] Trailed SL for #{p.ticket} -> {proposed_sl:.5f}")
                            broadcast_alert(f"📉 [{symbol}] Trailed SL for #{p.ticket} -> {proposed_sl:.5f}")


def manage_position(symbol, signal, confidence, atr_value):
    if not CFG["live_trading"]:
        print(f"🛡️ [{symbol}] LIVE TRADING OFF — no order sent.")
        return

    if CONTROL_STATE["paused"]:
        print(f"⏸ [{symbol}] Bot is paused via Telegram — no action.")
        return

    if signal == "HOLD":
        print(f"ℹ️ [{symbol}] Signal is HOLD — no action.")
        return

    if confidence < CFG["min_confidence"]:
        print(f"ℹ️ [{symbol}] Confidence {confidence * 100:.2f}% below "
              f"minimum {CFG['min_confidence'] * 100:.0f}% — no action.")
        return

    refresh_daily_loss_guard()

    if not daily_loss_ok():
        print(f"🛑 [{symbol}] Daily loss limit reached — no new trades today.")
        return

    if not within_trading_session():
        print(f"ℹ️ [{symbol}] Outside configured trading session — no action.")
        return

    if in_news_blackout(symbol):
        print(f"ℹ️ [{symbol}] Inside a news blackout window — no action.")
        return

    if is_in_loss_cooldown(symbol):
        print(f"ℹ️ [{symbol}] In loss cooldown window — skipping entry.")
        return

    if not mtf_confirms(signal, symbol):
        print(f"ℹ️ [{symbol}] Higher-timeframe trend disagrees with {signal} — no action.")
        return

    if not check_correlation_guard(symbol, signal):
        return

    symbol_info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)

    if symbol_info is None or tick is None:
        print(f"❌ [{symbol}] Could not fetch symbol/tick info.")
        return

    if not trading_allowed(symbol_info):
        return

    if not spread_ok(symbol_info):
        return

    existing = get_open_bot_position(symbol)

    if existing is not None:
        existing_direction = "BUY" if existing.type == mt5.ORDER_TYPE_BUY else "SELL"
        if existing_direction == signal:
            print(f"ℹ️ [{symbol}] Already in a matching {existing_direction} position (#{existing.ticket}) — no action.")
            return

        print(f"🔄 [{symbol}] Signal flipped to {signal}, closing existing {existing_direction} position #{existing.ticket} first.")
        if not close_position(symbol, existing):
            print(f"❌ [{symbol}] Failed to close existing position — skipping new entry.")
            return
    else:
        if count_bot_positions() >= CFG["max_concurrent_positions"]:
            print(f"ℹ️ [{symbol}] Max concurrent positions ({CFG['max_concurrent_positions']}) reached — no new entry.")
            return

    account = mt5.account_info()
    if account is None:
        print(f"❌ [{symbol}] Could not fetch account info for sizing.")
        return

    sl_dist, _ = compute_sl_tp_distance(atr_value, symbol_info)
    lots = calculate_lot_size(account.balance, sl_dist, symbol_info, confidence)

    new_trade_risk_amount = account.balance * CFG["risk_per_trade"]
    if not within_total_risk_budget(new_trade_risk_amount, account.balance):
        print(f"🛑 [{symbol}] Skipping entry — would exceed aggregate risk cap.")
        return

    print(f"📐 [{symbol}] Position size: {lots} lots (risking {CFG['risk_per_trade'] * 100:.1f}% with confidence {confidence * 100:.1f}%)")
    send_order(symbol, signal, lots, symbol_info, tick, atr_value)

    STATE.setdefault("last_traded_candle", {})[symbol] = datetime.now().isoformat()
    save_state(STATE)


# ============================================================
# BACKTESTING
# ============================================================

def backtest(symbol, df, model, symbol_info):
    print(f"\n📊 [{symbol}] Running quick backtest...")
    df = df.copy()

    X = df[FEATURES]
    df["prediction"] = model.predict(X)
    df["future_return"] = (df["close"].shift(-CFG["horizon"]).sub(df["close"]) / df["close"])

    trades = df[df["prediction"] != 1].copy()
    if len(trades) == 0:
        print("No trades generated.")
        return

    trades["strategy_return"] = np.where(
        trades["prediction"] == 2,
        trades["future_return"],
        -trades["future_return"]
    )

    pip_size = get_pip_size(symbol_info) if symbol_info else 0.0001
    spread_cost_price = CFG["spread_cost_pips_estimate"] * pip_size
    trades["cost_fraction"] = spread_cost_price / trades["close"]
    trades["net_return"] = trades["strategy_return"] - trades["cost_fraction"]

    win_rate = (trades["net_return"] > 0).mean()
    total_return = trades["net_return"].sum()
    gross_return = trades["strategy_return"].sum()

    print(f"\n[{symbol}] QUICK BACKTEST (spread-adjusted)")
    print("--------------------------------")
    print(f"Trades          : {len(trades)}")
    print(f"Win rate (net)  : {win_rate * 100:.2f}%")
    print(f"Gross return    : {gross_return * 100:.2f}%")
    print(f"Net return      : {total_return * 100:.2f}%")
    print("--------------------------------")


def walk_forward_backtest(symbol, raw_df, symbol_info):
    n_folds = CFG["walk_forward_folds"]
    prepared, X, y = prepare_dataset(raw_df)
    n = len(X)

    if n < 200:
        print(f"⚠️ [{symbol}] Not enough data for a walk-forward backtest.")
        return

    fold_size = n // (n_folds + 1)
    all_net_returns = []

    for i in range(n_folds):
        train_end = fold_size * (i + 1)
        test_end = train_end + fold_size
        if test_end > n:
            break

        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_test = X.iloc[train_end:test_end]
        test_df = prepared.iloc[train_end:test_end].copy()

        fold_model = RandomForestClassifier(
            n_estimators=150, max_depth=8, min_samples_leaf=10,
            random_state=42, class_weight="balanced"
        )
        fold_model.fit(X_train, y_train)

        test_df["prediction"] = fold_model.predict(X_test)
        test_df["future_return"] = (
            test_df["close"].shift(-CFG["horizon"]).sub(test_df["close"]) / test_df["close"]
        )

        trades = test_df[test_df["prediction"] != 1].copy()
        if len(trades) == 0:
            continue

        trades["strategy_return"] = np.where(
            trades["prediction"] == 2,
            trades["future_return"],
            -trades["future_return"]
        )

        pip_size = get_pip_size(symbol_info) if symbol_info else 0.0001
        cost_fraction = (CFG["spread_cost_pips_estimate"] * pip_size) / trades["close"]
        trades["net_return"] = trades["strategy_return"] - cost_fraction
        all_net_returns.extend(trades["net_return"].dropna().tolist())

    if not all_net_returns:
        print(f"[{symbol}] Walk-forward: no trades generated across folds.")
        return

    returns = np.array(all_net_returns)
    cumulative = np.cumsum(returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = running_max - cumulative
    max_drawdown = drawdown.max()

    mean_r = returns.mean()
    std_r = returns.std()
    sharpe = mean_r / std_r if std_r > 0 else 0.0

    downside = returns[returns < 0]
    downside_std = downside.std() if len(downside) > 0 else 0.0
    sortino = mean_r / downside_std if downside_std > 0 else 0.0

    print(f"\n[{symbol}] WALK-FORWARD BACKTEST ({n_folds} folds)")
    print("--------------------------------")
    print(f"Trades           : {len(returns)}")
    print(f"Win rate         : {(returns > 0).mean() * 100:.2f}%")
    print(f"Total net return : {returns.sum() * 100:.2f}%")
    print(f"Max drawdown     : {max_drawdown * 100:.2f}%")
    print(f"Sharpe  (unann)  : {sharpe:.3f}")
    print(f"Sortino (unann)  : {sortino:.3f}")
    print("--------------------------------")


# ============================================================
# INTERACTIVE DASHBOARD WITH LIVE CHART (FEATURE 8)
# ============================================================

def generate_dashboard():
    """Feature 8: Modern HTML5 Dashboard with Chart.js equity curve & trade table."""
    try:
        account = mt5.account_info()
        positions = mt5.positions_get()
        bot_positions = [p for p in (positions or []) if p.magic == CFG["magic_number"]]

        recent_trades = []
        if os.path.isfile(TRADE_LOG_FILE):
            with open(TRADE_LOG_FILE) as f:
                rows = list(csv.reader(f))
                recent_trades = rows[:1] + rows[-15:] if len(rows) > 16 else rows

        # Load equity snapshots for Chart.js
        chart_labels = []
        chart_equity = []
        if os.path.isfile(SQLITE_DB_FILE):
            try:
                conn = sqlite3.connect(SQLITE_DB_FILE)
                cur = conn.cursor()
                cur.execute("SELECT timestamp, equity FROM equity_snapshots ORDER BY id DESC LIMIT 50")
                rows = cur.fetchall()[::-1]
                for r in rows:
                    chart_labels.append(r[0][11:19] if len(r[0]) >= 19 else r[0])
                    chart_equity.append(r[1])
                conn.close()
            except Exception:
                pass

        if not chart_equity and account:
            chart_labels = ["Now"]
            chart_equity = [account.equity]

        halted = STATE.get("halted", False)
        paused = CONTROL_STATE["paused"]
        bal_val = account.balance if account else 0.0
        eq_val = account.equity if account else 0.0

        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>MT5 AI Bot V6 Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 20px; background: #121418; color: #e0e0e0; }}
        h1, h2 {{ color: #ffffff; }}
        .card {{ background: #1b1e24; border: 1px solid #2d333b; border-radius: 8px; padding: 18px; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
        th, td {{ border: 1px solid #2d333b; padding: 8px 12px; font-size: 13px; text-align: left; }}
        th {{ background: #22272e; color: #58a6ff; }}
        tr:nth-child(even) {{ background: #171a1f; }}
        .badge {{ padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; }}
        .ok {{ background: #238636; color: white; }}
        .bad {{ background: #da3633; color: white; }}
        .warn {{ background: #d29922; color: black; }}
        .chart-box {{ width: 100%; max-height: 280px; margin-top: 10px; }}
    </style>
</head>
<body>
    <h1>🤖 MT5 AI Trading Bot V6 Dashboard</h1>
    <p>Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <div class="card">
        <h2>Account Overview</h2>
        <p>
            <strong>Balance:</strong> ${bal_val:.2f} &nbsp;|&nbsp;
            <strong>Equity:</strong> ${eq_val:.2f} &nbsp;|&nbsp;
            <strong>Status:</strong>
            <span class="badge {'bad' if halted else 'ok'}">{'HALTED (Daily Limit)' if halted else 'NORMAL'}</span>
            <span class="badge {'warn' if paused else 'ok'}">{'PAUSED' if paused else 'RUNNING'}</span>
            <span class="badge {'ok' if CFG['live_trading'] else 'warn'}">{'LIVE' if CFG['live_trading'] else 'PAPER / MONITOR'}</span>
        </p>
        <div class="chart-box">
            <canvas id="equityChart"></canvas>
        </div>
    </div>

    <div class="card">
        <h2>Open Bot Positions ({len(bot_positions)})</h2>
        <table>
            <tr>
                <th>Symbol</th><th>Type</th><th>Volume</th><th>Open Price</th><th>SL</th><th>TP</th><th>Profit ($)</th>
            </tr>
"""
        for p in bot_positions:
            direction = "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL"
            color = "#3fb950" if p.profit >= 0 else "#f85149"
            html += f"""            <tr>
                <td><strong>{p.symbol}</strong></td>
                <td>{direction}</td>
                <td>{p.volume}</td>
                <td>{p.price_open}</td>
                <td>{p.sl}</td>
                <td>{p.tp}</td>
                <td style="color: {color}; font-weight: bold;">{p.profit:+.2f}</td>
            </tr>\n"""

        html += """        </table>
    </div>

    <div class="card">
        <h2>Recent Trade Log</h2>
        <table>\n"""

        if recent_trades:
            html += "            <tr>" + "".join(f"<th>{c}</th>" for c in recent_trades[0]) + "</tr>\n"
            for row in recent_trades[1:]:
                html += "            <tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>\n"
        html += """        </table>
    </div>

    <script>
        const ctx = document.getElementById('equityChart');
        if (ctx) {
            new Chart(ctx, {
                type: 'line',
                data: {
                    labels: """ + json.dumps(chart_labels) + """,
                    datasets: [{
                        label: 'Equity ($)',
                        data: """ + json.dumps(chart_equity) + """,
                        borderColor: '#58a6ff',
                        backgroundColor: 'rgba(88, 166, 255, 0.1)',
                        fill: true,
                        tension: 0.2
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { grid: { color: '#2d333b' }, ticks: { color: '#8b949e' } },
                        y: { grid: { color: '#2d333b' }, ticks: { color: '#8b949e' } }
                    }
                }
            });
        }
    </script>
</body>
</html>"""

        with open(DASHBOARD_FILE, "w", encoding="utf-8") as f:
            f.write(html)
    except Exception as e:
        print(f"⚠️ Dashboard generation failed: {e}")


# ============================================================
# REST API SERVER (FEATURE 16)
# ============================================================

class BotApiHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code, data):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, default=str).encode("utf-8"))

    def do_GET(self):
        if self.path == "/status":
            if os.path.isfile(STATUS_FILE):
                try:
                    with open(STATUS_FILE, "r") as f:
                        self._send_json(200, json.load(f))
                    return
                except Exception:
                    pass
            self._send_json(200, {"status": "online", "paused": CONTROL_STATE["paused"]})

        elif self.path == "/positions":
            positions = mt5.positions_get()
            bot_pos = [
                {
                    "symbol": p.symbol,
                    "type": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                    "volume": p.volume,
                    "price_open": p.price_open,
                    "sl": p.sl,
                    "tp": p.tp,
                    "profit": p.profit,
                    "ticket": p.ticket
                }
                for p in (positions or []) if p.magic == CFG["magic_number"]
            ]
            self._send_json(200, {"positions": bot_pos})

        elif self.path == "/summary":
            self._send_json(200, {"summary": generate_pnl_summary(7)})

        else:
            self._send_json(404, {"error": "Endpoint not found"})

    def do_POST(self):
        if self.path == "/pause":
            CONTROL_STATE["paused"] = True
            self._send_json(200, {"status": "paused"})

        elif self.path == "/resume":
            CONTROL_STATE["paused"] = False
            self._send_json(200, {"status": "resumed"})

        elif self.path == "/closeall":
            msg = close_all_bot_positions()
            self._send_json(200, {"status": "success", "message": msg})

        else:
            self._send_json(404, {"error": "Endpoint not found"})

    def log_message(self, format, *args):
        # Silence console log spam for cleaner bot output
        pass


def start_rest_api_server():
    """Feature 16: Starts embedded lightweight HTTP server in daemon thread."""
    if not CFG.get("enable_rest_api", True):
        return

    host = CFG.get("rest_api_host", "127.0.0.1")
    port = CFG.get("rest_api_port", 8080)

    def run_server():
        try:
            server = HTTPServer((host, port), BotApiHandler)
            print(f"🌐 REST API server active at http://{host}:{port}/")
            server.serve_forever()
        except Exception as e:
            print(f"⚠️ REST API could not bind to {host}:{port}: {e}")

    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()


# ============================================================
# PER-SYMBOL RUNTIME CONTEXT
# ============================================================

class SymbolContext:
    def __init__(self, symbol):
        self.symbol = symbol
        self.model = None
        self.model_metric = None
        self.prepared_df = None
        self.last_candle_time = None
        self.candles_since_training = 0
        self.recent_signals = []


def poll_new_candle(symbol, last_candle_time):
    timeframe = TIMEFRAME_MAP[CFG["timeframe"]]
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 2)
    if rates is None or len(rates) < 2:
        return None

    latest_closed = pd.to_datetime(rates[-2]["time"], unit="s")
    if last_candle_time is None or latest_closed > last_candle_time:
        return latest_closed

    return None


def maybe_promote_model(ctx, new_model, new_metric):
    symbol = ctx.symbol
    if ctx.model is None or ctx.model_metric is None:
        ctx.model, ctx.model_metric = new_model, new_metric
        print(f"✅ [{symbol}] Initial model set (holdout macro-F1: {new_metric:.3f})")
        return

    threshold = ctx.model_metric * CFG["model_promotion_tolerance"]
    if new_metric >= threshold:
        print(f"✅ [{symbol}] New model promoted ({new_metric:.3f} vs previous {ctx.model_metric:.3f})")
        ctx.model, ctx.model_metric = new_model, new_metric
    else:
        print(f"⚠️ [{symbol}] New model rejected — holdout macro-F1 "
              f"{new_metric:.3f} is below {threshold:.3f} "
              f"({CFG['model_promotion_tolerance'] * 100:.0f}% of current "
              f"{ctx.model_metric:.3f}). Keeping existing model.")


def process_symbol(ctx):
    symbol = ctx.symbol
    df = get_data(symbol)
    if df is None:
        print(f"⚠️ [{symbol}] Failed to retrieve data.")
        return

    prepared_df, X, y = prepare_dataset(df)
    ctx.prepared_df = prepared_df
    ctx.candles_since_training += 1

    if ctx.candles_since_training >= CFG["retrain_every_candles"]:
        print(f"\n🔄 [{symbol}] Retraining candidate model...")
        new_model, new_metric = train_model(symbol, X, y, save=False)
        maybe_promote_model(ctx, new_model, new_metric)

        if ctx.model is new_model:
            save_model_versioned(symbol, new_model, new_metric)
            symbol_info = mt5.symbol_info(symbol)
            backtest(symbol, prepared_df, ctx.model, symbol_info)

        ctx.candles_since_training = 0

    ai_signal, confidence, probabilities = get_signal(ctx.model, prepared_df)
    signal, strategy_reason = regime_strategy_signal(
        prepared_df, ai_signal, confidence
    )
    display_signal(symbol, signal, confidence, prepared_df)
    print(f"Strategy  : {strategy_reason} (AI={ai_signal})")
    log_model_monitor(symbol, signal, confidence, probabilities)

    ctx.recent_signals.append(signal)
    check_drift(symbol, ctx.recent_signals)

    latest_candle_time = prepared_df.iloc[-1]["time"]
    last_traded_iso = STATE.get("last_traded_candle", {}).get(symbol)

    already_traded = (
        last_traded_iso is not None
        and pd.to_datetime(last_traded_iso) == latest_candle_time
    )

    if already_traded:
        print(f"ℹ️ [{symbol}] Already acted on this candle — skipping.")
    else:
        atr_value = prepared_df.iloc[-1]["atr"]
        manage_position(symbol, signal, confidence, atr_value)


# ============================================================
# MAIN BOT RUNNER
# ============================================================

def main():
    print(f"""
============================================================
                 MT5 AI TRADING BOT V6 (PRO)
============================================================

Symbols   : {', '.join(CFG['symbols'])}
Timeframe : {CFG['timeframe']}
Live trading: {"ENABLED (real orders sent!)" if CFG['live_trading'] else "DISABLED (paper / monitor)"}
Config file : {CONFIG_FILE}
State file  : {STATE_FILE}
Dashboard   : {DASHBOARD_FILE}
SQLite DB   : {SQLITE_DB_FILE}

Features Active:
  [x] Trailing Stop Loss & Partial Scale-Out
  [x] Model Ensemble & Confidence Sizing
  [x] Auto News Blackout & Multi-Symbol Correlation Guard
  [x] Dynamic Config Hot-Reload & Model Archiving
  [x] Interactive Telegram (/status, /summary, /close, /closeall)
  [x] Discord Webhooks & Embedded REST API ({CFG.get('rest_api_port', 8080)})

Press CTRL + C to stop.
============================================================
""")

    if not connect_mt5():
        return

    reconcile_state()
    refresh_daily_loss_guard()

    if CFG.get("enable_telegram_alerts"):
        threading.Thread(target=telegram_poll_loop, daemon=True).start()
        print("📡 Telegram remote control active (/pause, /resume, /status, /summary, /close, /closeall).")

    start_rest_api_server()

    contexts = {symbol: SymbolContext(symbol) for symbol in CFG["symbols"]}

    # Initial training and backtest for each symbol
    for symbol, ctx in contexts.items():
        df = get_data(symbol)
        if df is None:
            print(f"❌ [{symbol}] No data — skipping symbol.")
            continue

        prepared_df, X, y = prepare_dataset(df)
        ctx.prepared_df = prepared_df

        model, metric = train_model(symbol, X, y)
        ctx.model, ctx.model_metric = model, metric

        symbol_info = mt5.symbol_info(symbol)
        walk_forward_backtest(symbol, df, symbol_info)

        ai_signal, confidence, probabilities = get_signal(ctx.model, prepared_df)
        signal, strategy_reason = regime_strategy_signal(
            prepared_df, ai_signal, confidence
        )
        display_signal(symbol, signal, confidence, prepared_df)
        print(f"Strategy  : {strategy_reason} (AI={ai_signal})")
        log_model_monitor(symbol, signal, confidence, probabilities)
        ctx.recent_signals.append(signal)

        ctx.last_candle_time = prepared_df.iloc[-1]["time"]

    generate_dashboard()
    write_status_file()

    print("\n🟢 BOT V6 IS RUNNING...")
    print("Monitoring markets & trailing stops...")

    # Continuous event loop
    while True:
        try:
            if not ensure_connection():
                time.sleep(CFG["reconnect_delay_sec"])
                continue

            read_control_file()
            check_config_reload()

            # Active position lifecycle management (trailing SL & partial take profit)
            if CFG["live_trading"]:
                manage_open_positions()

            for symbol, ctx in contexts.items():
                new_candle_time = poll_new_candle(symbol, ctx.last_candle_time)
                if new_candle_time is None:
                    continue

                print(f"\n🕐 [{symbol}] New candle detected: {new_candle_time}")
                process_symbol(ctx)
                ctx.last_candle_time = new_candle_time

            if CFG.get("dashboard_refresh_every_loop", True):
                generate_dashboard()

            write_status_file()
            time.sleep(5)

        except KeyboardInterrupt:
            print("\n\n🛑 Bot stopped by user.")
            break
        except Exception as e:
            print(f"\n❌ Loop error: {e}")
            time.sleep(10)

    mt5.shutdown()
    print("MT5 connection closed.")


if __name__ == "__main__":
    main()
