"""
bot_engine.py — Core decoupled, thread-safe trading engine for MT5 AI Bot.

Runs entirely in a background worker thread.
Exposes control methods (start, stop, pause, resume, set_live, add_symbol, remove_symbol, update_config)
and emits structured events over a thread-safe queue.
Contains NO UI code.
"""

import os
import sys
import math
import time
import json
import csv
import queue
import sqlite3
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Iterable

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score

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

from app_config import (
    APP_DIR, SETTINGS_FILE, STATE_FILE, TRADE_LOG_FILE,
    DRIFT_LOG_FILE, SLIPPAGE_LOG_FILE, SQLITE_DB_FILE,
    MODELS_ARCHIVE_DIR, DEFAULT_SETTINGS, save_settings
)
from feature_pipeline import (
    FEATURES, TIMEFRAME_MINUTES, STRICTNESS_TIERS, create_features, create_target,
    feature_names, regime_strategy_signal,
)
from deriv_engine import DerivEngine
from instrument import InstrumentInfo, MT5SymbolInfoProvider, calculate_position_size
from execution_robustness import IncrementalBarCache, QuoteFreshness, live_spread_allowed
from risk_layer import (
    loss_limit_reached,
    trade_count_limit_reached,
    consecutive_loss_limit_reached,
    currency_exposure_limit_reached,
    total_risk_limit_reached,
    kill_switch_reached,
    leverage_limit_reached,
    stop_out_distance_ok,
)


TIMEFRAME_MAP = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}

RETRYABLE_RETCODES = {
    getattr(mt5, "TRADE_RETCODE_REQUOTE", 10004),
    getattr(mt5, "TRADE_RETCODE_PRICE_CHANGED", 10020),
    getattr(mt5, "TRADE_RETCODE_PRICE_OFF", 10021),
    getattr(mt5, "TRADE_RETCODE_TIMEOUT", 10012),
    getattr(mt5, "TRADE_RETCODE_CONNECTION", 10031),
}

class EnsembleModel:
    """Combines RandomForest with HistGradientBoosting/XGBoost for probability smoothing."""
    def __init__(self, model_rf, model_sec=None, use_ensemble=True):
        self.model_rf = model_rf
        self.model_sec = model_sec
        self.use_ensemble = use_ensemble and (model_sec is not None)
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
            p_sec = self.model_sec.predict_proba(X)
            if p_rf.shape == p_sec.shape:
                return 0.5 * p_rf + 0.5 * p_sec
        except Exception:
            pass
        return p_rf


RETCODE_HINTS = {
    10004: "Price moved before the fill (requote). If it repeats, raise order_deviation.",
    10006: "The broker rejected the request.",
    10013: "Invalid request.",
    10014: "Invalid volume (outside the broker's min / max / step).",
    10015: "Invalid price.",
    10016: "Stop-loss or take-profit is too close to the price for this broker.",
    10017: "Trading is disabled for this account or symbol.",
    10018: "Market is closed.",
    10019: "Not enough free margin for this position size.",
    10020: "Prices changed; the order was not filled.",
    10021: "No quotes available for the symbol.",
    10027: "AutoTrading is switched off in the MT5 terminal (toolbar button must be green).",
    10030: "Broker does not support this order filling mode.",
    10031: "No connection to the trade server.",
}


class SymbolContext:
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.model: Optional[EnsembleModel] = None
        self.model_metric: Optional[float] = None
        self.model_timeframe: Optional[str] = None
        self.prepared_df: Optional[pd.DataFrame] = None
        self.last_candle_time: Optional[datetime] = None
        self.candles_since_training: int = 0
        self.recent_signals: List[str] = []
        self.is_training: bool = False
        self.status: str = "Initializing"


class BotEngine:
    """
    Independent Trading Engine that runs inside a worker thread,
    interfacing directly with MetaTrader5 and streaming events to the UI.
    """

    def __init__(self, config: Optional[dict] = None, event_queue: Optional[queue.Queue] = None,
                 symbol_info_provider=None):
        self.cfg = dict(DEFAULT_SETTINGS)
        if config:
            self.cfg.update(config)
        self.symbol_info_provider = (
            symbol_info_provider or MT5SymbolInfoProvider(lambda symbol: mt5.symbol_info(symbol))
        )

        # Enforce safety default on launch
        self.live_trading = False
        self.paused = True   # Launch paused by default
        self.running = False
        self._stop_requested = False
        self._consecutive_order_failures = 0

        self.event_queue = event_queue or queue.Queue()
        self.lock = threading.RLock()
        self.worker_thread: Optional[threading.Thread] = None
        self.bar_cache = IncrementalBarCache(max_bars=int(self.cfg.get("bars", 10000)))
        self.quote_freshness = QuoteFreshness()
        self._order_outcomes = []          # True = entry order failed
        self._armed_this_session = False   # the kill switch only closes positions once armed
        self._last_flatten_attempt = 0.0

        self.contexts: Dict[str, SymbolContext] = {}
        for s in self.cfg.get("symbols", ["EURUSD"]):
            self.contexts[s] = SymbolContext(s)

        self.state = self._load_state()
        self._calendar_cache = {"timestamp": 0, "events": []}
        self._init_sqlite()

        # Deriv Trader API Engine
        self.deriv_engine = DerivEngine(
            app_id=int(self.cfg.get("deriv_app_id", 1089)),
            token=str(self.cfg.get("deriv_api_token", "")),
            event_callback=self._on_deriv_event
        )
        if self.cfg.get("execution_backend") == "DERIV_API" or self.cfg.get("deriv_api_token"):
            self.deriv_engine.start()

        # Connect to Telegram loop if configured
        if self.cfg.get("enable_telegram_alerts"):
            self._start_telegram_listener()

    def _on_deriv_event(self, event: dict):
        ev_type = event.get("type")
        if ev_type == "log":
            self._log(f"[Deriv] {event.get('message', '')}", event.get("level", "INFO"))
        elif ev_type in ("trade", "order"):
            self.event_queue.put(event)

    # --------------------------------------------------------
    # State & Database Management
    # --------------------------------------------------------

    def _load_state(self) -> dict:
        if os.path.isfile(STATE_FILE):
            try:
                with open(STATE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    data.setdefault("partially_closed_tickets", [])
                    data.setdefault("loss_cooldown", {})
                    data.setdefault("last_traded_candle", {})
                    data.setdefault("peak_equity", None)
                    return data
            except Exception:
                pass
        return {
            "day": None,
            "start_equity": None,
            "halted": False,
            "last_traded_candle": {},
            "partially_closed_tickets": [],
            "loss_cooldown": {},
            "peak_equity": None,
        }

    def _save_state(self):
        try:
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2, default=str)
        except Exception as e:
            self._log(f"⚠️ Failed to save state.json: {e}", "WARN")

    def _init_sqlite(self):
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
            self._log(f"⚠️ SQLite initialization warning: {e}", "WARN")

    # --------------------------------------------------------
    # Event Emission & Logging
    # --------------------------------------------------------

    def _log(self, message: str, level: str = "INFO"):
        ts = datetime.now().strftime("%H:%M:%S")
        event = {
            "type": "log",
            "timestamp": ts,
            "level": level,
            "message": message,
        }
        self.event_queue.put(event)

    def _emit(self, event_type: str, **kwargs):
        payload = {"type": event_type, "timestamp": datetime.now().isoformat()}
        payload.update(kwargs)
        self.event_queue.put(payload)

    def broadcast_alert(self, message: str):
        """Sends alert through Telegram, Discord, and internal event queue."""
        self._emit("alert", message=message)

        # Telegram
        if self.cfg.get("enable_telegram_alerts") and HAS_REQUESTS:
            token = self.cfg.get("telegram_bot_token")
            chat_id = self.cfg.get("telegram_chat_id")
            if token and chat_id:
                try:
                    url = f"https://api.telegram.org/bot{token}/sendMessage"
                    requests.post(url, data={"chat_id": chat_id, "text": message}, timeout=5)
                except Exception:
                    pass

        # Discord
        if self.cfg.get("enable_discord_alerts") and HAS_REQUESTS:
            webhook = self.cfg.get("discord_webhook_url")
            if webhook:
                try:
                    requests.post(webhook, json={"content": message}, timeout=5)
                except Exception:
                    pass

    # --------------------------------------------------------
    # Engine Controls (Called by GUI thread)
    # --------------------------------------------------------

    def start(self):
        with self.lock:
            if self.running:
                return
            self._stop_requested = False
            self.running = True
            self.worker_thread = threading.Thread(target=self._run_loop, daemon=True)
            self.worker_thread.start()
            self._log("🟢 BotEngine worker thread started.", "INFO")

    def stop(self):
        with self.lock:
            if not self.running:
                return
            self._stop_requested = True
            self._log("🛑 BotEngine stop requested...", "WARN")

    def pause(self):
        with self.lock:
            self.paused = True
            self._log("⏸ Trading paused. Signals evaluated, but entries blocked.", "WARN")
            self.broadcast_alert("⏸ MT5 Bot Paused.")

    def resume(self):
        with self.lock:
            self.paused = False
            self._log("▶ Trading resumed.", "INFO")
            self.broadcast_alert("▶ MT5 Bot Resumed.")

    def reset_daily_loss_guard(self) -> Tuple[bool, str]:
        """Clear any tripped risk guard (daily, weekly or kill switch) and re-baseline.

        This intentionally does not arm live trading or resume the engine.  Those
        remain separate operator decisions after a manual safety override.
        """
        with self.lock:
            if not self._halt_reason():
                return False, "The risk guard is not currently halted."

            account = mt5.account_info()
            if account is None:
                return False, "Cannot reset daily loss guard: account information is unavailable."

            cleared = self._halt_reason()
            self.state["day"] = str(datetime.now().date())
            self.state["start_equity"] = account.equity
            self.state["halted"] = False
            if self.state.get("week_halted"):
                self.state["week_start_equity"] = account.equity
                self.state["week_halted"] = False
            if self.state.get("kill_switch"):
                self.state["peak_equity"] = account.equity
                self.state["kill_switch"] = None
                self._order_outcomes.clear()
            self._save_state()
            msg = (
                f"⚠️ Risk guard manually reset ({cleared}). "
                f"New equity baseline: ${account.equity:,.2f}. Live Trading remains OFF."
            )
            self._log(msg, "WARN")
            self.broadcast_alert(msg)
            return True, "Risk guard reset. Live Trading remains OFF."

    def set_live(self, enabled: bool) -> Tuple[bool, str]:
        """
        Highest stakes control. Requires pre-flight checks when arming.
        Returns (success: bool, message: str).
        """
        with self.lock:
            if not enabled:
                self.live_trading = False
                self._log("🛡️ Simulation mode enabled (Live Trading OFF).", "INFO")
                self.broadcast_alert("🛡️ Live trading switched OFF. Bot in Simulation mode.")
                return True, "Simulation mode active."

            # Pre-flight checks before arming Live Trading
            ok, issues = self.preflight_check()
            if not ok:
                msg = "Cannot enable Live Trading: " + "; ".join(issues)
                self._log(f"❌ {msg}", "ERROR")
                return False, msg

            self.live_trading = True
            self._armed_this_session = True
            msg = "🚨 LIVE TRADING ARMED! REAL ORDERS WILL BE SENT TO BROKER."
            self._log(msg, "WARN")
            self.broadcast_alert(msg)
            return True, "Live Trading is now ON."

    def preflight_check(self) -> Tuple[bool, List[str]]:
        """Verifies account type, connection, algo-trading permission, symbols, models."""
        issues = []
        if mt5.terminal_info() is None:
            issues.append("Not connected to MetaTrader 5 terminal")
            return False, issues

        account = mt5.account_info()
        if account is None:
            issues.append("Could not fetch account information")
            return False, issues

        if not account.trade_allowed:
            issues.append("Algo/automated trading is disabled in MT5 terminal settings")

        if self.cfg.get("block_live_on_non_demo", True):
            if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
                issues.append("Safety Guard: Account is a REAL/LIVE account and 'block_live_on_non_demo' is ON")

        if not self.cfg.get("symbols"):
            issues.append("No currency pairs/symbols configured")

        if self._halt_reason():
            issues.append(f"Risk guard tripped: {self._halt_reason()}")

        return (len(issues) == 0), issues

    def update_config(self, key: str, value: Any):
        """Applies config changes live to running engine without restarting."""
        with self.lock:
            old_val = self.cfg.get(key)
            self.cfg[key] = value
            self._log(f"⚙️ Config updated live: {key} = {value} (was {old_val})", "INFO")
            save_settings(self.cfg)

    def change_timeframe(self, new_tf: str) -> int:
        """
        Switches the analysis timeframe live. Drops every model trained on the
        old candle size (so stale models can never trade the new timeframe),
        persists the setting, and retrains all symbols in the background.
        Returns the number of models being retrained (0 if unchanged).
        """
        if new_tf not in TIMEFRAME_MAP:
            raise ValueError(f"Unsupported timeframe: {new_tf}")

        with self.lock:
            old_tf = self.cfg.get("timeframe")
            if new_tf == old_tf:
                return 0
            self.cfg["timeframe"] = new_tf
            save_settings(self.cfg)
            symbols = list(self.contexts.keys())
            for ctx in self.contexts.values():
                ctx.model = None
                ctx.model_metric = None
                ctx.model_timeframe = None
                ctx.prepared_df = None
                ctx.last_candle_time = None
                ctx.candles_since_training = 0
                ctx.status = "Retraining"
            self._log(f"⏱️ Timeframe changed {old_tf} → {new_tf}; retraining {len(symbols)} model(s).", "INFO")

        for sym in symbols:
            threading.Thread(target=self._train_symbol_async, args=(sym,), daemon=True).start()
        return len(symbols)

    def apply_strictness_tier(self, tier: int):
        """
        Applies one of the 5 preset Entry Strictness bundles (see STRICTNESS_TIERS).
        Tier 1 = loosest (most trades, least confirmation), Tier 5 = strictest.
        Persists the choice and updates the running engine live — no restart needed.
        """
        if tier not in STRICTNESS_TIERS:
            raise ValueError(f"Unknown strictness tier: {tier}")
        for key, value in STRICTNESS_TIERS[tier]["settings"].items():
            self.update_config(key, value)
        self.update_config("strictness_tier", tier)
        self._log(f"🎚 Entry strictness set to Tier {tier} — {STRICTNESS_TIERS[tier]['name']}.", "INFO")

    def add_symbol(self, symbol: str):
        """Adds a symbol and initiates background model training."""
        symbol = symbol.upper().strip()
        with self.lock:
            if symbol not in self.cfg.get("symbols", []):
                syms = list(self.cfg.get("symbols", []))
                syms.append(symbol)
                self.cfg["symbols"] = syms
                save_settings(self.cfg)

            if symbol not in self.contexts:
                self.contexts[symbol] = SymbolContext(symbol)

        self._log(f"➕ Symbol added: {symbol}. Training model in background...", "INFO")
        threading.Thread(target=self._train_symbol_async, args=(symbol,), daemon=True).start()

    def remove_symbol(self, symbol: str, close_positions: bool = False):
        """Removes a symbol from active evaluation."""
        symbol = symbol.upper().strip()
        with self.lock:
            syms = [s for s in self.cfg.get("symbols", []) if s != symbol]
            self.cfg["symbols"] = syms
            save_settings(self.cfg)
            if symbol in self.contexts:
                del self.contexts[symbol]

        if close_positions:
            self.close_symbol(symbol)
        self._log(f"➖ Symbol removed: {symbol}.", "INFO")

    def close_all(self) -> str:
        """Emergency close for all open bot positions (MT5 and Deriv)."""
        positions = mt5.positions_get()
        bot_pos = [p for p in (positions or []) if p.magic == self.cfg["magic_number"]]

        closed = 0
        for p in bot_pos:
            if self._close_position(p.symbol, p):
                closed += 1

        # Also cash out any open Deriv contracts
        if hasattr(self, "deriv_engine"):
            for d_pos in self.deriv_engine.get_open_positions():
                cid = d_pos.get("contract_id")
                if cid and self.deriv_engine.cashout_contract(cid, reason="Emergency Close All"):
                    closed += 1

        total_count = len(bot_pos) + (len(self.deriv_engine.get_open_positions()) if hasattr(self, "deriv_engine") else 0)
        msg = f"Closed {closed}/{max(total_count, closed)} bot positions."
        self._log(f"🛑 Emergency Close-All: {msg}", "WARN")
        self.broadcast_alert(f"🛑 Emergency Close-All: {msg}")
        return msg

    def close_symbol(self, symbol: str) -> str:
        symbol = symbol.upper().strip()
        positions = mt5.positions_get(symbol=symbol)
        bot_pos = [p for p in (positions or []) if p.magic == self.cfg["magic_number"]]
        closed = 0
        for p in bot_pos:
            if self._close_position(symbol, p):
                closed += 1

        if hasattr(self, "deriv_engine"):
            for d_pos in self.deriv_engine.get_open_positions():
                if d_pos.get("symbol") == symbol:
                    cid = d_pos.get("contract_id")
                    if cid and self.deriv_engine.cashout_contract(cid, reason=f"Close Symbol {symbol}"):
                        closed += 1

        msg = f"Closed {closed} positions for {symbol}."
        self._log(f"🛑 Close Symbol [{symbol}]: {msg}", "INFO")
        return msg

    def close_position_by_ticket(self, ticket: int) -> bool:
        # Check Deriv accumulator contracts first
        if hasattr(self, "deriv_engine") and ticket in self.deriv_engine.active_positions:
            return self.deriv_engine.cashout_contract(ticket, reason="User Manual Close")

        positions = mt5.positions_get()
        target = next((p for p in (positions or []) if p.ticket == ticket), None)
        if target:
            return self._close_position(target.symbol, target)
        return False

    # --------------------------------------------------------
    # Market Data & Feature Pipeline
    # --------------------------------------------------------

    def _get_data(self, symbol: str, tf_name: Optional[str] = None) -> Optional[pd.DataFrame]:
        timeframe = TIMEFRAME_MAP.get(tf_name or self.cfg["timeframe"], mt5.TIMEFRAME_M15)
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, self.cfg["bars"])
        if rates is None or len(rates) < 100:
            return None
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        bars = df.iloc[:-1].reset_index(drop=True)
        tf_name = str(tf_name or self.cfg["timeframe"]).upper()
        dict_bars = bars.to_dict("records")
        cached = self.bar_cache.update(symbol, tf_name, dict_bars)
        if len(cached) >= 100:
            return pd.DataFrame(cached)
        return bars

    def _htf_history_count(
        self,
        base_tf: Optional[str] = None,
        htf_tf: Optional[str] = None,
        base_bars: Optional[int] = None,
    ) -> int:
        """Size HTF bar fetch to span the full base training window plus indicator warm-up."""
        base_tf = str(base_tf or self.cfg.get("timeframe", "M15")).upper()
        htf_tf = str(htf_tf or self.cfg.get("mtf_confirmation_timeframe", "H1")).upper()
        base_bars = max(1, int(base_bars if base_bars is not None else self.cfg.get("bars", 10000)))
        base_mins = TIMEFRAME_MINUTES.get(base_tf, 15)
        htf_mins = TIMEFRAME_MINUTES.get(htf_tf, 60)
        warmup = max(int(self.cfg.get("mtf_ema_slow", 200)) + 50, 250)
        covered_htf = math.ceil(base_bars * base_mins / max(1, htf_mins))
        return max(covered_htf + warmup, warmup)

    def _get_higher_timeframe_data(self, symbol: str) -> Optional[pd.DataFrame]:
        htf_name = self.cfg.get("mtf_confirmation_timeframe", "H1")
        htf = TIMEFRAME_MAP.get(htf_name)
        if htf is None:
            return None
        count = self._htf_history_count(self.cfg.get("timeframe", "M15"), htf_name)
        rates = mt5.copy_rates_from_pos(symbol, htf, 1, count)  # completed HTF candles only
        if rates is None or len(rates) < 50:
            return None
        out = pd.DataFrame(rates)
        out["time"] = pd.to_datetime(out["time"], unit="s")
        return out.reset_index(drop=True)

    def _create_features(self, df: pd.DataFrame, symbol: Optional[str] = None) -> pd.DataFrame:
        htf_df = self._get_higher_timeframe_data(symbol) if symbol else None
        return create_features(
            df, htf_df, self.cfg.get("timeframe", "M15"),
            ema_fast=int(self.cfg.get("regime_ema_fast", 21)),
            ema_slow=int(self.cfg.get("regime_ema_slow", 89)),
            breakout_lookback=int(self.cfg.get("breakout_lookback", 20)),
            htf_timeframe=self.cfg.get("mtf_confirmation_timeframe", "H1"),
        )

    def _create_target(self, df: pd.DataFrame, symbol: str = "EURUSD") -> pd.DataFrame:
        df = df.copy()
        df["target"] = create_target(
            df, self.cfg["horizon"], self.cfg.get("label_atr_multiplier", 0.5),
            self.cfg.get("spread_cost_pips_estimate", 1.5), symbol,
            self.cfg.get("pip_size"), None,
        )
        return df

    def _prepare_dataset(self, df: pd.DataFrame, symbol: str = "EURUSD"):
        df = self._create_features(df, symbol)
        df = self._create_target(df, symbol)
        df = df.dropna()
        names = feature_names(self.cfg.get("timeframe", "M15"))
        return df, df[names], df["target"]

    # --------------------------------------------------------
    # Model Training & Promotion
    # --------------------------------------------------------

    def _train_symbol_async(self, symbol: str):
        ctx = self.contexts.get(symbol)
        if not ctx or ctx.is_training:
            return
        ctx.is_training = True
        ctx.status = "Training"
        tf_name = self.cfg["timeframe"]   # pin: training must use one consistent candle size
        self._emit("model_progress", symbol=symbol, status="Training", progress=0.2)

        try:
            df = self._get_data(symbol, tf_name)
            if df is None:
                ctx.status = "No Data"
                self._emit("model_progress", symbol=symbol, status="No Data", progress=0.0)
                return

            prepared_df, X, y = self._prepare_dataset(df, symbol)
            ctx.prepared_df = prepared_df
            requested_rows = int(self.cfg.get("bars", len(df)))
            self._log(
                f"📊 [{symbol}] Training dataset ({tf_name}): requested={requested_rows} bars, "
                f"fetched={len(df)}, usable={len(X)} rows after warm-up/merge.",
                "INFO",
            )

            split = int(len(X) * 0.8)
            X_train, X_test = X.iloc[:split], X.iloc[split:]
            y_train, y_test = y.iloc[:split], y.iloc[split:]

            model_rf = RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=10,
                random_state=42, class_weight="balanced"
            )
            model_rf.fit(X_train, y_train)

            model_sec = None
            if self.cfg.get("enable_ensemble", True):
                try:
                    if HAS_XGBOOST:
                        model_sec = xgb.XGBClassifier(
                            n_estimators=100, max_depth=6, learning_rate=0.05,
                            random_state=42, eval_metric="mlogloss"
                        )
                    else:
                        model_sec = HistGradientBoostingClassifier(max_iter=100, max_depth=8, random_state=42)
                    model_sec.fit(X_train, y_train)
                except Exception:
                    model_sec = None

            ensemble = EnsembleModel(model_rf, model_sec, use_ensemble=self.cfg.get("enable_ensemble", True))
            predictions = ensemble.predict(X_test)
            metric = f1_score(y_test, predictions, average="macro", zero_division=0)

            # Timeframe changed while we were training -> this model is for the wrong candle size
            if tf_name != self.cfg["timeframe"]:
                self._log(f"↩️ [{symbol}] Discarded {tf_name} model (timeframe changed mid-training).", "INFO")
                return

            # Promotion evaluation
            if ctx.model is None or metric >= (ctx.model_metric or 0) * self.cfg["model_promotion_tolerance"]:
                ctx.model = ensemble
                ctx.model_metric = metric
                ctx.model_timeframe = tf_name
                ctx.status = "Model Ready"
                self._save_model_versioned(symbol, ensemble, metric, tf_name)
                if metric < 0.40:
                    self._log(f"✅ [{symbol}] Model promoted (macro-F1: {metric:.3f}). Note: with 3 classes, "
                              f"random guessing scores about 0.33, so this model shows little edge over chance.", "WARN")
                else:
                    self._log(f"✅ [{symbol}] Model promoted (macro-F1: {metric:.3f})", "INFO")
            else:
                ctx.status = "Model Ready"
                self._log(f"⚠️ [{symbol}] New model rejected ({metric:.3f} < threshold). Kept existing.", "WARN")

            self._emit("model_progress", symbol=symbol, status="Model Ready", progress=1.0, metric=ctx.model_metric)
        except Exception as e:
            ctx.status = f"Error: {e}"
            self._log(f"❌ [{symbol}] Training error: {e}", "ERROR")
        finally:
            ctx.is_training = False
            # If the timeframe changed while this job was running, train again on the new one
            if tf_name != self.cfg["timeframe"] and symbol in self.contexts:
                threading.Thread(target=self._train_symbol_async, args=(symbol,), daemon=True).start()

    def _save_model_versioned(self, symbol: str, model: Any, metric: float, tf_name: str = ""):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tf_part = f"_{tf_name}" if tf_name else ""
        archive_file = os.path.join(MODELS_ARCHIVE_DIR, f"model_{symbol}{tf_part}_{ts}_f1_{metric:.3f}.pkl")
        runtime_file = os.path.join(APP_DIR, f"mt5_ai_model_{symbol}.pkl")
        joblib.dump(model, archive_file)
        joblib.dump(model, runtime_file)

    # --------------------------------------------------------
    # Filters & Risk Guards
    # --------------------------------------------------------

    def _within_session(self) -> bool:
        start = self.cfg["trading_session_start_hour"]
        end = self.cfg["trading_session_end_hour"]
        if start == 0 and end == 24:
            return True
        h = datetime.now().hour
        return (start <= h < end) if start <= end else (h >= start or h < end)

    def _in_news_blackout(self, symbol: str) -> bool:
        now = datetime.now()
        for window in self.cfg.get("news_blackout_windows", []):
            try:
                s, e = datetime.fromisoformat(window[0]), datetime.fromisoformat(window[1])
                if s <= now <= e:
                    return True
            except Exception:
                continue

        if self.cfg.get("auto_news_blackout", True):
            now_ts = time.time()
            if now_ts - self._calendar_cache["timestamp"] > 7200:
                try:
                    if HAS_REQUESTS:
                        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
                        res = requests.get(url, timeout=5)
                        if res.status_code == 200:
                            self._calendar_cache["events"] = res.json()
                            self._calendar_cache["timestamp"] = now_ts
                except Exception:
                    pass

            currencies = {symbol[:3], symbol[3:6]} if len(symbol) >= 6 else {symbol}
            pre = self.cfg.get("news_blackout_pre_mins", 15)
            post = self.cfg.get("news_blackout_post_mins", 15)

            for ev in self._calendar_cache.get("events", []):
                if ev.get("impact") == "High" and (ev.get("country") in currencies or ev.get("country") == "USD"):
                    try:
                        ev_dt = datetime.fromisoformat(ev.get("date", "").replace("Z", "+00:00"))
                        diff_m = (now.astimezone() - ev_dt).total_seconds() / 60.0
                        if -pre <= diff_m <= post:
                            return True
                    except Exception:
                        continue
        return False

    def _check_correlation(self, symbol: str, signal: str) -> bool:
        if not self.cfg.get("enable_correlation_guard", True):
            return True
        positions = mt5.positions_get()
        bot_pos = [p for p in (positions or []) if p.magic == self.cfg["magic_number"] and p.symbol != symbol]
        if not bot_pos:
            return True

        threshold = self.cfg.get("max_correlation_threshold", 0.8)
        tf = TIMEFRAME_MAP.get(self.cfg["timeframe"], mt5.TIMEFRAME_M15)
        rates_curr = mt5.copy_rates_from_pos(symbol, tf, 0, 50)
        if rates_curr is None or len(rates_curr) < 25:
            return True
        df_curr = pd.DataFrame(rates_curr)["close"].pct_change().dropna()

        for p in bot_pos:
            rates_other = mt5.copy_rates_from_pos(p.symbol, tf, 0, 50)
            if rates_other is None or len(rates_other) < 25:
                continue
            df_other = pd.DataFrame(rates_other)["close"].pct_change().dropna()
            min_l = min(len(df_curr), len(df_other))
            corr = np.corrcoef(df_curr.iloc[-min_l:], df_other.iloc[-min_l:])[0, 1]
            other_dir = "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL"

            if corr > threshold and signal == other_dir:
                return False
            if corr < -threshold and signal != other_dir:
                return False
        return True

    def _check_loss_cooldown(self, symbol: str) -> bool:
        cd_candles = self.cfg.get("loss_cooldown_candles", 3)
        if cd_candles <= 0:
            return False
        last_loss = self.state.get("loss_cooldown", {}).get(symbol)
        if not last_loss:
            return False
        try:
            loss_dt = datetime.fromisoformat(last_loss)
            tf = TIMEFRAME_MAP.get(self.cfg["timeframe"], mt5.TIMEFRAME_M15)
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, cd_candles + 2)
            if rates is not None:
                elapsed = sum(1 for r in rates if datetime.fromtimestamp(r["time"]) > loss_dt)
                return elapsed < cd_candles
        except Exception:
            pass
        return False

    def _check_daily_loss(self):
        today = str(datetime.now().date())
        account = mt5.account_info()
        if not account:
            return

        peak = self.state.get("peak_equity")
        if peak is None or account.equity > peak:
            self.state["peak_equity"] = account.equity
            self._save_state()

        if self.state.get("day") != today:
            self.state["day"] = today
            self.state["start_equity"] = account.equity
            self.state["halted"] = False
            self.state["trades_today"] = 0
            self.state["streak_needs_baseline"] = True
            self._save_state()
            self._log(f"📅 New trading day initialized. Base equity: ${account.equity:,.2f}", "INFO")
        else:
            base = self.state.get("start_equity")
            if base and base > 0:
                dd = (base - account.equity) / base
                if dd >= self.cfg["max_daily_loss_pct"] and not self.state.get("halted"):
                    self.state["halted"] = True
                    self._save_state()
                    msg = f"🛑 Daily loss limit reached ({dd*100:.2f}% >= {self.cfg['max_daily_loss_pct']*100:.1f}%). New trades halted!"
                    self._log(msg, "ERROR")
                    self.broadcast_alert(msg)
                    # Auto shut-off live trading
                    if self.live_trading:
                        self.set_live(False)
                        self._emit("auto_off", reason="Daily loss limit exceeded")

        self._check_weekly_loss(account)
        self._check_kill_switch(account)
        self._sync_closed_trades()

    def _halt_reason(self) -> str:
        """Which latched guard is blocking entries, or "" if none."""
        if self.state.get("kill_switch"):
            return f"kill switch: {self.state['kill_switch']}"
        if self.state.get("week_halted"):
            return "weekly loss limit reached"
        if self.state.get("halted"):
            return "daily loss limit reached"
        return ""

    def _disarm(self, reason: str):
        self._log(f"🛑 {reason}. New trades halted!", "ERROR")
        self.broadcast_alert(f"🛑 {reason}. New trades halted!")
        if self.live_trading:
            self.set_live(False)
            self._emit("auto_off", reason=reason)

    def _check_weekly_loss(self, account):
        week = "{}-W{:02d}".format(*datetime.now().isocalendar()[:2])
        if self.state.get("week") != week:
            self.state.update(week=week, week_start_equity=account.equity, week_halted=False)
            self._save_state()
            return
        limit = float(self.cfg.get("max_weekly_loss_pct", 0) or 0)
        if (limit > 0 and not self.state.get("week_halted")
                and loss_limit_reached(float(self.state.get("week_start_equity") or 0),
                                       account.equity, limit)):
            self.state["week_halted"] = True
            self._save_state()
            self._disarm(f"Weekly loss limit of {limit*100:.1f}% reached")

    def _check_kill_switch(self, account):
        if not self.state.get("kill_switch"):
            peak = float(self.state.get("peak_equity") or account.equity)
            drawdown = max(0.0, (peak - account.equity) / peak) if peak > 0 else 0.0
            # Judge the error rate only once there are 10 entry attempts to go on.
            recent = self._order_outcomes[-10:]
            error_rate = sum(recent) / len(recent) if len(recent) >= 10 else 0.0
            dd_limit = float(self.cfg.get("kill_switch_drawdown_pct", 0) or 0) or float("inf")
            err_limit = float(self.cfg.get("kill_switch_error_rate", 0) or 0) or float("inf")
            if not kill_switch_reached(drawdown, error_rate, dd_limit, err_limit):
                return
            cause = (f"drawdown {drawdown*100:.1f}% from peak" if drawdown >= dd_limit
                     else f"{error_rate*100:.0f}% of recent orders failed")
            self.state["kill_switch"] = cause
            self._save_state()
            self._disarm(f"Kill switch tripped: {cause}")

        # Flatten, and retry at most once a minute while positions remain open.
        if not self._armed_this_session or time.time() - self._last_flatten_attempt < 60:
            return
        if any(p.magic == self.cfg["magic_number"] for p in (mt5.positions_get() or [])):
            self._last_flatten_attempt = time.time()
            self.close_all()

    def _sync_closed_trades(self):
        """Add newly closed bot positions (including SL/TP hits) to today's loss streak."""
        try:
            now = datetime.now()
            deals = mt5.history_deals_get(now - timedelta(days=14), now + timedelta(days=2))
            open_ids = {getattr(p, "ticket", None) for p in (mt5.positions_get() or [])}
        except Exception as exc:
            self._log(f"⚠️ Could not read deal history: {exc}", "WARN")
            return
        if deals is None:
            return

        ours = {d.position_id for d in deals
                if d.entry == 0 and d.magic == self.cfg["magic_number"]}
        closed = {}   # position id -> [net profit, last closing time]
        for d in deals:
            if d.position_id not in ours or d.position_id in open_ids:
                continue
            total = closed.setdefault(d.position_id, [0.0, 0])
            total[0] += (d.profit + d.swap + d.commission + getattr(d, "fee", 0.0))
            if d.entry != 0:
                total[1] = max(total[1], d.time)

        counted = self.state.setdefault("counted_positions", [])
        new = sorted((t, pid, net) for pid, (net, t) in closed.items() if t and pid not in counted)
        baseline = self.state.get("streak_needs_baseline", False)
        if not new and not baseline:
            return
        counted.extend(pid for _, pid, _ in new)
        del counted[:-1000]
        if baseline:   # trades closed before today do not count towards today's streak
            self.state["consecutive_losses"] = []
            self.state["streak_needs_baseline"] = False
        else:
            streak = self.state.setdefault("consecutive_losses", [])
            streak.extend(net < 0 for _, _, net in new)
            del streak[:-100]
        self._save_state()

    def _open_risk(self) -> Tuple[float, Dict[str, float]]:
        """Stop-loss risk of open bot positions as a fraction of balance: (total, per currency)."""
        account = mt5.account_info()
        balance = float(getattr(account, "balance", 0) or 0)
        total, exposure = 0.0, {}
        if balance <= 0:
            return total, exposure
        for p in (mt5.positions_get() or []):
            if getattr(p, "magic", None) != self.cfg["magic_number"] or not getattr(p, "sl", 0.0):
                continue
            info = mt5.symbol_info(p.symbol)
            if not info or getattr(info, "trade_tick_size", 0.0) <= 0:
                continue
            risk = (abs(p.price_open - p.sl) / info.trade_tick_size
                    * info.trade_tick_value * p.volume) / balance
            total += risk
            for currency in self._currencies(p.symbol):
                exposure[currency] = exposure.get(currency, 0.0) + risk
        return total, exposure

    @staticmethod
    def _currencies(symbol: str) -> tuple:
        pair = str(symbol)[:6]
        return (pair[:3], pair[3:]) if len(pair) == 6 and pair.isalpha() else ()

    def _apply_portfolio_limits(self, symbol: str, lots: float, price: float, sl_dist: float,
                                is_buy: bool, info: Any, account: Any) -> Tuple[float, str]:
        """Enforce leverage, stop-out distance and currency exposure on a sized entry.

        Returns (lots, ""), possibly with lots reduced, or (0.0, reason) to reject.
        """
        tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0)
        tick_value = float(getattr(info, "trade_tick_value", 0.0) or 0.0)
        equity = float(getattr(account, "equity", 0.0) or 0.0)
        max_leverage = float(self.cfg.get("max_leverage", 0) or 0)

        if max_leverage > 0 and equity > 0 and tick_size > 0 and tick_value > 0:
            used = 0.0
            for p in (mt5.positions_get() or []):
                p_info = mt5.symbol_info(p.symbol)
                if p_info and getattr(p_info, "trade_tick_size", 0.0) > 0:
                    p_price = getattr(p, "price_current", 0.0) or p.price_open
                    used += p.volume * p_price / p_info.trade_tick_size * p_info.trade_tick_value
            per_lot = price / tick_size * tick_value   # notional in account currency
            if leverage_limit_reached(used + lots * per_lot, equity, max_leverage):
                step = float(getattr(info, "volume_step", 0.01) or 0.01)
                room = max(0.0, max_leverage * equity - used)
                lots = round(float(np.floor(room / per_lot / step)) * step, 8)
                if lots < float(getattr(info, "volume_min", 0.01) or 0.01):
                    return 0.0, f"max leverage {max_leverage:g}x leaves no room for the minimum lot"
                self._log(f"⚖️ [{symbol}] lots cut to {lots} to stay within {max_leverage:g}x leverage", "WARN")

        level = float(self.cfg.get("stop_out_level", 0) or 0)
        if level > 0 and equity > 0:
            need = mt5.order_calc_margin(
                mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL, symbol, lots, price
            ) if hasattr(mt5, "order_calc_margin") else None
            used_margin = float(getattr(account, "margin", 0.0) or 0.0) + float(need or 0.0)
            if not stop_out_distance_ok(equity, used_margin, level):
                return 0.0, f"margin use would leave less than {level*100:.0f}% of equity free"

        limit = float(self.cfg.get("max_currency_exposure_pct", 0) or 0)
        balance = float(getattr(account, "balance", 0.0) or 0.0)
        if limit > 0 and balance > 0 and tick_size > 0:
            new_risk = sl_dist / tick_size * tick_value * lots / balance
            _, exposure = self._open_risk()
            after = {c: exposure.get(c, 0.0) + new_risk for c in self._currencies(symbol)}
            if currency_exposure_limit_reached(after, limit):
                return 0.0, f"currency exposure would reach the {limit*100:.1f}% limit"
        return lots, ""

    def _record_entry(self, failed: bool):
        self._order_outcomes.append(failed)
        del self._order_outcomes[:-10]
        if not failed:
            self.state["trades_today"] = int(self.state.get("trades_today", 0) or 0) + 1
            self._save_state()

    # --------------------------------------------------------
    # Position Sizing & Trailing SL / Partial TP
    # --------------------------------------------------------

    def _drawdown_risk_multiplier(self, equity: float) -> float:
        if not self.cfg.get("enable_drawdown_sizing", True):
            return 1.0
        peak = float(self.state.get("peak_equity") or equity)
        if equity > peak:
            peak = equity
            self.state["peak_equity"] = equity
            self._save_state()
        drawdown = max(0.0, (peak - equity) / peak) if peak > 0 else 0.0
        multiplier = 1.0
        for threshold, step_multiplier in sorted(
            self.cfg.get("drawdown_risk_steps", []), key=lambda item: item[0]
        ):
            if drawdown >= float(threshold):
                multiplier = min(multiplier, float(step_multiplier))
        return max(float(self.cfg.get("drawdown_risk_floor", 0.25)), multiplier)

    def _calc_lots(self, balance: float, sl_dist: float, info: Any, confidence: float) -> float:
        if info.trade_tick_size <= 0 or info.trade_tick_value <= 0 or sl_dist <= 0:
            return info.volume_min
        instrument = InstrumentInfo(
            name=getattr(info, "name", ""),
            point=float(getattr(info, "point", 0.0) or 0.0),
            digits=int(getattr(info, "digits", 0) or 0),
            tick_size=float(info.trade_tick_size),
            tick_value=float(info.trade_tick_value),
            contract_size=float(getattr(info, "trade_contract_size", 0.0) or 0.0),
            volume_min=float(getattr(info, "volume_min", 0.01) or 0.01),
            volume_max=float(getattr(info, "volume_max", 100.0) or 100.0),
            volume_step=float(getattr(info, "volume_step", 0.01) or 0.01),
            stops_level=int(getattr(info, "trade_stops_level", 0) or 0),
            freeze_level=int(getattr(info, "trade_freeze_level", 0) or 0),
        )
        risk_fraction = (
            float(self.cfg["risk_per_trade"])
            * self._drawdown_risk_multiplier(balance)
        )
        lots = calculate_position_size(balance, risk_fraction, sl_dist, instrument)
        if self.cfg.get("enable_confidence_sizing", True):
            min_c = self.cfg.get("min_confidence", 0.55)
            c_factor = 0.6 + 0.6 * ((max(min_c, min(1.0, confidence)) - min_c) / max(0.01, 1.0 - min_c))
            lots *= c_factor

        step = info.volume_step
        lots = np.floor(lots / step) * step
        return round(max(info.volume_min, min(info.volume_max, lots)), 2)

    def _cap_lots_to_margin(self, symbol: str, is_buy: bool, lots: float, price: float,
                            info: Any, account: Any):
        """Ask MT5 what margin the order needs and shrink the lot size to fit the margin budget.

        Returns (lots, note). lots == 0 means even the minimum lot does not fit.
        """
        pct = float(self.cfg.get("max_margin_use_pct", 0.25) or 0)
        free = float(getattr(account, "margin_free", 0) or 0)
        if pct <= 0 or free <= 0:
            return lots, ""
        try:
            need = mt5.order_calc_margin(
                mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL, symbol, lots, price)
        except Exception:
            need = None
        if not need or need <= 0:
            return lots, ""
        budget = free * pct
        if need <= budget:
            return lots, ""
        per_lot = need / lots
        step = float(getattr(info, "volume_step", 0.01) or 0.01)
        capped = round(np.floor((budget / per_lot) / step) * step, 2)
        if capped < float(getattr(info, "volume_min", 0.01) or 0.01):
            return 0.0, (f"even the minimum lot needs more margin than the {pct:.0%} budget "
                         f"({budget:,.0f} of {free:,.0f} free)")
        return capped, (f"lots cut {lots} → {capped} to stay within {pct:.0%} of free margin "
                        f"(needed {need:,.0f}, budget {budget:,.0f}); actual risk is below the "
                        f"configured risk because the stop is very tight")

    def _manage_open_positions(self):
        """Executes Trailing Stop-Loss and Partial TP (Scale-Out)."""
        positions = mt5.positions_get()
        if not positions:
            return

        bot_pos = [p for p in positions if p.magic == self.cfg["magic_number"]]
        scaled_tickets = self.state.setdefault("partially_closed_tickets", [])

        for p in bot_pos:
            symbol = p.symbol
            info = mt5.symbol_info(symbol)
            tick = mt5.symbol_info_tick(symbol)
            if not info or not tick:
                continue

            rates = mt5.copy_rates_from_pos(symbol, TIMEFRAME_MAP.get(self.cfg["timeframe"], mt5.TIMEFRAME_M15), 0, 20)
            atr_val = (self.cfg["fallback_sl_pips"] * info.point * 10)
            if rates is not None and len(rates) >= 15:
                df = pd.DataFrame(rates)
                tr = pd.concat([df["high"] - df["low"], abs(df["high"] - df["close"].shift())], axis=1).max(axis=1)
                atr_val = tr.rolling(14).mean().iloc[-1]

            is_buy = p.type == mt5.ORDER_TYPE_BUY
            profit_dist = (tick.bid - p.price_open) if is_buy else (p.price_open - tick.ask)

            # 1. Partial TP Scale-Out
            if self.cfg.get("enable_partial_close", True) and p.ticket not in scaled_tickets:
                trigger = atr_val * self.cfg.get("partial_close_atr", 1.5)
                if profit_dist >= trigger:
                    vol = p.volume * self.cfg.get("partial_close_ratio", 0.5)
                    step = info.volume_step
                    vol = max(info.volume_min, np.floor(vol / step) * step)
                    if vol < p.volume:
                        req = {
                            "action": mt5.TRADE_ACTION_DEAL,
                            "symbol": symbol,
                            "volume": round(vol, 2),
                            "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
                            "position": p.ticket,
                            "price": tick.bid if is_buy else tick.ask,
                            "deviation": self.cfg["order_deviation"],
                            "magic": self.cfg["magic_number"],
                            "comment": "AI_SCALE_OUT",
                        }
                        res = self._send_order_with_retry(req, symbol)
                        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                            scaled_tickets.append(p.ticket)
                            self._save_state()
                            self._log(f"🎯 [{symbol}] Scaled out {vol:.2f} lots from #{p.ticket}", "INFO")

            # 2. Trailing Stop Loss
            if self.cfg.get("enable_trailing_sl", True):
                act_dist = atr_val * self.cfg.get("trailing_sl_activation_atr", 1.0)
                trail_dist = atr_val * self.cfg.get("trailing_sl_distance_atr", 1.0)
                min_stop = max(info.trade_stops_level or 10, 10) * info.point

                if is_buy and profit_dist >= act_dist:
                    proposed_sl = round(tick.bid - trail_dist, info.digits)
                    if proposed_sl > p.price_open and (p.sl == 0 or proposed_sl > p.sl + (info.point * 5)) and (tick.bid - proposed_sl >= min_stop):
                        req = {"action": mt5.TRADE_ACTION_SLTP, "symbol": symbol, "position": p.ticket, "sl": proposed_sl, "tp": p.tp}
                        res = mt5.order_send(req)
                        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                            self._log(f"📈 [{symbol}] Trailed SL for #{p.ticket} to {proposed_sl:.5f}", "INFO")

                elif not is_buy and profit_dist >= act_dist:
                    proposed_sl = round(tick.ask + trail_dist, info.digits)
                    if proposed_sl < p.price_open and (p.sl == 0 or proposed_sl < p.sl - (info.point * 5)) and (proposed_sl - tick.ask >= min_stop):
                        req = {"action": mt5.TRADE_ACTION_SLTP, "symbol": symbol, "position": p.ticket, "sl": proposed_sl, "tp": p.tp}
                        res = mt5.order_send(req)
                        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                            self._log(f"📉 [{symbol}] Trailed SL for #{p.ticket} to {proposed_sl:.5f}", "INFO")

    def _filling_candidates(self, symbol: str) -> list:
        """Filling modes to try, best first, based on what the broker allows for this symbol.

        MT5's Python API defaults to ORDER_FILLING_FOK when type_filling is omitted, and many
        brokers reject that with retcode 10030 (Unsupported filling mode).
        """
        info = mt5.symbol_info(symbol)
        flags = int(getattr(info, "filling_mode", 0) or 0) if info else 0
        modes = []
        if flags & 2:  # SYMBOL_FILLING_IOC
            modes.append(mt5.ORDER_FILLING_IOC)
        if flags & 1:  # SYMBOL_FILLING_FOK
            modes.append(mt5.ORDER_FILLING_FOK)
        for m in (mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_RETURN):
            if m not in modes:
                modes.append(m)
        return modes

    # ------------------------------------------------------------------
    # Order sending with automatic, bounded adjustment
    # ------------------------------------------------------------------
    # The bot only adjusts things in the direction that cannot add risk:
    #   * price is refreshed from the live tick (SL/TP move with it, same distances)
    #   * slippage tolerance (deviation) grows up to a cap tied to the stop distance
    #   * a too-close stop is widened to the broker minimum AND the lot size is cut in
    #     proportion, so the money at risk stays the same
    #   * oversized volume is halved on "no money" / snapped to the broker's step
    # It never chases a price that has run away from the signal price.

    _PRICE_RETRY_CODES = RETRYABLE_RETCODES | {getattr(mt5, "TRADE_RETCODE_INVALID_PRICE", 10015)}
    _DEVIATION_CODES = {getattr(mt5, "TRADE_RETCODE_REQUOTE", 10004),
                        getattr(mt5, "TRADE_RETCODE_PRICE_CHANGED", 10020)}

    @staticmethod
    def _is_entry_request(request: dict) -> bool:
        return request.get("action") == mt5.TRADE_ACTION_DEAL and not request.get("position")

    def _refresh_request_price(self, request: dict, symbol: str, code, orig_price: float, sl_dist0: float) -> bool:
        """Re-quote the request at the live price. Returns False if the price ran away (do not chase)."""
        tick = mt5.symbol_info_tick(symbol)
        if not tick:
            return True      # no fresh tick: retry with the same price, as before
        is_buy = request["type"] == mt5.ORDER_TYPE_BUY
        new_price = tick.ask if is_buy else tick.bid
        old_price = request["price"]

        if self.cfg.get("auto_adjust_orders", True) and sl_dist0 > 0 and orig_price:
            adverse = (new_price - orig_price) if is_buy else (orig_price - new_price)
            limit = float(self.cfg.get("order_max_chase_frac_of_sl", 0.25)) * sl_dist0
            if adverse > limit:
                self._log(f"[{symbol}] Price moved {adverse:.5f} against the signal (limit {limit:.5f}); "
                          f"not chasing it.", "WARN")
                return False

        info = mt5.symbol_info(symbol)
        digits = int(getattr(info, "digits", 5) or 5)
        delta = new_price - old_price
        request["price"] = round(new_price, digits)
        if self._is_entry_request(request) and self.cfg.get("auto_adjust_orders", True):
            for key in ("sl", "tp"):
                if request.get(key):
                    request[key] = round(request[key] + delta, digits)   # keep the same distances

        if self.cfg.get("auto_adjust_orders", True) and code in self._DEVIATION_CODES and info:
            point = float(getattr(info, "point", 0) or 0)
            cur = int(request.get("deviation", self.cfg.get("order_deviation", 20)))
            cap = int(self.cfg.get("order_max_deviation", 50))
            if request.get("sl") and point > 0:
                cap = min(cap, int(0.25 * abs(request["price"] - request["sl"]) / point))
            new_dev = max(cur, min(cap, cur * 2))
            if new_dev > cur:
                request["deviation"] = new_dev
                self._log(f"[{symbol}] Requote: price refreshed to {request['price']}, "
                          f"slippage tolerance {cur} → {new_dev} points.", "WARN")
        return True

    def _widen_request_stops(self, request: dict, symbol: str) -> bool:
        """Invalid stops (10016): move SL/TP out to the broker minimum and cut lots to keep the same risk."""
        info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if not info or not tick:
            return False
        point = float(info.point)
        digits = int(info.digits)
        min_dist = max(getattr(info, "trade_stops_level", 0) or 0, 0) * point
        spread = max(tick.ask - tick.bid, 0.0)
        is_buy = request["type"] == mt5.ORDER_TYPE_BUY
        price = tick.ask if is_buy else tick.bid
        req_sl = min_dist + spread + 2 * point     # SL is measured from the opposite side of the spread
        req_tp = min_dist + 2 * point

        old_sl_dist = abs(request["price"] - request["sl"]) if request.get("sl") else 0.0
        sl_dist = max(old_sl_dist, req_sl) if request.get("sl") else 0.0
        tp_dist = max(abs(request["tp"] - request["price"]), req_tp) if request.get("tp") else 0.0
        if request.get("sl") and sl_dist <= old_sl_dist + point * 0.5 and \
                (not request.get("tp") or tp_dist <= abs(request["tp"] - request["price"]) + point * 0.5):
            return False                              # stops already far enough: widening cannot help

        request["price"] = round(price, digits)
        if request.get("sl"):
            request["sl"] = round(price - sl_dist if is_buy else price + sl_dist, digits)
        if request.get("tp"):
            request["tp"] = round(price + tp_dist if is_buy else price - tp_dist, digits)

        if old_sl_dist > 0 and sl_dist > old_sl_dist:
            step = float(getattr(info, "volume_step", 0.01) or 0.01)
            vol = np.floor(request["volume"] * (old_sl_dist / sl_dist) / step) * step
            if vol < float(getattr(info, "volume_min", 0.01) or 0.01):
                self._log(f"[{symbol}] Stop must be {sl_dist:.5f} away but that would need less than the "
                          f"minimum lot to keep your risk; skipping the trade.", "WARN")
                return False
            request["volume"] = round(float(vol), 2)
        self._log(f"[{symbol}] Stops were too close for the broker: SL/TP moved out to the minimum distance, "
                  f"lots set to {request['volume']} so the money at risk stays the same.", "WARN")
        return True

    def _shrink_request_volume(self, request: dict, symbol: str, factor: float = 0.5) -> bool:
        info = mt5.symbol_info(symbol)
        if not info:
            return False
        step = float(getattr(info, "volume_step", 0.01) or 0.01)
        vmin = float(getattr(info, "volume_min", 0.01) or 0.01)
        new_vol = np.floor(request["volume"] * factor / step) * step
        if new_vol < vmin:
            if request["volume"] > vmin:
                new_vol = vmin
            else:
                return False
        self._log(f"[{symbol}] Not enough margin: lots {request['volume']} → {round(float(new_vol), 2)}.", "WARN")
        request["volume"] = round(float(new_vol), 2)
        return True

    def _snap_request_volume(self, request: dict, symbol: str) -> bool:
        info = mt5.symbol_info(symbol)
        if not info:
            return False
        step = float(getattr(info, "volume_step", 0.01) or 0.01)
        vmin = float(getattr(info, "volume_min", 0.01) or 0.01)
        vmax = float(getattr(info, "volume_max", 100.0) or 100.0)
        snapped = round(float(min(vmax, max(vmin, np.floor(request["volume"] / step) * step))), 2)
        if snapped == request["volume"]:
            return False
        self._log(f"[{symbol}] Invalid volume {request['volume']} adjusted to {snapped}.", "WARN")
        request["volume"] = snapped
        return True

    def _send_order_with_retry(self, request: dict, symbol: str):
        is_deal = request.get("action") == mt5.TRADE_ACTION_DEAL
        fills = self._filling_candidates(symbol) if (is_deal and "type_filling" not in request) else []
        fill_idx = 0
        if fills:
            request["type_filling"] = fills[0]
        invalid_fill = getattr(mt5, "TRADE_RETCODE_INVALID_FILL", 10030)
        invalid_stops = getattr(mt5, "TRADE_RETCODE_INVALID_STOPS", 10016)
        no_money = getattr(mt5, "TRADE_RETCODE_NO_MONEY", 10019)
        invalid_volume = getattr(mt5, "TRADE_RETCODE_INVALID_VOLUME", 10014)

        entry = self._is_entry_request(request)
        auto = bool(self.cfg.get("auto_adjust_orders", True))
        orig_price = request.get("price")
        sl_dist0 = abs(orig_price - request["sl"]) if (entry and request.get("sl") and orig_price) else 0.0
        max_attempts = int(self.cfg["order_max_retries"])

        attempt = 1
        res = None
        while attempt <= max_attempts:
            res = mt5.order_send(request)
            if res is None:
                return res
            code = res.retcode
            if code != mt5.TRADE_RETCODE_DONE:
                self._log(
                    f"[{symbol}] Rejected: retcode={code}, reason={RETCODE_HINTS.get(code, 'broker rejection')}",
                    "WARN",
                )
            if code == mt5.TRADE_RETCODE_DONE:
                filled = float(getattr(res, "volume", request.get("volume", 0.0)) or request.get("volume", 0.0))
                requested = float(request.get("volume", 0.0) or 0.0)
                fill_type = "PARTIAL" if filled + 1e-12 < requested else "FULL"
                fill_price = getattr(res, "price", request.get("price", 0.0))
                intended = request.get("price", 0.0)
                slip = abs(float(fill_price or intended) - float(intended or 0.0))
                self._log(
                    f"[{symbol}] Fill: type={fill_type}, intended={intended}, "
                    f"filled={fill_price}, slippage={slip:.5f}, "
                    f"requested_volume={requested}, filled_volume={filled}",
                    "INFO",
                )
                return res
            # Wrong filling mode: switch to the next one immediately (does not use up an attempt)
            if code == invalid_fill and fills and fill_idx + 1 < len(fills):
                fill_idx += 1
                request["type_filling"] = fills[fill_idx]
                self._log(f"[{symbol}] Filling mode rejected, retrying with type_filling={fills[fill_idx]}", "WARN")
                continue
            if attempt >= max_attempts:
                return res

            if code in self._PRICE_RETRY_CODES:
                time.sleep(self.cfg["order_retry_delay_sec"])
                if not self._refresh_request_price(request, symbol, code, orig_price, sl_dist0):
                    return res
            elif auto and entry and code == invalid_stops:
                if not self._widen_request_stops(request, symbol):
                    return res
            elif auto and entry and code == no_money:
                if not self._shrink_request_volume(request, symbol):
                    return res
            elif auto and code == invalid_volume:
                if not self._snap_request_volume(request, symbol):
                    return res
            else:
                return res
            attempt += 1
        return res

    def _close_position(self, symbol: str, position: Any) -> bool:
        info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if not info or not tick:
            return False

        is_buy = position.type == mt5.ORDER_TYPE_BUY
        price = tick.bid if is_buy else tick.ask
        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": position.volume,
            "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
            "position": position.ticket,
            "price": price,
            "deviation": self.cfg["order_deviation"],
            "magic": self.cfg["magic_number"],
            "comment": "AI_BOT_CLOSE",
        }
        res = self._send_order_with_retry(req, symbol)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            profit = getattr(position, "profit", 0.0)
            if profit < 0:
                self.state.setdefault("loss_cooldown", {})[symbol] = datetime.now().isoformat()
                self._save_state()
            self._log_trade(symbol, "CLOSE", "SELL" if is_buy else "BUY", position.volume, price, position.sl, position.tp, res.retcode, res.comment, profit)
            self._emit("trade", action="CLOSE", symbol=symbol, volume=position.volume, profit=profit, ticket=position.ticket, retcode=res.retcode)
            return True
        return False

    def _log_trade(self, symbol, action, signal, volume, price, sl, tp, retcode, comment="", profit=0.0):
        # CSV
        file_exists = os.path.isfile(TRADE_LOG_FILE)
        try:
            with open(TRADE_LOG_FILE, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if not file_exists:
                    w.writerow(["timestamp", "action", "signal", "symbol", "volume", "price", "sl", "tp", "retcode", "comment", "profit"])
                w.writerow([datetime.now().isoformat(), action, signal, symbol, volume, price, sl, tp, retcode, comment, profit])
        except Exception:
            pass

        # SQLite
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

    # --------------------------------------------------------
    # Core Main Loop
    # --------------------------------------------------------

    def _run_loop(self):
        self._log("⚡ BotEngine main loop active.", "INFO")

        # Initial training pass
        for s, ctx in list(self.contexts.items()):
            self._train_symbol_async(s)

        while not self._stop_requested:
            try:
                # 1. Connection check
                if mt5.terminal_info() is None:
                    self._log("⚠️ MT5 connection dropped, attempting reconnect...", "WARN")
                    time.sleep(self.cfg["reconnect_delay_sec"])
                    if not mt5.initialize():
                        continue
                    self._log("✅ Reconnected to MetaTrader 5.", "INFO")

                # 2. Risk checks
                self._check_daily_loss()

                # 3. Open position active management
                if self.live_trading and not self.paused:
                    self._manage_open_positions()

                # 4. Symbol candle checks and signal evaluation
                for symbol, ctx in list(self.contexts.items()):
                    if not ctx.model or ctx.model_timeframe != self.cfg["timeframe"]:
                        continue

                    df = self._get_data(symbol)
                    if df is None or len(df) == 0:
                        continue

                    candle_time = df.iloc[-1]["time"]
                    if ctx.last_candle_time == candle_time:
                        continue  # Already processed this candle

                    ctx.last_candle_time = candle_time
                    ctx.prepared_df = self._create_features(df, symbol)
                    ctx.candles_since_training += 1

                    # Retrain periodically
                    if ctx.candles_since_training >= self.cfg["retrain_every_candles"] and not ctx.is_training:
                        ctx.candles_since_training = 0
                        threading.Thread(target=self._train_symbol_async, args=(symbol,), daemon=True).start()

                    # Generate Signal
                    latest_row = ctx.prepared_df.iloc[-1]
                    names = feature_names(self.cfg.get("timeframe", "M15"))
                    X_latest = pd.DataFrame([[latest_row[f] for f in names]], columns=names)
                    pred = ctx.model.predict(X_latest)[0]
                    probs = ctx.model.predict_proba(X_latest)[0]
                    conf = float(max(probs))
                    ai_sig = {0: "SELL", 2: "BUY"}.get(pred, "HOLD")
                    sig, strategy_reason = self._regime_strategy_signal(
                        latest_row, ai_sig, conf
                    )

                    # Filter evaluation with explicit reason logging (Design Goal #4)
                    passed, reason = self._evaluate_entry_filters(symbol, sig, conf)
                    reason = f"{strategy_reason}; {reason}"

                    will_execute = bool(passed and self.live_trading and not self.paused)
                    detail = self._signal_detail(symbol, latest_row) if sig == "HOLD" else ""

                    # Emit visual signal event for UI
                    self._emit("signal",
                               will_execute=will_execute, detail=detail,
                               symbol=symbol,
                               signal=sig,
                               ai_signal=ai_sig,
                               strategy_reason=strategy_reason,
                               confidence=conf,
                               passed=passed,
                               reason=reason,
                               timeframe=self.cfg["timeframe"],
                               price=float(latest_row["close"]))

                    if will_execute:
                        # The model feature is ATR/price; execution needs absolute price distance.
                        atr_abs = float(latest_row["atr"]) * float(latest_row["close"])
                        self._execute_entry(symbol, sig, conf, atr_abs)

                # 5. Snapshot status for GUI
                self._emit_status_snapshot()

            except Exception as e:
                self._log(f"❌ Error in engine loop: {e}", "ERROR")

            time.sleep(3)

        self.running = False
        self._log("🛑 BotEngine stopped cleanly.", "INFO")

    def _regime_strategy_signal(self, row: pd.Series, ai_signal: str, confidence: float) -> Tuple[str, str]:
        """Apply deterministic trend/breakout gating before execution."""
        return regime_strategy_signal(row, ai_signal, confidence, self.cfg)


    def _signal_detail(self, symbol: str, row) -> str:
        """Plain-numbers explanation of why the strategy gate says HOLD (shown in the dashboard)."""
        try:
            adx = float(row["adx"]); close = float(row["close"])
            fast = float(row["regime_ema_fast"]); slow = float(row["regime_ema_slow"])
            bh = float(row["breakout_high"]); bl = float(row["breakout_low"])
        except Exception:
            return ""
        if any(v != v for v in (adx, close, fast, slow, bh, bl)):   # NaN check
            return ""
        try:
            info = mt5.symbol_info(symbol)
            d = int(getattr(info, "digits", 5) or 5)
        except Exception:
            d = 5
        thr = float(self.cfg.get("regime_adx_trend_threshold", 25.0))
        n = int(self.cfg.get("breakout_lookback", 20))
        if adx < thr:
            mr_on = (self.cfg.get("strategy_mode", "regime_hybrid") == "regime_hybrid"
                     and self.cfg.get("enable_mean_reversion_regime", False))
            return f"ADX {adx:.1f} < {thr:g} (no trend); range trading {'ON' if mr_on else 'OFF'}"
        if fast > slow:
            return f"ADX {adx:.1f}, uptrend: needs close > {bh:.{d}f} ({n}-candle high), now {close:.{d}f}"
        if fast < slow:
            return f"ADX {adx:.1f}, downtrend: needs close < {bl:.{d}f} ({n}-candle low), now {close:.{d}f}"
        return f"ADX {adx:.1f}, EMAs flat"

    def _evaluate_entry_filters(self, symbol: str, signal: str, confidence: float) -> Tuple[bool, str]:
        if signal == "HOLD":
            return False, "signal is HOLD"
        if not self.live_trading:
            return False, "simulation mode (Live Trading OFF)"
        if self.paused:
            return False, "bot is paused"
        if confidence < self.cfg["min_confidence"]:
            return False, f"confidence {confidence*100:.1f}% < min {self.cfg['min_confidence']*100:.0f}%"
        if self._halt_reason():
            return False, self._halt_reason()
        trades_today = int(self.state.get("trades_today", 0) or 0)
        max_trades = int(self.cfg.get("max_trades_per_day", 0) or 0)
        if trade_count_limit_reached(trades_today, max_trades):
            return False, f"max trades per day reached ({trades_today}/{max_trades})"
        loss_limit = int(self.cfg.get("consecutive_loss_limit", 0) or 0)
        if consecutive_loss_limit_reached(self.state.get("consecutive_losses", []), loss_limit):
            return False, f"consecutive-loss circuit breaker reached ({loss_limit})"
        if not self._within_session():
            return False, "outside trading session hours"
        if self._in_news_blackout(symbol):
            return False, "inside high-impact news blackout"
        if self._check_loss_cooldown(symbol):
            return False, f"in loss cooldown ({self.cfg['loss_cooldown_candles']} candles)"

        max_pos = int(self.cfg.get("max_concurrent_positions", 0) or 0)
        if max_pos > 0:
            open_n = sum(1 for p in (mt5.positions_get() or []) if p.magic == self.cfg["magic_number"])
            if open_n >= max_pos:
                return False, f"max concurrent positions reached ({open_n}/{max_pos})"

        open_risk_fraction, exposure = self._open_risk()
        if total_risk_limit_reached(open_risk_fraction, float(self.cfg["max_total_risk_pct"])):
            return False, f"total open risk reached ({open_risk_fraction*100:.2f}%/{float(self.cfg['max_total_risk_pct'])*100:.1f}%)"
        pair_exposure = {c: exposure.get(c, 0.0) for c in self._currencies(symbol)}
        currency_limit = float(self.cfg.get("max_currency_exposure_pct", 0) or 0)
        if currency_exposure_limit_reached(pair_exposure, currency_limit):
            return False, "currency exposure limit reached"

        info = mt5.symbol_info(symbol)
        if not info:
            return False, "cannot get symbol info"
        if not live_spread_allowed(info, self.cfg["max_spread_points"]):
            return False, f"spread {info.spread} > max {self.cfg['max_spread_points']}"
        if not self.quote_freshness.is_fresh(
            symbol, mt5.symbol_info_tick, float(self.cfg.get("max_tick_age_sec", 5.0))
        ):
            return False, "tick quote is stale"

        # MTF confirmation (looser strictness tiers can turn this off)
        tf_conf = TIMEFRAME_MAP.get(self.cfg.get("mtf_confirmation_timeframe", "H1"), mt5.TIMEFRAME_H1)
        rates_mtf = mt5.copy_rates_from_pos(symbol, tf_conf, 1, self.cfg["mtf_ema_slow"] + 20) \
            if self.cfg.get("enable_mtf_confirmation", True) else None
        if rates_mtf is not None and len(rates_mtf) >= self.cfg["mtf_ema_slow"]:
            df_mtf = pd.DataFrame(rates_mtf)
            ema_f = df_mtf["close"].ewm(span=self.cfg["mtf_ema_fast"], adjust=False).mean().iloc[-1]
            ema_s = df_mtf["close"].ewm(span=self.cfg["mtf_ema_slow"], adjust=False).mean().iloc[-1]
            mtf_trend = "BUY" if ema_f > ema_s else ("SELL" if ema_f < ema_s else None)
            if mtf_trend and mtf_trend != signal:
                return False, f"{self.cfg.get('mtf_confirmation_timeframe', 'H1')} MTF trend disagrees ({mtf_trend})"

        if not self._check_correlation(symbol, signal):
            return False, "correlation guard: conflicting risk with existing pair"

        return True, "✔ passed all filters"

    def _execute_entry(self, symbol: str, signal: str, confidence: float, atr_val: float):
        # -------------------------------------------------------------
        # Deriv Trader (DTrader) Accumulator & API Execution Path
        # -------------------------------------------------------------
        is_deriv_backend = self.cfg.get("execution_backend") == "DERIV_API" or (
            self.cfg.get("deriv_api_token") and any(symbol.upper().startswith(p) for p in ("R_", "1HZ", "JD", "STPR"))
        )
        if is_deriv_backend and hasattr(self, "deriv_engine") and self.deriv_engine.authorized:
            if self.cfg.get("deriv_accumulator_enabled", True):
                stake = float(self.cfg.get("deriv_stake_amount", 5.0))
                growth = float(self.cfg.get("deriv_growth_rate", 0.03))
                self._log(f"🚀 [{symbol}] Opening Deriv Accumulator (Growth: {int(growth*100)}%, Stake: ${stake:.2f})...", "INFO")
                pos = self.deriv_engine.open_accumulator(symbol, stake=stake, growth_rate=growth)
                if pos:
                    self._record_entry(failed=False)
                    self._emit("trade", action="OPEN", symbol=symbol, signal="ACCU", volume=stake,
                               price=pos.get("price_open", stake), retcode=10009, comment=f"Deriv ACCU {int(growth*100)}%")
                    return
                else:
                    self._emit("trade", action="REJECTED", symbol=symbol, signal="ACCU", retcode=None,
                               comment="Deriv API Accumulator rejected")
                    return

        info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        account = mt5.account_info()
        if not info or not tick or not account:
            self._log(f"❌ [{symbol}] Entry aborted: could not read symbol/tick/account info from MT5 "
                      f"(is the symbol visible in Market Watch, and the terminal connected?).", "ERROR")
            self._emit("trade", action="REJECTED", symbol=symbol, signal=signal, retcode=None,
                       comment="no symbol/tick/account data from MT5 (check Market Watch)")
            return

        pip = (info.point * 10) if info.digits in (3, 5) else info.point
        sl_dist = atr_val * self.cfg["atr_sl_multiplier"] if atr_val > 0 else self.cfg["fallback_sl_pips"] * pip
        tp_dist = atr_val * self.cfg["atr_tp_multiplier"] if atr_val > 0 else self.cfg["fallback_tp_pips"] * pip

        # Brokers reject orders whose SL/TP sit closer to price than their minimum
        # "stops level" — a very common, silent-looking cause of rejected entries
        # when the ATR-based distance is tight (e.g. on a low-volatility M1/M5 candle).
        # A BUY's stop is checked against the Bid and a SELL's against the Ask, so the stop must
        # clear the broker minimum PLUS the current spread, otherwise the first attempt is rejected.
        min_stop = max(info.trade_stops_level or 0, 0) * info.point
        spread_price = max(tick.ask - tick.bid, 0.0)
        min_sl = min_stop + spread_price + (2 * info.point if (min_stop > 0 or spread_price > 0) else 0.0)
        if min_stop > 0 or spread_price > 0:
            if sl_dist < min_sl:
                sl_dist = min_sl
            if tp_dist < min_stop + 2 * info.point:
                tp_dist = min_stop + 2 * info.point

        is_buy = signal == "BUY"
        price = tick.ask if is_buy else tick.bid
        sl = round(price - sl_dist if is_buy else price + sl_dist, info.digits)
        tp = round(price + tp_dist if is_buy else price - tp_dist, info.digits)

        lots = self._calc_lots(account.balance, sl_dist, info, confidence)
        lots, margin_note = self._cap_lots_to_margin(symbol, is_buy, lots, price, info, account)
        if margin_note:
            self._log(f"⚖️ [{symbol}] {margin_note}", "WARN" if lots > 0 else "ERROR")
        if lots <= 0 and margin_note:
            self._emit("trade", action="REJECTED", symbol=symbol, signal=signal, retcode=None,
                       comment=f"not enough free margin: {margin_note}")
            return
        if lots <= 0:
            self._log(f"❌ [{symbol}] Entry aborted: computed lot size was {lots} "
                      f"(check risk_per_trade, account balance, and broker min/max volume).", "ERROR")
            self._emit("trade", action="REJECTED", symbol=symbol, signal=signal, retcode=None,
                       comment=f"lot size computed as {lots} (check risk % / broker min volume)")
            return

        lots, limit_note = self._apply_portfolio_limits(
            symbol, lots, price, sl_dist, is_buy, info, account)
        if limit_note:
            self._log(f"🛡️ [{symbol}] Entry blocked: {limit_note}", "WARN")
            self._emit("trade", action="REJECTED", symbol=symbol, signal=signal, retcode=None,
                       comment=limit_note)
            return

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lots,
            "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": self.cfg["order_deviation"],
            "magic": self.cfg["magic_number"],
            "comment": "MT5_AI_BOT",
        }
        res = self._send_order_with_retry(req, symbol)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            self._consecutive_order_failures = 0
            self._record_entry(failed=False)
            self._log(f"🚀 [{symbol}] Opened {signal} {lots} lots @ {price:.5f} (SL {sl}, TP {tp})", "INFO")
            self._log_trade(symbol, "OPEN", signal, lots, price, sl, tp, res.retcode, res.comment)
            self._emit("trade", action="OPEN", symbol=symbol, signal=signal, volume=lots, price=price, sl=sl, tp=tp, retcode=res.retcode)
            self.broadcast_alert(f"🚀 [{symbol}] Opened {signal} {lots} lots @ {price:.5f}")
        else:
            # Previously this branch did nothing — entries could silently fail
            # (invalid stops, market closed, "no money", trade disabled, requote,
            # wrong filling mode, etc.) with the dashboard still showing a green
            # "passed all filters" signal and no indication anything went wrong.
            self._consecutive_order_failures += 1
            self._record_entry(failed=True)
            code = getattr(res, "retcode", None)
            comment = getattr(res, "comment", None)
            mt5_err = mt5.last_error()
            self._log(
                f"❌ [{symbol}] Order REJECTED for {signal} {lots} lots @ {price:.5f} "
                f"(SL {sl}, TP {tp}). retcode={code} comment={comment!r} mt5.last_error()={mt5_err}. "
                + RETCODE_HINTS.get(code, "Common causes: SL/TP too close to price, market closed, "
                                           "insufficient margin, trading disabled, or requote."),
                "ERROR",
            )
            self._emit("trade", action="REJECTED", symbol=symbol, signal=signal, volume=lots, price=price,
                       sl=sl, tp=tp, retcode=code, comment=comment)
            self.broadcast_alert(f"❌ [{symbol}] Order rejected (retcode={code}): {comment}")

            max_fail = self.cfg.get("auto_off_after_order_failures", 0)
            if max_fail and self._consecutive_order_failures >= max_fail:
                self.live_trading = False
                self._log(f"🛑 Live trading auto-disabled after {self._consecutive_order_failures} "
                          f"consecutive order failures. Check the log above for the cause, fix it, "
                          f"then re-arm Live Trading manually.", "ERROR")
                self.broadcast_alert("🛑 Live trading auto-disabled after repeated order failures.")
                self._emit("auto_off",
                           reason=f"{self._consecutive_order_failures} consecutive order rejections "
                                  f"(last: retcode {code} — {comment}). See the Trades & Logs tab.")

    def _emit_status_snapshot(self):
        account = mt5.account_info()
        positions = mt5.positions_get()
        bot_pos = [
            {
                "symbol": p.symbol, "type": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                "volume": p.volume, "price_open": p.price_open, "sl": p.sl, "tp": p.tp,
                "profit": p.profit, "ticket": p.ticket
            }
            for p in (positions or []) if p.magic == self.cfg["magic_number"]
        ]

        # Merge Deriv open positions (Accumulators & Multipliers)
        if hasattr(self, "deriv_engine"):
            deriv_pos = self.deriv_engine.get_open_positions()
            bot_pos.extend(deriv_pos)

        # Calculate risk used
        total_risk = 0.0
        if account and account.balance > 0:
            for p in (positions or []):
                if p.magic == self.cfg["magic_number"] and p.sl:
                    info = mt5.symbol_info(p.symbol)
                    if info and info.trade_tick_size > 0:
                        dist = abs(p.price_open - p.sl)
                        total_risk += (dist / info.trade_tick_size) * info.trade_tick_value * p.volume
            risk_pct = total_risk / account.balance
        else:
            risk_pct = 0.0

        daily_loss_pct = 0.0
        if account and self.state.get("start_equity"):
            base = self.state["start_equity"]
            daily_loss_pct = max(0.0, (base - account.equity) / base) if base > 0 else 0.0

        deriv_auth = getattr(self, "deriv_engine", None) and self.deriv_engine.authorized
        deriv_acc = self.deriv_engine.account_info if deriv_auth else {}

        data = {
            "connected": account is not None or deriv_auth,
            "login": account.login if account else deriv_acc.get("login"),
            "server": account.server if account else ("Deriv-DTrader" if deriv_auth else None),
            "currency": account.currency if account else deriv_acc.get("currency", "USD"),
            "is_demo": account.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO if account else deriv_acc.get("is_demo", True),
            "balance": account.balance if account else deriv_acc.get("balance", 0.0),
            "equity": account.equity if account else deriv_acc.get("balance", 0.0),
            "halted": bool(self._halt_reason()),
            "halt_reason": self._halt_reason(),
            "paused": self.paused,
            "live_trading": self.live_trading,
            "positions": bot_pos,
            "risk_used_pct": risk_pct,
            "max_risk_pct": self.cfg["max_total_risk_pct"],
            "daily_loss_pct": daily_loss_pct,
            "max_daily_loss_pct": self.cfg["max_daily_loss_pct"],
        }
        self._emit("status", data=data)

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

    # --------------------------------------------------------
    # Public Utility Methods for UI
    # --------------------------------------------------------

    def loss_limit_reached(self, opening_equity: float, current_equity: float,
                           limit_fraction: float) -> bool:
        return loss_limit_reached(opening_equity, current_equity, limit_fraction)

    def trade_count_limit_reached(self, trades_today: int, limit: int) -> bool:
        return trade_count_limit_reached(trades_today, limit)

    def consecutive_loss_limit_reached(self, results: Iterable[bool],
                                       limit: int) -> bool:
        return consecutive_loss_limit_reached(results, limit)

    def currency_exposure_limit_reached(self, exposure: dict,
                                        limit_fraction: float) -> bool:
        return currency_exposure_limit_reached(exposure, limit_fraction)

    def total_risk_limit_reached(self, open_risk_fraction: float,
                                 limit_fraction: float) -> bool:
        return total_risk_limit_reached(open_risk_fraction, limit_fraction)

    def kill_switch_reached(self, drawdown_fraction: float, error_rate: float,
                            drawdown_limit: float, error_limit: float) -> bool:
        return kill_switch_reached(
            drawdown_fraction, error_rate, drawdown_limit, error_limit
        )

    def get_broker_symbols(self, category: str = "forex") -> List[dict]:
        """Discovers real symbol list from the connected broker via mt5.symbols_get()."""
        raw_symbols = mt5.symbols_get()
        if not raw_symbols:
            return []

        out = []
        for s in raw_symbols:
            # Basic category filter
            path = getattr(s, "path", "").lower()
            name = s.name
            is_fx = ("forex" in path) or (len(name) == 6 and name.isalpha())
            is_metal = ("metal" in path) or ("gold" in name.lower()) or ("xau" in name.lower())
            is_crypto = ("crypto" in path) or ("btc" in name.lower()) or ("eth" in name.lower())

            if category == "forex" and not is_fx:
                continue
            elif category == "metals" and not is_metal:
                continue
            elif category == "crypto" and not is_crypto:
                continue

            out.append({
                "name": s.name,
                "spread": s.spread,
                "digits": s.digits,
                "visible": s.visible,
                "description": s.description,
            })
        return sorted(out, key=lambda x: x["name"])

    def get_equity_history(self) -> Tuple[List[str], List[float]]:
        """Reads equity snapshots from SQLite for chart plotting."""
        if not os.path.isfile(SQLITE_DB_FILE):
            return [], []
        try:
            conn = sqlite3.connect(SQLITE_DB_FILE)
            cur = conn.cursor()
            cur.execute("SELECT timestamp, equity FROM equity_snapshots ORDER BY id DESC LIMIT 100")
            rows = cur.fetchall()[::-1]
            conn.close()
            times = [r[0][11:19] for r in rows]
            vals = [float(r[1]) for r in rows]
            return times, vals
        except Exception:
            return [], []

    def _start_telegram_listener(self):
        """Background listener for Telegram remote commands."""
        def poll():
            token = self.cfg.get("telegram_bot_token")
            allowed_chat = str(self.cfg.get("telegram_chat_id", ""))
            if not token or not allowed_chat or not HAS_REQUESTS:
                return
            last_id = None
            url = f"https://api.telegram.org/bot{token}/getUpdates"
            while True:
                try:
                    params = {"timeout": 20}
                    if last_id:
                        params["offset"] = last_id + 1
                    r = requests.get(url, params=params, timeout=25).json()
                    for upd in r.get("result", []):
                        last_id = upd["update_id"]
                        msg = upd.get("message", {})
                        if str(msg.get("chat", {}).get("id")) != allowed_chat:
                            continue
                        txt = msg.get("text", "").strip().lower()
                        if txt == "/pause":
                            self.pause()
                        elif txt == "/resume":
                            self.resume()
                        elif txt == "/closeall":
                            self.close_all()
                except Exception:
                    time.sleep(5)
        threading.Thread(target=poll, daemon=True).start()
