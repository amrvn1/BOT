"""
mt5_bot_gui.py — a small control panel for mt5_ai_bot_v5.py

What it does:
  - Start / Stop the bot as a subprocess, with its console output
    streamed live into this window.
  - Pause / Resume the running bot via control.json (the bot polls
    this file once per loop — see read_control_file() in the bot).
  - Edit config.json through a form instead of hand-editing JSON.
  - Show live status (balance, equity, halted/paused flags, open
    positions) by reading status.json, which the bot writes each loop.
  - Show the last few rows of trade_log.csv.

This file talks to the bot only through files (config.json,
control.json, status.json, trade_log.csv) and by launching/killing
the process — it never touches MT5 or order logic itself, so a bug
here can't place or break a trade.

Usage:
  Put this file in the same folder as your bot script (whatever
  you've named it — you'll be asked to locate it the first time you
  click Start, and that choice is remembered in gui_settings.json).
"""

import json
import os
import queue
import subprocess
import sys
import threading
import csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from datetime import datetime


GUI_SETTINGS_FILE = "gui_settings.json"

DEFAULT_BOT_FILENAMES = ["mt5_ai_bot_v5.py", "mt5_ai_bot.py"]

TIMEFRAME_OPTIONS = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"]

# (config_key, label, field_type, extra)
# field_type: "str" | "int" | "float" | "bool" | "list_str" | "combobox"
CONFIG_FIELDS = [
    ("symbols", "Symbols (comma-separated)", "list_str", None),
    ("timeframe", "Timeframe", "combobox", TIMEFRAME_OPTIONS),
    ("bars", "Bars to fetch", "int", None),
    ("horizon", "Target horizon (candles)", "int", None),
    ("threshold", "Target threshold (return)", "float", None),

    ("risk_per_trade", "Risk per trade (0–1)", "float", None),
    ("max_total_risk_pct", "Max combined open risk (0–1)", "float", None),

    ("atr_sl_multiplier", "ATR SL multiplier", "float", None),
    ("atr_tp_multiplier", "ATR TP multiplier", "float", None),
    ("fallback_sl_pips", "Fallback SL (pips)", "int", None),
    ("fallback_tp_pips", "Fallback TP (pips)", "int", None),

    ("max_spread_points", "Max spread (points)", "int", None),
    ("max_daily_loss_pct", "Max daily loss (0–1)", "float", None),
    ("min_confidence", "Min model confidence (0–1)", "float", None),
    ("max_concurrent_positions", "Max concurrent positions", "int", None),

    ("magic_number", "Magic number", "int", None),
    ("order_deviation", "Order deviation (points)", "int", None),
    ("order_max_retries", "Order max retries", "int", None),
    ("order_retry_delay_sec", "Order retry delay (sec)", "int", None),

    ("retrain_every_candles", "Retrain every N candles", "int", None),
    ("model_promotion_tolerance", "Model promotion tolerance (0–1)", "float", None),
    ("walk_forward_folds", "Walk-forward folds", "int", None),

    ("trading_session_start_hour", "Session start hour (0–24)", "int", None),
    ("trading_session_end_hour", "Session end hour (0–24)", "int", None),

    ("mtf_confirmation_timeframe", "MTF confirmation timeframe", "combobox", TIMEFRAME_OPTIONS),
    ("mtf_ema_fast", "MTF EMA fast", "int", None),
    ("mtf_ema_slow", "MTF EMA slow", "int", None),

    ("drift_monitor_window", "Drift monitor window", "int", None),
    ("drift_hold_warning_ratio", "Drift HOLD warning ratio (0–1)", "float", None),

    ("spread_cost_pips_estimate", "Backtest spread cost estimate (pips)", "float", None),

    ("enable_telegram_alerts", "Enable Telegram alerts", "bool", None),
    ("telegram_bot_token", "Telegram bot token", "str", None),
    ("telegram_chat_id", "Telegram chat ID", "str", None),

    ("reconnect_max_attempts", "Reconnect max attempts", "int", None),
    ("reconnect_delay_sec", "Reconnect delay (sec)", "int", None),

    ("live_trading", "LIVE TRADING (sends real orders!)", "bool", None),
]


# ------------------------------------------------------------------
# Small file-based helpers (mirrors what the bot itself does)
# ------------------------------------------------------------------

def load_gui_settings():
    if os.path.isfile(GUI_SETTINGS_FILE):
        try:
            with open(GUI_SETTINGS_FILE, encoding="utf-8", errors="replace") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_gui_settings(settings):
    try:
        with open(GUI_SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
    except Exception:
        pass


def read_json_safely(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return json.load(f)
    except Exception:
        return None


def read_last_csv_rows(path, n=10):
    if not os.path.isfile(path):
        return [], []
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            rows = list(csv.reader(f))
        if not rows:
            return [], []
        header, data = rows[0], rows[1:]
        return header, data[-n:]
    except Exception:
        return [], []


# ------------------------------------------------------------------
# Main application
# ------------------------------------------------------------------

class BotGUI:

    def __init__(self, root):

        self.root = root
        self.root.title("MT5 AI Bot — Control Panel")
        self.root.geometry("980x680")

        self.settings = load_gui_settings()
        self.bot_dir = self.settings.get("bot_dir")
        self.bot_script = self.settings.get("bot_script")

        self.process = None
        self.output_queue = queue.Queue()
        self.reader_thread = None
        self.paused = False

        self._build_ui()

        if self.bot_dir and os.path.isdir(self.bot_dir):
            self._load_config_into_form()

        self._poll_output_queue()
        self._poll_status()

    # -------------------- locating the bot script --------------------

    def _locate_bot_script(self):

        if self.bot_dir and self.bot_script:
            full = os.path.join(self.bot_dir, self.bot_script)
            if os.path.isfile(full):
                return full

        # Try common names in the GUI's own folder first
        here = os.path.dirname(os.path.abspath(__file__))
        for name in DEFAULT_BOT_FILENAMES:
            candidate = os.path.join(here, name)
            if os.path.isfile(candidate):
                self.bot_dir = here
                self.bot_script = name
                self.settings.update({"bot_dir": here, "bot_script": name})
                save_gui_settings(self.settings)
                return candidate

        # Ask the user
        path = filedialog.askopenfilename(
            title="Locate your bot .py file",
            filetypes=[("Python files", "*.py")]
        )

        if not path:
            return None

        self.bot_dir = os.path.dirname(path)
        self.bot_script = os.path.basename(path)
        self.settings.update({"bot_dir": self.bot_dir, "bot_script": self.bot_script})
        save_gui_settings(self.settings)

        return path

    def _config_path(self):
        if not self.bot_dir:
            return None
        return os.path.join(self.bot_dir, "config.json")

    def _control_path(self):
        if not self.bot_dir:
            return None
        return os.path.join(self.bot_dir, "control.json")

    def _status_path(self):
        if not self.bot_dir:
            return None
        return os.path.join(self.bot_dir, "status.json")

    def _trade_log_path(self):
        if not self.bot_dir:
            return None
        return os.path.join(self.bot_dir, "trade_log.csv")

    # -------------------- UI construction --------------------

    def _build_ui(self):

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True)

        monitor_tab = ttk.Frame(notebook)
        config_tab = ttk.Frame(notebook)

        notebook.add(monitor_tab, text="Monitor")
        notebook.add(config_tab, text="Config")

        self._build_monitor_tab(monitor_tab)
        self._build_config_tab(config_tab)

    # ---- Monitor tab ----

    def _build_monitor_tab(self, parent):

        top = ttk.Frame(parent, padding=10)
        top.pack(fill="x")

        self.start_btn = ttk.Button(top, text="▶ Start Bot", command=self.start_bot)
        self.start_btn.pack(side="left", padx=4)

        self.stop_btn = ttk.Button(top, text="■ Stop Bot", command=self.stop_bot, state="disabled")
        self.stop_btn.pack(side="left", padx=4)

        self.pause_btn = ttk.Button(top, text="⏸ Pause", command=self.toggle_pause)
        self.pause_btn.pack(side="left", padx=4)

        self.folder_label = ttk.Label(top, text=self._folder_label_text())
        self.folder_label.pack(side="right")

        # Status row
        status_frame = ttk.LabelFrame(parent, text="Status", padding=10)
        status_frame.pack(fill="x", padx=10, pady=6)

        self.status_vars = {
            "balance": tk.StringVar(value="—"),
            "equity": tk.StringVar(value="—"),
            "halted": tk.StringVar(value="—"),
            "paused": tk.StringVar(value="—"),
            "live_trading": tk.StringVar(value="—"),
            "updated": tk.StringVar(value="—"),
        }

        labels = [
            ("Balance", "balance"), ("Equity", "equity"),
            ("Daily-loss halted", "halted"), ("Paused", "paused"),
            ("Live trading", "live_trading"), ("Last update", "updated"),
        ]

        for i, (text, key) in enumerate(labels):
            ttk.Label(status_frame, text=f"{text}:").grid(row=0, column=i * 2, sticky="w", padx=(0, 4))
            ttk.Label(status_frame, textvariable=self.status_vars[key]).grid(row=0, column=i * 2 + 1, sticky="w", padx=(0, 16))

        # Positions
        pos_frame = ttk.LabelFrame(parent, text="Open Positions", padding=10)
        pos_frame.pack(fill="x", padx=10, pady=6)

        pos_cols = ("symbol", "type", "volume", "price_open", "sl", "tp", "profit", "ticket")
        self.positions_tree = ttk.Treeview(pos_frame, columns=pos_cols, show="headings", height=4)
        for c in pos_cols:
            self.positions_tree.heading(c, text=c)
            self.positions_tree.column(c, width=90, anchor="center")
        self.positions_tree.pack(fill="x")

        # Recent trades
        trades_frame = ttk.LabelFrame(parent, text="Recent Trades (trade_log.csv)", padding=10)
        trades_frame.pack(fill="x", padx=10, pady=6)

        self.trades_tree = ttk.Treeview(trades_frame, show="headings", height=6)
        self.trades_tree.pack(fill="x")

        # Live console
        console_frame = ttk.LabelFrame(parent, text="Bot Output", padding=10)
        console_frame.pack(fill="both", expand=True, padx=10, pady=6)

        self.console = scrolledtext.ScrolledText(console_frame, state="disabled", height=12, bg="#111", fg="#ddd")
        self.console.pack(fill="both", expand=True)

    def _folder_label_text(self):
        if self.bot_dir:
            return f"Bot folder: {self.bot_dir}"
        return "Bot folder: not set — click Start to locate it"

    # ---- Config tab ----

    def _build_config_tab(self, parent):

        canvas = tk.Canvas(parent, borderwidth=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        self.config_form_frame = ttk.Frame(canvas)

        self.config_form_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.config_form_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=10)
        scrollbar.pack(side="right", fill="y")

        self.config_widgets = {}

        for row, (key, label, field_type, extra) in enumerate(CONFIG_FIELDS):

            ttk.Label(self.config_form_frame, text=label).grid(
                row=row, column=0, sticky="w", padx=6, pady=3
            )

            if field_type == "bool":
                var = tk.BooleanVar(value=False)
                widget = ttk.Checkbutton(self.config_form_frame, variable=var)
                widget.grid(row=row, column=1, sticky="w", padx=6, pady=3)
                self.config_widgets[key] = ("bool", var)

            elif field_type == "combobox":
                var = tk.StringVar()
                widget = ttk.Combobox(self.config_form_frame, textvariable=var, values=extra, width=27, state="readonly")
                widget.grid(row=row, column=1, sticky="w", padx=6, pady=3)
                self.config_widgets[key] = ("combobox", var)

            else:
                var = tk.StringVar()
                widget = ttk.Entry(self.config_form_frame, textvariable=var, width=30)
                widget.grid(row=row, column=1, sticky="w", padx=6, pady=3)
                self.config_widgets[key] = (field_type, var)

        btn_row = len(CONFIG_FIELDS) + 1

        ttk.Button(self.config_form_frame, text="Reload from config.json",
                   command=self._load_config_into_form).grid(row=btn_row, column=0, pady=14, padx=6, sticky="w")

        ttk.Button(self.config_form_frame, text="Save config.json",
                   command=self._save_form_into_config).grid(row=btn_row, column=1, pady=14, padx=6, sticky="w")

        note = ("Note: news_blackout_windows isn't editable here — add those "
                "manually in config.json if you need them.")
        ttk.Label(self.config_form_frame, text=note, foreground="#888",
                  wraplength=500, justify="left").grid(
            row=btn_row + 1, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 10)
        )

    # -------------------- config load/save --------------------

    def _load_config_into_form(self):

        if not self.bot_dir:
            path = self._locate_bot_script()
            if not path:
                return

        cfg_path = self._config_path()
        cfg = read_json_safely(cfg_path)

        if cfg is None:
            messagebox.showinfo(
                "No config yet",
                f"No config.json found at:\n{cfg_path}\n\n"
                f"Run the bot once (it writes a default one on first launch), "
                f"then reload."
            )
            self.folder_label.config(text=self._folder_label_text())
            return

        for key, (field_type, var) in self.config_widgets.items():

            value = cfg.get(key)

            if value is None:
                continue

            if field_type == "bool":
                var.set(bool(value))
            elif field_type == "list_str":
                var.set(", ".join(value) if isinstance(value, list) else str(value))
            else:
                var.set(str(value))

        self.folder_label.config(text=self._folder_label_text())
        self._log_to_console(f"Loaded config from {cfg_path}")

    def _save_form_into_config(self):

        cfg_path = self._config_path()

        if not cfg_path:
            messagebox.showerror("No folder set", "Locate the bot script first (click Start once).")
            return

        cfg = read_json_safely(cfg_path) or {}

        try:
            for key, (field_type, var) in self.config_widgets.items():

                raw = var.get()

                if field_type == "bool":
                    cfg[key] = bool(var.get())
                elif field_type == "int":
                    cfg[key] = int(raw)
                elif field_type == "float":
                    cfg[key] = float(raw)
                elif field_type == "list_str":
                    cfg[key] = [s.strip() for s in raw.split(",") if s.strip()]
                else:
                    cfg[key] = raw

        except ValueError as e:
            messagebox.showerror("Invalid value", f"Couldn't parse a field: {e}")
            return

        if cfg.get("live_trading"):
            proceed = messagebox.askyesno(
                "Confirm live trading",
                "live_trading is set to ON.\n\n"
                "This bot will send REAL orders once running, on whichever "
                "account the MT5 terminal is logged into.\n\n"
                "Only proceed if that account is a DEMO account you intend "
                "to test on right now.\n\nSave with live_trading ON?"
            )
            if not proceed:
                return

        try:
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
        except Exception as e:
            messagebox.showerror("Save failed", str(e))
            return

        self._log_to_console(f"Saved config to {cfg_path}")
        messagebox.showinfo("Saved", "config.json updated.\n\nIf the bot is already running, "
                                      "restart it for changed settings to take effect.")

    # -------------------- start/stop/pause --------------------

    def start_bot(self):

        if self.process is not None:
            messagebox.showinfo("Already running", "The bot is already running.")
            return

        path = self._locate_bot_script()

        if not path:
            return

        self._load_config_into_form()

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        try:
            self.process = subprocess.Popen(
                [sys.executable, path],
                cwd=self.bot_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                bufsize=1,
            )
        except Exception as e:
            messagebox.showerror("Failed to start", str(e))
            self.process = None
            return

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")

        self.reader_thread = threading.Thread(target=self._read_process_output, daemon=True)
        self.reader_thread.start()

        self._log_to_console(f"--- Started: {path} ---")

    def _read_process_output(self):

        if self.process is None or self.process.stdout is None:
            return

        try:
            for line in self.process.stdout:
                self.output_queue.put(line.rstrip("\r\n"))
        except Exception as e:
            self.output_queue.put(f"--- Process output reading stopped: {e} ---")

        self.output_queue.put("--- Bot process exited ---")

    def stop_bot(self):

        if self.process is None:
            messagebox.showinfo("Not running", "The bot isn't running (from this GUI, at least).")
            return

        try:
            self.process.terminate()
        except Exception:
            pass

        self.process = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

        self._log_to_console("--- Stop requested ---")

    def toggle_pause(self):

        control_path = self._control_path()

        if not control_path:
            path = self._locate_bot_script()
            if not path:
                return
            control_path = self._control_path()

        self.paused = not self.paused

        try:
            with open(control_path, "w", encoding="utf-8") as f:
                json.dump({"paused": self.paused}, f)
        except Exception as e:
            messagebox.showerror("Failed to write control.json", str(e))
            self.paused = not self.paused
            return

        self.pause_btn.config(text="▶ Resume" if self.paused else "⏸ Pause")
        self._log_to_console(f"--- {'Paused' if self.paused else 'Resumed'} via control.json ---")

    # -------------------- polling loops --------------------

    def _poll_output_queue(self):

        try:
            while True:
                line = self.output_queue.get_nowait()
                self._log_to_console(line)
        except queue.Empty:
            pass

        self.root.after(200, self._poll_output_queue)

    def _poll_status(self):

        status_path = self._status_path()
        status = read_json_safely(status_path) if status_path else None

        if status:
            self.status_vars["balance"].set(f"{status.get('balance', '—')}")
            self.status_vars["equity"].set(f"{status.get('equity', '—')}")
            self.status_vars["halted"].set(str(status.get("halted", "—")))
            self.status_vars["paused"].set(str(status.get("paused", "—")))
            self.status_vars["live_trading"].set(str(status.get("live_trading", "—")))
            self.status_vars["updated"].set(status.get("timestamp", "—"))

            self.positions_tree.delete(*self.positions_tree.get_children())
            for p in status.get("positions", []):
                self.positions_tree.insert("", "end", values=(
                    p.get("symbol"), p.get("type"), p.get("volume"),
                    p.get("price_open"), p.get("sl"), p.get("tp"),
                    p.get("profit"), p.get("ticket"),
                ))

        trade_log_path = self._trade_log_path()

        if trade_log_path:

            header, rows = read_last_csv_rows(trade_log_path, n=10)

            if header:
                current_cols = self.trades_tree["columns"]
                if tuple(header) != current_cols:
                    self.trades_tree["columns"] = header
                    for c in header:
                        self.trades_tree.heading(c, text=c)
                        self.trades_tree.column(c, width=90, anchor="center")

                self.trades_tree.delete(*self.trades_tree.get_children())
                for row in rows:
                    self.trades_tree.insert("", "end", values=row)

        self.root.after(2000, self._poll_status)

    # -------------------- misc --------------------

    def _log_to_console(self, text):
        self.console.config(state="normal")
        self.console.insert("end", text + "\n")
        self.console.see("end")
        self.console.config(state="disabled")

    def on_close(self):
        if self.process is not None:
            if messagebox.askyesno("Bot is running", "Stop the bot before closing?"):
                self.stop_bot()
        self.root.destroy()


def main():
    root = tk.Tk()

    try:
        ttk.Style().theme_use("clam")
    except Exception:
        pass

    app = BotGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
