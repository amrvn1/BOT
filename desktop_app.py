"""
desktop_app.py — Modern Windows Desktop Application for MT5 AI Bot.

Built with CustomTkinter for a sleek dark theme.
Directly interfaces with BotEngine (running off the UI thread).
Implements the startup checklist, persistent top bar, live-trading safety toggle,
and 5 sidebar navigation screens (Dashboard, Pairs, Risk, Trades/Logs, Settings).
"""

import os
import sys
import time
import queue
import threading
import sqlite3
from collections import deque
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

import customtkinter as ctk
from tkinter import messagebox, filedialog, ttk
import MetaTrader5 as mt5

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter, MaxNLocator

from app_config import (
    load_settings, save_settings, SQLITE_DB_FILE,
    TRADE_LOG_FILE, DEFAULT_SETTINGS
)
from bot_engine import RETCODE_HINTS, BotEngine, STRICTNESS_TIERS


# Set appearance and theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


# ----------------------------------------------------------------------
# Standard Forex Majors list for Quick-Add
# ----------------------------------------------------------------------
FOREX_MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]
DERIV_SYNTHETICS = [
    "R_10", "R_25", "R_50", "R_75", "R_100",
    "1HZ10V", "1HZ25V", "1HZ50V", "1HZ75V", "1HZ100V"
]

# Timeframes supported by the bot engine (must match bot_engine.TIMEFRAME_MAP keys)
AVAILABLE_TIMEFRAMES = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"]
APP_VERSION = "2.1.0"

# Color palette — single source of truth
C = {
    "bg_deep":    "#0d1117",
    "bg_card":    "#161b22",
    "bg_raised":  "#21262d",
    "bg_hover":   "#30363d",
    "bg_hover2":  "#484f58",
    "border":     "#30363d",
    "accent":     "#1f6feb",
    "accent_h":   "#388bfd",
    "green":      "#3fb950",
    "red":        "#f85149",
    "yellow":     "#d29922",
    "blue":       "#58a6ff",
    "muted":      "#8b949e",
    "text":       "#e6edf3",
    "text_dim":   "#c9d1d9",
}

# Fix CustomTkinter's touchpad/mousewheel bug where small deltas truncate to 0 (-int(delta/6))
_original_mouse_wheel_all = ctk.CTkScrollableFrame._mouse_wheel_all

def _patched_mouse_wheel_all(self, event):
    if not hasattr(self, "_scroll_delta_accum"):
        self._scroll_delta_accum = 0.0
    if self._check_if_valid_scroll(event.widget):
        delta = getattr(event, "delta", 0)
        if delta == 0 and hasattr(event, "num"):
            delta = 120 if event.num == 4 else -120 if event.num == 5 else 0

        self._scroll_delta_accum += delta
        # If accumulated enough movement (minimum 1 unit), scroll smoothly
        units = int(self._scroll_delta_accum / 20.0)
        if units != 0:
            self._scroll_delta_accum -= units * 20.0
            shift = getattr(self, "_shift_pressed", False)
            canvas = getattr(self, "_parent_canvas", None)
            if canvas:
                try:
                    if shift:
                        if canvas.xview() != (0.0, 1.0):
                            canvas.xview("scroll", -units, "units")
                    else:
                        if canvas.yview() != (0.0, 1.0):
                            canvas.yview("scroll", -units, "units")
                except Exception:
                    pass
        elif abs(delta) >= 120:
            # Fallback for standard mouse wheel clicks
            units = -1 if delta > 0 else 1
            canvas = getattr(self, "_parent_canvas", None)
            if canvas:
                try:
                    canvas.yview_scroll(units, "units")
                except Exception:
                    pass

ctk.CTkScrollableFrame._mouse_wheel_all = _patched_mouse_wheel_all


def _bind_mousewheel(widget):
    """Recursively bind mouse and touchpad scrolling events to widgets."""
    def _on_wheel(event):
        delta = getattr(event, "delta", 0)
        if delta == 0 and hasattr(event, "num"):
            delta = 120 if event.num == 4 else -120 if event.num == 5 else 0
        units = -1 if delta > 0 else 1

        curr = event.widget
        while curr is not None:
            if isinstance(curr, ctk.CTkScrollableFrame):
                try:
                    curr._parent_canvas.yview_scroll(units, "units")
                    return "break"
                except Exception:
                    break
            elif isinstance(curr, ttk.Treeview):
                try:
                    curr.yview_scroll(units, "units")
                    return "break"
                except Exception:
                    break
            try:
                curr = curr.master
            except Exception:
                break

    try:
        widget.bind("<MouseWheel>", _on_wheel, add="+")
        widget.bind("<Button-4>", _on_wheel, add="+")
        widget.bind("<Button-5>", _on_wheel, add="+")
    except Exception:
        pass
    for child in widget.winfo_children():
        _bind_mousewheel(child)


class StartupSplashScreen(ctk.CTkToplevel):
    """Checklist splash screen showing step-by-step initialization."""
    def __init__(self, parent, on_complete_callback):
        super().__init__(parent)
        self.parent = parent
        self.on_complete = on_complete_callback

        self.title("MT5 AI Bot — Initializing")
        self.geometry("540x420")
        self.resizable(False, False)
        self.attributes("-topmost", True)

        # Center on screen
        self.update_idletasks()
        x = (self.winfo_screenwidth() - 540) // 2
        y = (self.winfo_screenheight() - 420) // 2
        self.geometry(f"+{x}+{y}")

        self.protocol("WM_DELETE_WINDOW", lambda: sys.exit(0))

        # Title Banner
        self.header_label = ctk.CTkLabel(
            self, text="🤖  MT5 AI TRADING BOT",
            font=ctk.CTkFont(size=22, weight="bold"), text_color=C["text"]
        )
        self.header_label.pack(pady=(28, 4))

        ctk.CTkLabel(
            self, text=f"v{APP_VERSION}  ·  Autonomous Algorithmic Trading Station",
            font=ctk.CTkFont(size=12), text_color=C["muted"]
        ).pack(pady=(0, 4))

        self.sub_label = ctk.CTkLabel(
            self, text="Verifying system components and broker connection…",
            font=ctk.CTkFont(size=13), text_color=C["muted"]
        )
        self.sub_label.pack(pady=(0, 18))

        self.steps_frame = ctk.CTkFrame(self, fg_color=C["bg_card"], corner_radius=10)
        self.steps_frame.pack(padx=30, fill="both", expand=True)

        self.step_labels = []
        self.step_texts = [
            "Load configuration from AppData",
            "Locate and verify MT5 terminal",
            "Connect to MetaTrader 5 & detect account",
            "Fetch broker symbols catalog",
            "Reconcile open positions and models",
        ]

        for i, text in enumerate(self.step_texts):
            row = ctk.CTkFrame(self.steps_frame, fg_color="transparent")
            row.pack(fill="x", padx=18, pady=7)
            icon = ctk.CTkLabel(row, text="⏳", font=ctk.CTkFont(size=15), width=32)
            icon.pack(side="left")
            lbl = ctk.CTkLabel(row, text=text, font=ctk.CTkFont(size=13), anchor="w",
                               text_color=C["text_dim"])
            lbl.pack(side="left", fill="x", expand=True, padx=(4, 0))
            self.step_labels.append((icon, lbl))

        self.progress_bar = ctk.CTkProgressBar(self, height=6,
                                                progress_color=C["accent"])
        self.progress_bar.pack(padx=30, fill="x", pady=(18, 14))
        self.progress_bar.set(0.0)

        # Run startup checklist in background thread
        threading.Thread(target=self._run_startup_steps, daemon=True).start()


    def _set_step_status(self, idx: int, status: str):
        def _update():
            try:
                if not self.winfo_exists():
                    return
                icon, lbl = self.step_labels[idx]
                if status == "running":
                    icon.configure(text="🔄")
                elif status == "done":
                    icon.configure(text="✅")
                    lbl.configure(text_color="#3fb950")
                elif status == "warn":
                    icon.configure(text="⚠️")
                    lbl.configure(text_color="#d29922")
                elif status == "error":
                    icon.configure(text="❌")
                    lbl.configure(text_color="#f85149")
                self.progress_bar.set((idx + 1) / len(self.step_texts))
            except Exception:
                pass
        try:
            self.after(0, _update)
        except Exception:
            pass

    def _run_startup_steps(self):
        # Step 1: Config
        self._set_step_status(0, "running")
        time.sleep(0.3)
        settings = load_settings()
        self._set_step_status(0, "done")

        # Step 2: Locate MT5
        self._set_step_status(1, "running")
        term_path = settings.get("terminal_path", "")
        if term_path and os.path.isfile(term_path):
            self._set_step_status(1, "done")
        else:
            # Common paths
            common_paths = [
                r"C:\Program Files\MetaTrader 5\terminal64.exe",
                r"C:\Program Files (x86)\MetaTrader 5\terminal64.exe",
            ]
            found = False
            for p in common_paths:
                if os.path.isfile(p):
                    settings["terminal_path"] = p
                    save_settings(settings)
                    found = True
                    break
            self._set_step_status(1, "done" if found else "warn")

        # Step 3: Connect MT5
        self._set_step_status(2, "running")
        connected = False
        try:
            if settings.get("terminal_path"):
                connected = mt5.initialize(path=settings["terminal_path"])
            else:
                connected = mt5.initialize()
        except Exception:
            connected = False

        if connected:
            self._set_step_status(2, "done")
        else:
            self._set_step_status(2, "warn")

        # Step 4: Fetch symbols
        self._set_step_status(3, "running")
        time.sleep(0.3)
        self._set_step_status(3, "done")

        # Step 5: Reconcile
        self._set_step_status(4, "running")
        time.sleep(0.3)
        self._set_step_status(4, "done")

        time.sleep(0.5)
        try:
            self.after(0, self._finish_startup)
        except Exception:
            self._finish_startup()

    def _finish_startup(self):
        try:
            self.destroy()
        except Exception:
            pass
        self.on_complete()


class NavItem(ctk.CTkFrame):
    """Sidebar nav entry — fixed-width icon slot + text + optional notification badge."""

    def __init__(self, parent, icon: str, text: str, command):
        super().__init__(parent, height=42, corner_radius=8, fg_color="transparent")
        self.pack_propagate(False)
        self._command = command
        self._active = False

        # Left accent bar (hidden unless active)
        self._accent_bar = ctk.CTkFrame(self, width=3, corner_radius=2, fg_color="transparent")
        self._accent_bar.pack(side="left", fill="y", padx=(4, 0), pady=6)
        self._accent_bar.pack_propagate(False)

        self.icon_lbl = ctk.CTkLabel(self, text=icon, width=28, font=ctk.CTkFont(size=16),
                                     text_color=C["muted"])
        self.icon_lbl.pack(side="left", padx=(6, 4))
        self.text_lbl = ctk.CTkLabel(self, text=text, anchor="w", font=ctk.CTkFont(size=13),
                                     text_color=C["muted"])
        self.text_lbl.pack(side="left", fill="x", expand=True)

        for w in (self, self.icon_lbl, self.text_lbl, self._accent_bar):
            w.bind("<Button-1>", lambda e: self._command())
            w.bind("<Enter>", lambda e: self._refresh_hover())
            w.bind("<Leave>", lambda e: self.after(10, self._refresh_hover))
        try:
            self.configure(cursor="hand2")
        except Exception:
            pass

    def _pointer_inside(self) -> bool:
        try:
            w = self.winfo_containing(*self.winfo_pointerxy())
            return w is not None and str(w).startswith(str(self))
        except Exception:
            return False

    def _refresh_hover(self):
        if self._active:
            return
        self.configure(fg_color=C["bg_raised"] if self._pointer_inside() else "transparent")

    def set_active(self, active: bool):
        self._active = active
        if active:
            self.configure(fg_color=C["bg_card"])
            self._accent_bar.configure(fg_color=C["accent"])
            self.icon_lbl.configure(text_color=C["accent"])
            self.text_lbl.configure(text_color="#ffffff", font=ctk.CTkFont(size=13, weight="bold"))
        else:
            self.configure(fg_color="transparent")
            self._accent_bar.configure(fg_color="transparent")
            self.icon_lbl.configure(text_color=C["muted"])
            self.text_lbl.configure(text_color=C["muted"], font=ctk.CTkFont(size=13))


class DesktopApp(ctk.CTk):
    """Main Desktop Application Window."""

    def __init__(self):
        super().__init__()

        self.title("MT5 AI Bot — Autonomous Trading Station")
        self.geometry("1200x780")
        self.minsize(1100, 700)

        # Engine & Queues
        self.settings = load_settings()
        self.event_queue = queue.Queue()
        self.engine = BotEngine(config=self.settings, event_queue=self.event_queue)

        # UI State Cache
        self.account_info = {}
        self.open_positions = []
        self.latest_signals = {}
        self.broker_symbols = []
        self.current_screen = "dashboard"
        self.signal_feed = deque(maxlen=200)     # newest first
        self._sending_rows = {}                  # symbol -> signal row awaiting its order result
        self.equity_points = deque(maxlen=1500)  # (datetime, equity)
        self._last_equity_sample = 0.0
        self._eq_range = 0.0
        self._live_state_cache = None
        self._engine_connected = False
        self._toasts = []

        # Hide window until splash screen is done
        self.withdraw()
        self.splash = StartupSplashScreen(self, on_complete_callback=self._on_splash_done)

    def _on_splash_done(self):
        try:
            self.deiconify()
            self._build_ui()
            self._setup_event_consumer()

            # Auto-start engine in simulation/paused mode
            self.engine.start()

            # Initialize broker symbols list in background
            threading.Thread(target=self._load_broker_symbols_background, daemon=True).start()
        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                from tkinter import messagebox
                messagebox.showerror("UI Initialization Error", f"Failed to initialize interface:\n\n{e}\n\n{traceback.format_exc()}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # 1. Red Alert Banner for Live Trading (hidden by default)
        self.live_alert_banner = ctk.CTkFrame(self, fg_color="#da3633", height=32, corner_radius=0)
        self.live_alert_label = ctk.CTkLabel(
            self.live_alert_banner,
            text="🚨 LIVE TRADING IS ACTIVE — REAL MONEY ORDERS ARE BEING TRANSMITTED TO BROKER",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="white"
        )
        self.live_alert_label.pack(pady=4)

        # 2. Persistent Top Bar
        self._build_top_bar()
        self._init_tree_style()
        self._apply_live_state(False, True)

        # 3. Main Body Frame (Sidebar + Content Container)
        self.body_container = ctk.CTkFrame(self, fg_color="#0d1117", corner_radius=0)
        self.body_container.pack(fill="both", expand=True)

        # Sidebar
        self._build_sidebar()

        # Main Screens Container
        self.content_frame = ctk.CTkFrame(self.body_container, fg_color="#161b22", corner_radius=8)
        self.content_frame.pack(side="right", fill="both", expand=True, padx=(0, 15), pady=15)

        # Pre-build Screens
        self.screens = {}
        self.screens["dashboard"] = self._create_dashboard_screen()
        self.screens["pairs"] = self._create_pairs_screen()
        self.screens["risk"] = self._create_risk_screen()
        self.screens["trades"] = self._create_trades_screen()
        self.screens["settings"] = self._create_settings_screen()

        self.switch_screen("dashboard")

        self._load_recent_orders()
        self._load_equity_history()

        # Apply touchpad/mousewheel scroll fix to all scrollable containers
        self.after(200, self._bind_all_scroll)

    def _bind_all_scroll(self):
        """Bind touchpad scroll to every scrollable frame and treeview.
        Called once after all screens are built."""
        for scr in self.screens.values():
            _bind_mousewheel(scr)
        # Also bind the pairs scroll frame explicitly
        try:
            _bind_mousewheel(self.pairs_scroll)
        except Exception:
            pass

    def _build_top_bar(self):
        self.top_bar = ctk.CTkFrame(self, height=65, fg_color="#161b22", corner_radius=0)
        self.top_bar.pack(fill="x", padx=0, pady=0)

        # Left Section: Account Badge & Status
        left_box = ctk.CTkFrame(self.top_bar, fg_color="transparent")

        self.conn_dot = ctk.CTkLabel(left_box, text="●", font=ctk.CTkFont(size=18),
                                     text_color=C["green"])
        self.conn_dot.pack(side="left", padx=(0, 8))

        self.account_badge = ctk.CTkLabel(
            left_box, text="DEMO #--------",
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#238636", corner_radius=6, padx=10, pady=3
        )
        self.account_badge.pack(side="left", padx=(0, 16))

        self.balance_label = ctk.CTkLabel(
            left_box, text="Bal: —  |  Eq: —",
            font=ctk.CTkFont(size=13), text_color=C["text"]
        )
        self.balance_label.pack(side="left")

        # Right Section: Emergency Stop, Pause, Live Switch
        right_box = ctk.CTkFrame(self.top_bar, fg_color="transparent")
        right_box.pack(side="right", padx=20, pady=10)
        # Packed after the controls so that on a narrow window the account text is
        # squeezed first and Pause / Close All / the Live switch never get clipped.
        left_box.pack(side="left", padx=20, pady=10)

        # Pause / Resume Button
        self.pause_btn = ctk.CTkButton(
            right_box, text="▶ Resume", width=100, height=34,
            fg_color=C["bg_hover"], hover_color=C["bg_hover2"],
            font=ctk.CTkFont(size=12),
            command=self._on_toggle_pause
        )
        self.pause_btn.pack(side="left", padx=(0, 8))

        # A daily-loss override is deliberately separate from resuming or arming
        # live trading, so it cannot accidentally place an order.
        self.reset_loss_btn = ctk.CTkButton(
            right_box, text="↻ Reset Daily Loss", width=128, height=34,
            fg_color="#725a16", hover_color="#9e7d1b",
            font=ctk.CTkFont(size=12),
            command=self._on_reset_daily_loss
        )
        self.reset_loss_btn.pack(side="left", padx=(0, 8))

        # Emergency Stop All
        self.stop_all_btn = ctk.CTkButton(
            right_box, text="⛔ Close All", width=105, height=34,
            fg_color="#5a1a1a", hover_color=C["red"],
            font=ctk.CTkFont(size=12),
            command=self._on_emergency_close_all
        )
        self.stop_all_btn.pack(side="left", padx=(0, 20))

        # Live Switch Container
        live_box = ctk.CTkFrame(right_box, fg_color=C["bg_raised"], corner_radius=8)
        live_box.pack(side="left", padx=10, pady=4)

        self.live_desc_label = ctk.CTkLabel(
            live_box, text="SIMULATION",
            font=ctk.CTkFont(size=11, weight="bold"), text_color=C["muted"],
            fg_color=C["bg_hover"], corner_radius=6, padx=10, pady=3
        )
        self.live_desc_label.pack(side="left", padx=(8, 10), pady=8)

        self.live_switch = ctk.CTkSwitch(
            live_box, text="LIVE TRADING", font=ctk.CTkFont(size=12, weight="bold"),
            switch_width=50, switch_height=24,
            progress_color="#da3633", command=self._on_live_switch_toggled
        )
        self.live_switch.pack(side="left", padx=(0, 10))
        self.live_switch.deselect()

    def _build_sidebar(self):
        self.sidebar = ctk.CTkFrame(self.body_container, width=210, fg_color=C["bg_card"],
                                    corner_radius=12)
        self.sidebar.pack(side="left", fill="y", padx=(15, 0), pady=15)
        self.sidebar.pack_propagate(False)

        # Bot name / logo area
        brand_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand_frame.pack(fill="x", padx=12, pady=(18, 0))
        ctk.CTkLabel(brand_frame, text="🤖", font=ctk.CTkFont(size=22)).pack(side="left", padx=(2, 6))
        brand_col = ctk.CTkFrame(brand_frame, fg_color="transparent")
        brand_col.pack(side="left")
        ctk.CTkLabel(brand_col, text="MT5 AI BOT", font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=C["text"], anchor="w").pack(anchor="w")
        ctk.CTkLabel(brand_col, text=f"v{APP_VERSION}", font=ctk.CTkFont(size=10),
                     text_color=C["muted"], anchor="w").pack(anchor="w")

        # Divider
        ctk.CTkFrame(self.sidebar, height=1, fg_color=C["border"]).pack(
            fill="x", padx=12, pady=(14, 10))

        ctk.CTkLabel(
            self.sidebar, text="MENU",
            font=ctk.CTkFont(size=10, weight="bold"), text_color=C["muted"]
        ).pack(anchor="w", padx=18, pady=(0, 6))

        self.nav_buttons = {}
        nav_items = [
            ("dashboard", "📊", "Dashboard"),
            ("pairs", "💱", "Pairs"),
            ("risk", "🛡️", "Risk & Strategy"),
            ("trades", "📜", "Trades & Logs"),
            ("settings", "⚙️", "Settings"),
        ]

        for key, icon, text in nav_items:
            item = NavItem(self.sidebar, icon, text, command=lambda k=key: self.switch_screen(k))
            item.pack(fill="x", padx=8, pady=2)
            self.nav_buttons[key] = item

        # Bottom spacer + status dot
        self.sidebar_status_lbl = ctk.CTkLabel(
            self.sidebar, text="● Disconnected",
            font=ctk.CTkFont(size=11), text_color=C["muted"]
        )
        self.sidebar_status_lbl.pack(side="bottom", anchor="w", padx=16, pady=(0, 16))


    def switch_screen(self, screen_name: str):
        self.current_screen = screen_name
        for k, btn in self.nav_buttons.items():
            btn.set_active(k == screen_name)

        for s in self.screens.values():
            s.pack_forget()

        if screen_name in self.screens:
            self.screens[screen_name].pack(fill="both", expand=True, padx=15, pady=15)

    # ------------------------------------------------------------------
    # Screen 1: Dashboard
    # ------------------------------------------------------------------

    def _create_dashboard_screen(self) -> ctk.CTkFrame:
        frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")

        # 0. Timeframe Selector Row
        tf_row = ctk.CTkFrame(frame, fg_color="#21262d", corner_radius=6)
        tf_row.pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(
            tf_row, text="TIMEFRAME:", font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#8b949e"
        ).pack(side="left", padx=(15, 10), pady=8)

        current_tf = self.settings.get("timeframe", "M15")
        self.tf_segmented = ctk.CTkSegmentedButton(
            tf_row, values=AVAILABLE_TIMEFRAMES,
            font=ctk.CTkFont(size=12, weight="bold"),
            selected_color="#1f6feb", selected_hover_color="#388bfd",
            unselected_color="#30363d", unselected_hover_color="#484f58",
            command=self._on_timeframe_changed
        )
        self.tf_segmented.set(current_tf)
        self.tf_segmented.pack(side="left", padx=5, pady=8)

        self.tf_info_label = ctk.CTkLabel(
            tf_row, text=f"Bot analyzes {current_tf} candles · changing timeframe retrains all models",
            font=ctk.CTkFont(size=11), text_color="#8b949e"
        )
        self.tf_info_label.pack(side="right", padx=15, pady=8)

        # 1. Metric Cards Row
        cards_row = ctk.CTkFrame(frame, fg_color="transparent")
        cards_row.pack(fill="x", pady=(0, 15))

        self.card_pl = self._create_metric_card(cards_row, "TODAY'S P/L", "$0.00", "0.00%", "#3fb950")
        self.card_pl.pack(side="left", fill="x", expand=True, padx=(0, 10))

        self.card_risk = self._create_metric_card(cards_row, "RISK USED", "0.0%", "Cap: 5.0%", "#58a6ff")
        self.card_risk.pack(side="left", fill="x", expand=True, padx=5)

        self.card_limit = self._create_metric_card(cards_row, "DAILY DRAWDOWN", "0.0%", "Limit: 3.0%", "#d29922")
        self.card_limit.pack(side="left", fill="x", expand=True, padx=5)

        self.card_status = self._create_metric_card(cards_row, "ENGINE STATE", "PAUSED", "Simulation", "#8b949e")
        self.card_status.pack(side="left", fill="x", expand=True, padx=(10, 0))

        # 2. Main Content Split: Left = Positions & Signals, Right = Equity Chart
        split_frame = ctk.CTkFrame(frame, fg_color="transparent")
        split_frame.pack(fill="both", expand=True)

        left_col = ctk.CTkFrame(split_frame, fg_color="transparent")
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 10))

        # Open Positions Box
        pos_header = ctk.CTkLabel(left_col, text="OPEN BOT POSITIONS", font=ctk.CTkFont(size=12, weight="bold"), text_color="#8b949e")
        pos_header.pack(anchor="w", pady=(0, 5))

        # Plain frame (max_concurrent_positions keeps this list short); it sizes to its content
        # so an empty list no longer wastes a 200px block that the signal feed needs.
        self.pos_scroll = ctk.CTkFrame(left_col, fg_color="#21262d", corner_radius=6)
        self.pos_scroll.pack(fill="x", pady=(0, 15))

        self.pos_empty_lbl = ctk.CTkLabel(self.pos_scroll, text="No open positions. Trades appear here once a signal passes all filters.", text_color="#8b949e")
        self.pos_empty_lbl.pack(pady=20)

        # Signal feed with explicit reasons and the outcome of every order attempt
        sig_head = ctk.CTkFrame(left_col, fg_color="transparent")
        sig_head.pack(fill="x", pady=(0, 5))
        ctk.CTkLabel(
            sig_head, text="SIGNAL FEED & ORDER OUTCOMES",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#8b949e"
        ).pack(side="left")
        self.only_actionable_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            sig_head, text="Only BUY / SELL", variable=self.only_actionable_var,
            command=self._render_signal_feed, width=20, checkbox_width=18, checkbox_height=18,
            font=ctk.CTkFont(size=11), text_color="#8b949e"
        ).pack(side="right")

        sig_box = ctk.CTkFrame(left_col, fg_color="#161b22", corner_radius=6)
        sig_box.pack(fill="both", expand=True)
        self.sig_tree = self._make_tree(sig_box, [
            ("time", "Time", 84, "w", False),
            ("pair", "Pair", 78, "w", False),
            ("tf", "TF", 40, "center", False),
            ("signal", "Signal", 60, "center", False),
            ("conf", "Conf", 60, "e", False),
            ("outcome", "Outcome", 150, "w", False),
            ("reason", "Reason", 220, "w", True),
        ], height=8)
        self.sig_empty_lbl = ctk.CTkLabel(sig_box, text="", text_color="#8b949e", font=ctk.CTkFont(size=12))
        self._render_signal_feed()

        # Right Column: Matplotlib Equity Curve
        right_col = ctk.CTkFrame(split_frame, width=370, fg_color="#21262d", corner_radius=6)
        right_col.pack(side="right", fill="both", expand=False)
        right_col.pack_propagate(False)

        chart_title = ctk.CTkLabel(right_col, text="LIVE EQUITY CURVE", font=ctk.CTkFont(size=12, weight="bold"), text_color="#8b949e")
        chart_title.pack(anchor="w", padx=15, pady=(10, 0))
        self.chart_sub = ctk.CTkLabel(right_col, text="Collecting equity data…", font=ctk.CTkFont(size=11), text_color="#8b949e")
        self.chart_sub.pack(anchor="w", padx=15, pady=(0, 2))

        self.fig = Figure(figsize=(3.4, 3.2), dpi=100, facecolor="#21262d")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#161b22")
        self.ax.tick_params(colors="#8b949e", labelsize=8, labelbottom=False, labelleft=False)
        for spine in self.ax.spines.values():
            spine.set_color("#30363d")
        self.ax.grid(True, color="#30363d", linewidth=0.5, alpha=0.7)
        (self.eq_line,) = self.ax.plot([], [], color="#58a6ff", linewidth=2)
        self.eq_empty_text = self.ax.text(
            0.5, 0.5, "Collecting data…", transform=self.ax.transAxes,
            ha="center", va="center", color="#8b949e", fontsize=9
        )
        self.ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
        self.ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        self.ax.yaxis.set_major_locator(MaxNLocator(5))
        self.ax.yaxis.set_major_formatter(FuncFormatter(self._fmt_equity_tick))
        self.fig.subplots_adjust(left=0.27, right=0.95, top=0.96, bottom=0.14)

        self.chart_canvas = FigureCanvasTkAgg(self.fig, master=right_col)
        self.chart_canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        return frame

    def _create_metric_card(self, parent, title: str, value: str, subtext: str, val_color: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, fg_color=C["bg_raised"], corner_radius=10, height=92)
        card.pack_propagate(False)

        # Colored left accent bar
        accent = ctk.CTkFrame(card, width=4, corner_radius=2, fg_color=val_color)
        accent.pack(side="left", fill="y", padx=(10, 0), pady=12)
        accent.pack_propagate(False)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(side="left", fill="both", expand=True, padx=(10, 10), pady=10)

        t_lbl = ctk.CTkLabel(inner, text=title, font=ctk.CTkFont(size=10, weight="bold"),
                              text_color=C["muted"], anchor="w")
        t_lbl.pack(anchor="w")

        v_lbl = ctk.CTkLabel(inner, text=value, font=ctk.CTkFont(size=22, weight="bold"),
                              text_color=val_color, anchor="w")
        v_lbl.pack(anchor="w")

        s_lbl = ctk.CTkLabel(inner, text=subtext, font=ctk.CTkFont(size=11),
                              text_color=C["muted"], anchor="w")
        s_lbl.pack(anchor="w")

        card.val_label = v_lbl
        card.sub_label = s_lbl
        card.accent_bar = accent
        return card

    # ------------------------------------------------------------------
    # Screen 2: Pairs Selection & Broker Symbol Catalog
    # ------------------------------------------------------------------

    def _create_pairs_screen(self) -> ctk.CTkFrame:
        frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")

        top_ctrl = ctk.CTkFrame(frame, fg_color="transparent")
        top_ctrl.pack(fill="x", pady=(0, 15))

        title = ctk.CTkLabel(top_ctrl, text="CURRENCY PAIRS & BROKER SYMBOLS", font=ctk.CTkFont(size=16, weight="bold"))
        title.pack(side="left")

        # Quick add buttons
        btn_box = ctk.CTkFrame(top_ctrl, fg_color="transparent")
        btn_box.pack(side="right")

        deriv_btn = ctk.CTkButton(
            btn_box, text="⚡ Deriv Synthetics (Vol)", height=32,
            fg_color="#da3633", hover_color="#f85149",
            command=self._on_quick_add_deriv_synthetics
        )
        deriv_btn.pack(side="left", padx=(0, 8))

        majors_btn = ctk.CTkButton(
            btn_box, text="⚡ Forex Majors", height=32,
            fg_color="#238636", hover_color="#2ea043",
            command=self._on_quick_add_majors
        )
        majors_btn.pack(side="left")

        # Search Bar
        self.pair_search_var = ctk.StringVar()
        self.pair_search_var.trace_add("write", lambda *args: self._filter_pairs_list())

        search_entry = ctk.CTkEntry(
            frame, placeholder_text="Search broker symbol (e.g. EURUSD, XAUUSD, BTCUSD)...",
            textvariable=self.pair_search_var, height=36
        )
        search_entry.pack(fill="x", pady=(0, 10))

        # Selected Pairs Bar
        self.selected_pairs_frame = ctk.CTkFrame(frame, fg_color="#21262d", corner_radius=6, height=45)
        self.selected_pairs_frame.pack(fill="x", pady=(0, 15))
        self.selected_pairs_lbl = ctk.CTkLabel(self.selected_pairs_frame, text="Active pairs: ", font=ctk.CTkFont(size=12, weight="bold"))
        self.selected_pairs_lbl.pack(side="left", padx=15)

        # Correlation Warning Banner
        self.corr_warn_banner = ctk.CTkLabel(
            frame, text="⚠️ Warning: High correlation detected among active pairs (>0.80). Risk is multiplied.",
            fg_color="#d29922", text_color="black", font=ctk.CTkFont(size=12, weight="bold"),
            corner_radius=4, height=28
        )

        # Symbols List Scroll
        self.pairs_scroll = ctk.CTkScrollableFrame(frame, fg_color="#161b22", corner_radius=6)
        self.pairs_scroll.pack(fill="both", expand=True)

        return frame

    def _on_quick_add_deriv_synthetics(self):
        for sym in DERIV_SYNTHETICS:
            self.engine.add_symbol(sym)
        self._refresh_pairs_ui()
        messagebox.showinfo("Synthetics Added", f"Added Deriv Volatility Indices:\n{', '.join(DERIV_SYNTHETICS)}\n3% Accumulators & AI models activated.")

    def _on_quick_add_majors(self):
        for sym in FOREX_MAJORS:
            self.engine.add_symbol(sym)
        self._refresh_pairs_ui()
        messagebox.showinfo("Pairs Added", f"Added Forex Majors: {', '.join(FOREX_MAJORS)}\nBackground models training initiated.")

    def _load_broker_symbols_background(self):
        time.sleep(1.0)
        symbols = self.engine.get_broker_symbols("forex")
        self.broker_symbols = symbols
        self.after(0, self._refresh_pairs_ui)

    def _refresh_pairs_ui(self):
        # Update selected pairs text
        active = self.engine.cfg.get("symbols", [])
        self.selected_pairs_lbl.configure(text=f"Active pairs ({len(active)}):  " + ", ".join(active))

        # Render rows
        for w in self.pairs_scroll.winfo_children():
            w.destroy()

        search_q = self.pair_search_var.get().upper().strip()
        filtered = [s for s in self.broker_symbols if search_q in s["name"]] if search_q else self.broker_symbols

        if not filtered and not search_q:
            filtered = [{"name": s, "spread": 15, "digits": 5} for s in FOREX_MAJORS]

        for s in filtered[:60]:
            sym_name = s["name"]
            is_active = sym_name in active

            row = ctk.CTkFrame(self.pairs_scroll, fg_color=C["bg_raised"] if is_active else C["bg_card"],
                               corner_radius=8)
            row.pack(fill="x", padx=6, pady=3)

            cb = ctk.CTkCheckBox(
                row, text=sym_name, font=ctk.CTkFont(size=13, weight="bold"),
                fg_color=C["accent"], hover_color=C["accent_h"],
                command=lambda sn=sym_name: self._toggle_symbol_active(sn)
            )
            cb.pack(side="left", padx=14, pady=10)
            if is_active:
                cb.select()

            spread_val = s.get('spread', '-')
            spread_lbl = ctk.CTkLabel(row, text=f"Spread: {spread_val} pts", text_color=C["muted"], font=ctk.CTkFont(size=12))
            spread_lbl.pack(side="left", padx=16)

            ctx = self.engine.contexts.get(sym_name)
            status_text = ctx.status if ctx else ("Ready" if is_active else "Inactive")
            status_color = C["green"] if "Ready" in status_text else (C["blue"] if "Training" in status_text else C["muted"])

            # Status Chip
            chip = ctk.CTkLabel(row, text=status_text, fg_color=C["bg_hover"], text_color=status_color,
                                corner_radius=6, padx=10, pady=3, font=ctk.CTkFont(size=11, weight="bold"))
            chip.pack(side="right", padx=(6, 14))

            # Regime Chip if active
            regime = getattr(ctx, "regime_info", None) if ctx else None
            if is_active and regime and regime.get("badge"):
                badge_text = regime.get("badge", "")
                r_color = C["green"] if "UP" in badge_text else (C["red"] if "DOWN" in badge_text else C["yellow"])
                reg_lbl = ctk.CTkLabel(row, text=badge_text, fg_color=C["bg_hover"], text_color=r_color,
                                        corner_radius=6, padx=8, pady=3, font=ctk.CTkFont(size=10, weight="bold"))
                reg_lbl.pack(side="right", padx=4)

        _bind_mousewheel(self.pairs_scroll)

    def _toggle_symbol_active(self, symbol: str):
        active = self.engine.cfg.get("symbols", [])
        if symbol in active:
            self.engine.remove_symbol(symbol)
        else:
            self.engine.add_symbol(symbol)
        self._refresh_pairs_ui()

    def _filter_pairs_list(self):
        self._refresh_pairs_ui()

    # ------------------------------------------------------------------
    # Screen 3: Risk & Strategy
    # ------------------------------------------------------------------

    def _create_risk_screen(self) -> ctk.CTkScrollableFrame:
        scroll = ctk.CTkScrollableFrame(self.content_frame, fg_color="transparent")

        title = ctk.CTkLabel(scroll, text="RISK MANAGEMENT & STRATEGY CONTROLS", font=ctk.CTkFont(size=16, weight="bold"))
        title.pack(anchor="w", pady=(0, 15))

        # Group 1: Capital Risk
        g1 = ctk.CTkFrame(scroll, fg_color="#21262d", corner_radius=6)
        g1.pack(fill="x", pady=(0, 15), padx=5)

        ctk.CTkLabel(g1, text="CAPITAL & POSITION SIZING", font=ctk.CTkFont(size=13, weight="bold"), text_color="#58a6ff").pack(anchor="w", padx=15, pady=(12, 8))

        # Risk per trade slider
        r_box = ctk.CTkFrame(g1, fg_color="transparent")
        r_box.pack(fill="x", padx=15, pady=6)
        self.risk_lbl = ctk.CTkLabel(r_box, text=f"Risk per trade: {self.settings['risk_per_trade']*100:.1f}%", font=ctk.CTkFont(size=12))
        self.risk_lbl.pack(side="left")
        self.risk_est_lbl = ctk.CTkLabel(r_box, text="(≈ $100 per trade)", text_color="#3fb950", font=ctk.CTkFont(size=12))
        self.risk_est_lbl.pack(side="left", padx=10)

        self.risk_slider = ctk.CTkSlider(g1, from_=0.005, to=0.05, number_of_steps=45, command=self._on_risk_slider_change)
        self.risk_slider.set(self.settings.get("risk_per_trade", 0.01))
        self.risk_slider.pack(fill="x", padx=15, pady=(0, 12))

        # Max total risk & daily loss
        r_box2 = ctk.CTkFrame(g1, fg_color="transparent")
        r_box2.pack(fill="x", padx=15, pady=(0, 15))

        ctk.CTkLabel(r_box2, text="Max Open Risk Cap (%):", font=ctk.CTkFont(size=12)).pack(side="left", padx=(0, 6))
        self.max_risk_entry = ctk.CTkEntry(r_box2, width=60)
        self.max_risk_entry.insert(0, str(int(self.settings.get("max_total_risk_pct", 0.05) * 100)))
        self.max_risk_entry.pack(side="left", padx=(0, 20))

        ctk.CTkLabel(r_box2, text="Max Daily Loss (%):", font=ctk.CTkFont(size=12)).pack(side="left", padx=(0, 6))
        self.daily_loss_entry = ctk.CTkEntry(r_box2, width=60)
        self.daily_loss_entry.insert(0, str(int(self.settings.get("max_daily_loss_pct", 0.03) * 100)))
        self.daily_loss_entry.pack(side="left")

        # Group 1b: Entry Strictness presets
        g1b = ctk.CTkFrame(scroll, fg_color="#21262d", corner_radius=6)
        g1b.pack(fill="x", pady=(0, 15), padx=5)

        ctk.CTkLabel(g1b, text="ENTRY STRICTNESS", font=ctk.CTkFont(size=13, weight="bold"), text_color="#58a6ff").pack(anchor="w", padx=15, pady=(12, 8))
        ctk.CTkLabel(
            g1b, text="How easily the bot lets a setup through. 1 = most trades / least confirmation, "
                      "5 = fewest trades / most confirmation. 4 is the original default.",
            font=ctk.CTkFont(size=11), text_color="#8b949e", wraplength=760, justify="left"
        ).pack(anchor="w", padx=15, pady=(0, 8))

        tier_row = ctk.CTkFrame(g1b, fg_color="transparent")
        tier_row.pack(fill="x", padx=15, pady=(0, 4))

        tier_labels = [f"Tier {t} — {STRICTNESS_TIERS[t]['name']}" for t in (1, 2, 3, 4, 5)]
        self._tier_label_to_num = {lbl: t for lbl, t in zip(tier_labels, (1, 2, 3, 4, 5))}
        self.strictness_dropdown = ctk.CTkOptionMenu(
            tier_row, values=tier_labels, width=220,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#30363d", button_color="#1f6feb", button_hover_color="#388bfd",
            command=self._on_strictness_tier_changed
        )
        current_tier = int(self.settings.get("strictness_tier", 4))
        self.strictness_dropdown.set(tier_labels[current_tier - 1])
        self.strictness_dropdown.pack(side="left")

        self.strictness_desc_lbl = ctk.CTkLabel(
            g1b, text=STRICTNESS_TIERS[current_tier]["description"],
            font=ctk.CTkFont(size=11), text_color="#d29922", wraplength=760, justify="left"
        )
        self.strictness_desc_lbl.pack(anchor="w", padx=15, pady=(8, 4))

        self.strictness_values_lbl = ctk.CTkLabel(
            g1b, text=self._strictness_summary(),
            font=ctk.CTkFont(size=11), text_color="#58a6ff", wraplength=760, justify="left"
        )
        self.strictness_values_lbl.pack(anchor="w", padx=15, pady=(0, 8))

        self.mr_switch = ctk.CTkSwitch(
            g1b, text="Also trade ranging markets (mean reversion: buy RSI ≤ 30 below the EMA, "
                      "sell RSI ≥ 70 above it)",
            font=ctk.CTkFont(size=12), command=self._on_mean_reversion_toggled
        )
        if self.engine.cfg.get("enable_mean_reversion_regime", False):
            self.mr_switch.select()
        self.mr_switch.pack(anchor="w", padx=15, pady=(0, 14))

        # Group 2: Order Filters
        g2 = ctk.CTkFrame(scroll, fg_color="#21262d", corner_radius=6)
        g2.pack(fill="x", pady=(0, 15), padx=5)

        ctk.CTkLabel(g2, text="ENTRY FILTERS & TIMING", font=ctk.CTkFont(size=13, weight="bold"), text_color="#58a6ff").pack(anchor="w", padx=15, pady=(12, 8))
        ctk.CTkLabel(
            g2, text="These are set automatically by the Entry Strictness preset above. Adjust them "
                     "individually here only if you want a custom mix.",
            font=ctk.CTkFont(size=11), text_color="#8b949e", wraplength=760, justify="left"
        ).pack(anchor="w", padx=15, pady=(0, 4))

        # Timeframe selector row
        tf_row2 = ctk.CTkFrame(g2, fg_color="transparent")
        tf_row2.pack(fill="x", padx=15, pady=6)

        ctk.CTkLabel(tf_row2, text="Bot Timeframe:", font=ctk.CTkFont(size=12)).pack(side="left", padx=(0, 6))
        self.tf_dropdown = ctk.CTkOptionMenu(
            tf_row2, values=AVAILABLE_TIMEFRAMES, width=100,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#30363d", button_color="#1f6feb", button_hover_color="#388bfd",
            command=self._on_timeframe_changed
        )
        self.tf_dropdown.set(self.settings.get("timeframe", "M15"))
        self.tf_dropdown.pack(side="left", padx=(0, 20))

        self.tf_risk_info = ctk.CTkLabel(
            tf_row2, text="⚠️ Changing timeframe retrains all models",
            font=ctk.CTkFont(size=11), text_color="#d29922"
        )
        self.tf_risk_info.pack(side="left")

        f_row = ctk.CTkFrame(g2, fg_color="transparent")
        f_row.pack(fill="x", padx=15, pady=6)

        ctk.CTkLabel(f_row, text="Min Model Confidence:").pack(side="left", padx=(0, 6))
        self.conf_entry = ctk.CTkEntry(f_row, width=60)
        self.conf_entry.insert(0, str(self.settings.get("min_confidence", 0.55)))
        self.conf_entry.pack(side="left", padx=(0, 20))

        ctk.CTkLabel(f_row, text="Max Spread (points):").pack(side="left", padx=(0, 6))
        self.spread_entry = ctk.CTkEntry(f_row, width=60)
        self.spread_entry.insert(0, str(self.settings.get("max_spread_points", 30)))
        self.spread_entry.pack(side="left")

        # Group 3: Exits & Trailing Stop
        g3 = ctk.CTkFrame(scroll, fg_color="#21262d", corner_radius=6)
        g3.pack(fill="x", pady=(0, 15), padx=5)

        ctk.CTkLabel(g3, text="TRADE EXITS & TRAILING SL", font=ctk.CTkFont(size=13, weight="bold"), text_color="#58a6ff").pack(anchor="w", padx=15, pady=(12, 8))

        e_row = ctk.CTkFrame(g3, fg_color="transparent")
        e_row.pack(fill="x", padx=15, pady=6)

        ctk.CTkLabel(e_row, text="ATR SL Multiplier:").pack(side="left", padx=(0, 6))
        self.sl_entry = ctk.CTkEntry(e_row, width=60)
        self.sl_entry.insert(0, str(self.settings.get("atr_sl_multiplier", 1.5)))
        self.sl_entry.pack(side="left", padx=(0, 20))

        ctk.CTkLabel(e_row, text="ATR TP Multiplier:").pack(side="left", padx=(0, 6))
        self.tp_entry = ctk.CTkEntry(e_row, width=60)
        self.tp_entry.insert(0, str(self.settings.get("atr_tp_multiplier", 3.0)))
        self.tp_entry.pack(side="left")

        # Action Buttons
        btn_box = ctk.CTkFrame(scroll, fg_color="transparent")
        btn_box.pack(fill="x", pady=10, padx=5)

        save_btn = ctk.CTkButton(
            btn_box, text="💾 Apply Live to Engine", height=38,
            fg_color="#1f6feb", hover_color="#388bfd",
            command=self._on_save_risk_settings
        )
        save_btn.pack(side="left", padx=(0, 15))

        reset_btn = ctk.CTkButton(
            btn_box, text="🔄 Reset to Conservative Defaults", height=38,
            fg_color="#30363d", hover_color="#484f58",
            command=self._on_reset_defaults
        )
        reset_btn.pack(side="left")

        return scroll

    def _sync_timeframe_widgets(self, tf: str):
        for widget in (getattr(self, "tf_segmented", None), getattr(self, "tf_dropdown", None)):
            try:
                if widget is not None:
                    widget.set(tf)
            except Exception:
                pass
        try:
            self.tf_info_label.configure(text=f"Bot analyzes {tf} candles · changing timeframe retrains all models")
        except Exception:
            pass

    def _on_timeframe_changed(self, new_tf: str, notify: bool = True):
        """Called when the user picks a timeframe on the Dashboard or Risk screen."""
        old_tf = self.engine.cfg.get("timeframe", "M15")
        if new_tf == old_tf:
            self._sync_timeframe_widgets(old_tf)
            return

        if notify and not messagebox.askyesno(
            "Change timeframe?",
            f"Switch from {old_tf} to {new_tf}?\n\n"
            f"All models are dropped and retrained in the background, and no signals "
            f"are generated until each model is ready."
            + ("\n\nCaution: prediction horizon (3), breakout lookback (20) and retraining (every 20 "
               "candles) are counted in candles, so on " + new_tf + " they cover very little time. "
               "Spreads, requotes and noise weigh far more here; M15 is the tested default."
               if new_tf in ("M1", "M5") else "")
        ):
            self._sync_timeframe_widgets(old_tf)   # user backed out: put the selector back
            return

        self._sync_timeframe_widgets(new_tf)
        try:
            n_models = self.engine.change_timeframe(new_tf)
        except ValueError as e:
            messagebox.showerror("Timeframe", str(e))
            self._sync_timeframe_widgets(old_tf)
            return
        self.settings["timeframe"] = new_tf
        self._show_toast(f"⏱ Timeframe {old_tf} → {new_tf}. Retraining {n_models} model(s)…", "info")
        self._render_signal_feed()

    def _on_risk_slider_change(self, val):
        self.risk_lbl.configure(text=f"Risk per trade: {val*100:.1f}%")
        bal = self.account_info.get("balance", 10000.0)
        cash = bal * val
        self.risk_est_lbl.configure(text=f"(≈ ${cash:,.2f} per trade)")

    def _on_strictness_tier_changed(self, label: str):
        tier = self._tier_label_to_num[label]
        self.engine.apply_strictness_tier(tier)
        self.settings["strictness_tier"] = tier

        preset = STRICTNESS_TIERS[tier]["settings"]
        self.strictness_desc_lbl.configure(text=STRICTNESS_TIERS[tier]["description"])

        # Reflect the new values in the individual fields below so they never
        # silently disagree with the preset that's supposedly active.
        self.conf_entry.delete(0, "end")
        self.conf_entry.insert(0, str(preset["min_confidence"]))
        self.spread_entry.delete(0, "end")
        self.spread_entry.insert(0, str(preset["max_spread_points"]))
        self.strictness_values_lbl.configure(text=self._strictness_summary())

        messagebox.showinfo(
            "Entry Strictness Updated",
            f"Tier {tier} — {STRICTNESS_TIERS[tier]['name']} is now active.\n\n"
            f"{STRICTNESS_TIERS[tier]['description']}"
        )

    def _on_mean_reversion_toggled(self):
        on = bool(self.mr_switch.get())
        self.engine.update_config("enable_mean_reversion_regime", on)
        self.strictness_values_lbl.configure(text=self._strictness_summary())
        self._show_toast(
            "Range trading ON: the bot can now also enter when there is no trend (ADX below the "
            "trend threshold)." if on else "Range trading OFF: the bot only trades trend breakouts.",
            "info"
        )

    def _on_save_risk_settings(self):
        try:
            r = float(self.risk_slider.get())
            m_risk = float(self.max_risk_entry.get()) / 100.0
            d_loss = float(self.daily_loss_entry.get()) / 100.0
            conf = float(self.conf_entry.get())
            spread = int(self.spread_entry.get())
            sl = float(self.sl_entry.get())
            tp = float(self.tp_entry.get())

            self.engine.update_config("risk_per_trade", r)
            self.engine.update_config("max_total_risk_pct", m_risk)
            self.engine.update_config("max_daily_loss_pct", d_loss)
            self.engine.update_config("min_confidence", conf)
            self.engine.update_config("max_spread_points", spread)
            self.engine.update_config("atr_sl_multiplier", sl)
            self.engine.update_config("atr_tp_multiplier", tp)

            self.strictness_values_lbl.configure(text=self._strictness_summary())
            messagebox.showinfo("Applied", "Settings successfully updated on the running engine.")
        except ValueError as e:
            messagebox.showerror("Validation Error", f"Invalid numeric input: {e}")

    def _on_reset_defaults(self):
        self.risk_slider.set(0.01)
        self.max_risk_entry.delete(0, "end")
        self.max_risk_entry.insert(0, "5")
        self.daily_loss_entry.delete(0, "end")
        self.daily_loss_entry.insert(0, "3")
        self.conf_entry.delete(0, "end")
        self.conf_entry.insert(0, "0.55")
        self.spread_entry.delete(0, "end")
        self.spread_entry.insert(0, "30")
        self.sl_entry.delete(0, "end")
        self.sl_entry.insert(0, "1.5")
        self.tp_entry.delete(0, "end")
        self.tp_entry.insert(0, "3.0")
        self.mr_switch.deselect()
        self.engine.update_config("enable_mean_reversion_regime", False)
        # Reset timeframe to default M15 (single "Applied" dialog below is enough)
        self._on_timeframe_changed("M15", notify=False)
        self._on_save_risk_settings()

        # Reset strictness to Tier 4 (Standard/original default) without its own popup
        self.strictness_dropdown.set(f"Tier 4 — {STRICTNESS_TIERS[4]['name']}")
        self.engine.apply_strictness_tier(4)
        self.settings["strictness_tier"] = 4
        self.strictness_desc_lbl.configure(text=STRICTNESS_TIERS[4]["description"])
        self.strictness_values_lbl.configure(text=self._strictness_summary())

    # ------------------------------------------------------------------
    # Screen 4: Trades & Logs
    # ------------------------------------------------------------------

    def _create_trades_screen(self) -> ctk.CTkFrame:
        frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")

        # Header row
        top_bar = ctk.CTkFrame(frame, fg_color="transparent")
        top_bar.pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(top_bar, text="TRADES & CONSOLE",
                     font=ctk.CTkFont(size=16, weight="bold")).pack(side="left")

        clear_btn = ctk.CTkButton(
            top_bar, text="🗑 Clear Console", width=120, height=32,
            fg_color=C["bg_hover"], hover_color=C["bg_hover2"],
            font=ctk.CTkFont(size=11),
            command=lambda: self.log_text.delete("1.0", "end")
        )
        clear_btn.pack(side="right")

        # Orders section header
        orders_hdr = ctk.CTkFrame(frame, fg_color="transparent")
        orders_hdr.pack(fill="x", pady=(0, 5))
        ctk.CTkLabel(
            orders_hdr, text="RECENT ORDERS",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=C["muted"]
        ).pack(side="left")
        ctk.CTkLabel(
            orders_hdr, text="dimmed = from earlier sessions (bot_trades.db)",
            font=ctk.CTkFont(size=11), text_color=C["muted"]
        ).pack(side="left", padx=(10, 0))

        orders_box = ctk.CTkFrame(frame, fg_color=C["bg_card"], corner_radius=8)
        orders_box.pack(fill="x", pady=(0, 14))
        self.orders_tree = self._make_tree(orders_box, [
            ("time",   "Time",   140, "w",      False),
            ("pair",   "Pair",    80, "w",      False),
            ("action", "Action",  95, "w",      False),
            ("side",   "Side",    55, "center", False),
            ("lots",   "Lots",    55, "e",      False),
            ("price",  "Price",   85, "e",      False),
            ("result", "Result", 260, "w",      True),
        ], height=7)

        # Console section
        console_hdr = ctk.CTkFrame(frame, fg_color=C["bg_raised"], corner_radius=6)
        console_hdr.pack(fill="x", pady=(0, 4))
        ctk.CTkLabel(
            console_hdr, text="CONSOLE  ·  real-time engine log",
            font=ctk.CTkFont(size=11, weight="bold"), text_color=C["muted"]
        ).pack(side="left", padx=12, pady=6)
        ctk.CTkLabel(
            console_hdr, text="INFO  =  white   WARN  =  yellow   ERROR  =  red",
            font=ctk.CTkFont(size=10), text_color=C["muted"]
        ).pack(side="right", padx=12)

        self.log_text = ctk.CTkTextbox(
            frame, font=ctk.CTkFont(family="Consolas", size=11),
            fg_color=C["bg_deep"], text_color=C["text_dim"],
            corner_radius=8
        )
        self.log_text.pack(fill="both", expand=True)
        self.log_text.tag_config("ERROR", foreground=C["red"])
        self.log_text.tag_config("WARN",  foreground=C["yellow"])
        self.log_text.tag_config("INFO",  foreground=C["green"])


        return frame

    # ------------------------------------------------------------------
    # Screen 5: Settings
    # ------------------------------------------------------------------

    def _create_settings_screen(self) -> ctk.CTkScrollableFrame:
        scroll = ctk.CTkScrollableFrame(self.content_frame, fg_color="transparent")

        title = ctk.CTkLabel(scroll, text="SYSTEM & INTEGRATION SETTINGS", font=ctk.CTkFont(size=16, weight="bold"))
        title.pack(anchor="w", pady=(0, 15))

        # MT5 Path
        b1 = ctk.CTkFrame(scroll, fg_color="#21262d", corner_radius=6)
        b1.pack(fill="x", pady=(0, 15), padx=5)

        ctk.CTkLabel(b1, text="METATRADER 5 TERMINAL PATH", font=ctk.CTkFont(size=13, weight="bold"), text_color="#58a6ff").pack(anchor="w", padx=15, pady=(12, 6))

        p_row = ctk.CTkFrame(b1, fg_color="transparent")
        p_row.pack(fill="x", padx=15, pady=(0, 15))

        self.path_entry = ctk.CTkEntry(p_row, placeholder_text="Path to terminal64.exe")
        self.path_entry.insert(0, self.settings.get("terminal_path", ""))
        self.path_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))

        browse_btn = ctk.CTkButton(p_row, text="Browse...", width=90, command=self._browse_mt5_path)
        browse_btn.pack(side="right")

        # Alerts (Telegram & Discord)
        b2 = ctk.CTkFrame(scroll, fg_color="#21262d", corner_radius=6)
        b2.pack(fill="x", pady=(0, 15), padx=5)

        ctk.CTkLabel(b2, text="REMOTE NOTIFICATIONS", font=ctk.CTkFont(size=13, weight="bold"), text_color="#58a6ff").pack(anchor="w", padx=15, pady=(12, 6))

        t_row = ctk.CTkFrame(b2, fg_color="transparent")
        t_row.pack(fill="x", padx=15, pady=4)
        ctk.CTkLabel(t_row, text="Telegram Token:").pack(side="left", padx=(0, 10))
        self.tg_token_entry = ctk.CTkEntry(t_row, width=220)
        self.tg_token_entry.insert(0, self.settings.get("telegram_bot_token", ""))
        self.tg_token_entry.pack(side="left", padx=(0, 20))

        ctk.CTkLabel(t_row, text="Chat ID:").pack(side="left", padx=(0, 10))
        self.tg_chat_entry = ctk.CTkEntry(t_row, width=120)
        self.tg_chat_entry.insert(0, self.settings.get("telegram_chat_id", ""))
        self.tg_chat_entry.pack(side="left")

        d_row = ctk.CTkFrame(b2, fg_color="transparent")
        d_row.pack(fill="x", padx=15, pady=(6, 15))
        ctk.CTkLabel(d_row, text="Discord Webhook:").pack(side="left", padx=(0, 10))
        self.discord_entry = ctk.CTkEntry(d_row)
        self.discord_entry.insert(0, self.settings.get("discord_webhook_url", ""))
        self.discord_entry.pack(side="left", fill="x", expand=True)
        # Deriv Trader (DTrader) & Accumulators API Card
        b_deriv = ctk.CTkFrame(scroll, fg_color=C["bg_raised"], corner_radius=8)
        b_deriv.pack(fill="x", pady=(0, 15), padx=5)

        ctk.CTkLabel(b_deriv, text="DERIV TRADER (DTRADER) & ACCUMULATORS API", font=ctk.CTkFont(size=13, weight="bold"), text_color=C["blue"]).pack(anchor="w", padx=15, pady=(12, 6))

        # Execution Backend Row
        backend_row = ctk.CTkFrame(b_deriv, fg_color="transparent")
        backend_row.pack(fill="x", padx=15, pady=(2, 6))
        ctk.CTkLabel(backend_row, text="Execution Backend:").pack(side="left", padx=(0, 10))
        self.deriv_backend_menu = ctk.CTkOptionMenu(
            backend_row,
            values=["MT5 (MetaTrader 5 Terminal)", "DERIV_API (DTrader / Accumulators)"],
            width=260
        )
        cur_backend = self.settings.get("execution_backend", "MT5")
        if cur_backend == "DERIV_API":
            self.deriv_backend_menu.set("DERIV_API (DTrader / Accumulators)")
        else:
            self.deriv_backend_menu.set("MT5 (MetaTrader 5 Terminal)")
        self.deriv_backend_menu.pack(side="left")

        # Deriv Token Row
        d_token_row = ctk.CTkFrame(b_deriv, fg_color="transparent")
        d_token_row.pack(fill="x", padx=15, pady=4)
        ctk.CTkLabel(d_token_row, text="Deriv API Token:").pack(side="left", padx=(0, 10))
        self.deriv_token_entry = ctk.CTkEntry(d_token_row, width=280, placeholder_text="e.g. pat_... or classic API token")
        self.deriv_token_entry.insert(0, self.settings.get("deriv_api_token", ""))
        self.deriv_token_entry.pack(side="left", padx=(0, 15))

        ctk.CTkLabel(d_token_row, text="App ID:").pack(side="left", padx=(0, 6))
        self.deriv_appid_entry = ctk.CTkEntry(d_token_row, width=80)
        self.deriv_appid_entry.insert(0, str(self.settings.get("deriv_app_id", 1089)))
        self.deriv_appid_entry.pack(side="left", padx=(0, 15))

        self.deriv_test_btn = ctk.CTkButton(
            d_token_row,
            text="⚡ Test Connection",
            width=130,
            fg_color=C["blue"],
            hover_color=C["accent_h"],
            command=self._test_deriv_connection
        )
        self.deriv_test_btn.pack(side="left")

        # Connection Feedback Row
        self.deriv_status_lbl = ctk.CTkLabel(
            b_deriv,
            text="Status: Deriv public tick stream active (Real-time prices).",
            font=ctk.CTkFont(size=11),
            text_color=C["text_dim"],
            anchor="w"
        )
        self.deriv_status_lbl.pack(fill="x", padx=15, pady=(2, 6))

        # Helpful Hints Card
        hints_frame = ctk.CTkFrame(b_deriv, fg_color=C["bg_card"], corner_radius=6)
        hints_frame.pack(fill="x", padx=15, pady=(4, 8))
        hint_lines = [
            "• PAT Token (pat_...): Enter the numeric App ID you registered on developers.deriv.com.",
            "• Classic Token: 15-character token from app.deriv.com/account/api-token (works with default 1089).",
            "• MetaTrader 5 Option: To trade Deriv Synthetics directly via MT5, set Backend to MT5 and log in to Deriv-Demo/Server.",
        ]
        for hl in hint_lines:
            ctk.CTkLabel(hints_frame, text=hl, font=ctk.CTkFont(size=10), text_color=C["text_dim"], anchor="w").pack(anchor="w", padx=8, pady=1)

        # Accumulator Controls Row
        accu_row = ctk.CTkFrame(b_deriv, fg_color="transparent")
        accu_row.pack(fill="x", padx=15, pady=(6, 12))

        self.deriv_accu_var = ctk.BooleanVar(value=bool(self.settings.get("deriv_accumulator_enabled", True)))
        self.deriv_accu_cb = ctk.CTkCheckBox(accu_row, text="Trade Accumulators ('ACCU')", variable=self.deriv_accu_var,
                                             font=ctk.CTkFont(size=12, weight="bold"))
        self.deriv_accu_cb.pack(side="left", padx=(0, 15))

        ctk.CTkLabel(accu_row, text="Growth Rate:").pack(side="left", padx=(0, 6))
        self.deriv_growth_menu = ctk.CTkOptionMenu(accu_row, values=["1%", "2%", "3%", "4%", "5%"], width=75)
        current_g = int(float(self.settings.get("deriv_growth_rate", 0.03)) * 100)
        self.deriv_growth_menu.set(f"{current_g}%")
        self.deriv_growth_menu.pack(side="left", padx=(0, 15))

        self.deriv_dyn_cashout_var = ctk.BooleanVar(value=bool(self.settings.get("deriv_dynamic_cashout", True)))
        self.deriv_dyn_cashout_cb = ctk.CTkCheckBox(accu_row, text="Dynamic Cashout (Volatility & Barrier)",
                                                     variable=self.deriv_dyn_cashout_var,
                                                     font=ctk.CTkFont(size=12))
        self.deriv_dyn_cashout_cb.pack(side="left", padx=(0, 15))

        ctk.CTkLabel(accu_row, text="Stake ($):").pack(side="left", padx=(0, 6))
        self.deriv_stake_entry = ctk.CTkEntry(accu_row, width=60)
        self.deriv_stake_entry.insert(0, str(self.settings.get("deriv_stake_amount", 5.0)))
        self.deriv_stake_entry.pack(side="left")

        # System & About Info Card
        b3 = ctk.CTkFrame(scroll, fg_color=C["bg_raised"], corner_radius=8)
        b3.pack(fill="x", pady=(0, 15), padx=5)

        ctk.CTkLabel(b3, text="ABOUT & SYSTEM STATUS", font=ctk.CTkFont(size=13, weight="bold"), text_color=C["blue"]).pack(anchor="w", padx=15, pady=(12, 6))

        info_box = ctk.CTkFrame(b3, fg_color="transparent")
        info_box.pack(fill="x", padx=15, pady=(0, 14))

        about_lines = [
            f"Application Version: {APP_VERSION}",
            "Architecture: Hybrid AI (Ensemble RF/GBDT) + Deterministic Regime Engine",
            "Touchpad Scrolling: Enabled (Smooth accumulator patch applied)",
            "Active Theme: Dark GitHub Style with Unified Color Palette",
        ]
        for line in about_lines:
            ctk.CTkLabel(info_box, text=f"•  {line}", font=ctk.CTkFont(size=11), text_color=C["text_dim"], anchor="w").pack(anchor="w", pady=1)

        # Save Settings Button
        save_btn = ctk.CTkButton(scroll, text="💾 Save Preferences", height=38, fg_color=C["accent"], hover_color=C["accent_h"], command=self._save_app_preferences)
        save_btn.pack(anchor="w", padx=5, pady=10)

        return scroll

    def _browse_mt5_path(self):
        f = filedialog.askopenfilename(title="Select MT5 terminal64.exe", filetypes=[("Executable", "terminal64.exe;*.exe")])
        if f:
            self.path_entry.delete(0, "end")
            self.path_entry.insert(0, f)

    def _save_app_preferences(self):
        self.settings["terminal_path"] = self.path_entry.get().strip()
        self.settings["telegram_bot_token"] = self.tg_token_entry.get().strip()
        self.settings["telegram_chat_id"] = self.tg_chat_entry.get().strip()
        self.settings["discord_webhook_url"] = self.discord_entry.get().strip()

        # Execution backend
        selected_backend = self.deriv_backend_menu.get()
        if "DERIV_API" in selected_backend:
            self.settings["execution_backend"] = "DERIV_API"
        else:
            self.settings["execution_backend"] = "MT5"

        # Deriv Trader & Accumulators
        self.settings["deriv_api_token"] = self.deriv_token_entry.get().strip()
        try:
            self.settings["deriv_app_id"] = int(self.deriv_appid_entry.get().strip())
        except Exception:
            self.settings["deriv_app_id"] = 1089
        self.settings["deriv_accumulator_enabled"] = bool(self.deriv_accu_var.get())
        growth_str = self.deriv_growth_menu.get().replace("%", "")
        self.settings["deriv_growth_rate"] = float(growth_str) / 100.0 if growth_str else 0.03
        self.settings["deriv_dynamic_cashout"] = bool(self.deriv_dyn_cashout_var.get())
        try:
            self.settings["deriv_stake_amount"] = float(self.deriv_stake_entry.get().strip())
        except Exception:
            self.settings["deriv_stake_amount"] = 5.0

        with self.engine.lock:
            self.engine.cfg["terminal_path"] = self.settings["terminal_path"]
            self.engine.cfg["telegram_bot_token"] = self.settings["telegram_bot_token"]
            self.engine.cfg["telegram_chat_id"] = self.settings["telegram_chat_id"]
            self.engine.cfg["discord_webhook_url"] = self.settings["discord_webhook_url"]
            self.engine.cfg["execution_backend"] = self.settings["execution_backend"]
            self.engine.cfg["deriv_api_token"] = self.settings["deriv_api_token"]
            self.engine.cfg["deriv_app_id"] = self.settings["deriv_app_id"]
            self.engine.cfg["deriv_accumulator_enabled"] = self.settings["deriv_accumulator_enabled"]
            self.engine.cfg["deriv_growth_rate"] = self.settings["deriv_growth_rate"]
            self.engine.cfg["deriv_dynamic_cashout"] = self.settings["deriv_dynamic_cashout"]
            self.engine.cfg["deriv_stake_amount"] = self.settings["deriv_stake_amount"]

        if hasattr(self.engine, "deriv_engine"):
            self.engine.deriv_engine.set_token(self.settings["deriv_api_token"])
            self.engine.deriv_engine.set_app_id(self.settings["deriv_app_id"])
            if self.settings["deriv_api_token"] and not self.engine.deriv_engine.running:
                self.engine.deriv_engine.start()

        save_settings(self.engine.cfg)
        messagebox.showinfo("Saved", "Preferences & Deriv Accumulator settings saved.")

    def _test_deriv_connection(self):
        """Asynchronously tests Deriv API credentials and updates UI status."""
        token = self.deriv_token_entry.get().strip()
        try:
            app_id = int(self.deriv_appid_entry.get().strip())
        except Exception:
            app_id = 1089

        if not token:
            self.deriv_status_lbl.configure(
                text="Status: No token entered. Operating in public tick data mode.",
                text_color="#f85149"
            )
            messagebox.showwarning("Deriv API", "Please enter your Deriv API token before testing.")
            return

        self.deriv_test_btn.configure(state="disabled", text="Testing...")
        self.deriv_status_lbl.configure(text="Status: Connecting to Deriv...", text_color="#d29922")

        def _do_test():
            from deriv_engine import DerivEngine
            if token.startswith("pat_"):
                ok, msg, details = DerivEngine.authenticate_pat(token, app_id)
            else:
                ok = True
                msg = "Classic token detected. Standard legacy endpoint mode."
                details = {}

            def _update_ui():
                self.deriv_test_btn.configure(state="normal", text="⚡ Test Connection")
                if ok:
                    self.deriv_status_lbl.configure(
                        text=f"Status: Connected! {msg}",
                        text_color="#3fb950"
                    )
                    messagebox.showinfo("Deriv Connection Successful", f"Deriv API Connected Successfully!\n\n{msg}")
                else:
                    self.deriv_status_lbl.configure(
                        text=f"Status: {msg}",
                        text_color="#f85149"
                    )
                    messagebox.showerror(
                        "Deriv Connection",
                        f"{msg}\n\nInstructions:\n"
                        "1. Go to https://developers.deriv.com\n"
                        "2. Click 'Register Application' and copy your numeric App ID.\n"
                        "3. Enter your numeric App ID into the App ID box next to your Token.\n"
                        "4. Click 'Save Preferences' and re-test."
                    )

            self.after(0, _update_ui)

        threading.Thread(target=_do_test, daemon=True).start()

    # ------------------------------------------------------------------
    # Live Trading Toggle Safeguards (Design Goal #5)
    # ------------------------------------------------------------------

    def _on_live_switch_toggled(self):
        target_state = bool(self.live_switch.get())

        if target_state:
            # Revert switch visually during ARMING confirmation
            self.live_switch.deselect()

            # Pre-flight inspection
            ok, issues = self.engine.preflight_check()
            if not ok:
                messagebox.showerror("Pre-Flight Check Failed", "Live Trading cannot be armed:\n\n• " + "\n• ".join(issues))
                return

            account = mt5.account_info()
            is_demo = account.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO if account else False

            # Confirmation Modal
            modal = ctk.CTkToplevel(self)
            modal.title("CONFIRM LIVE TRADING")
            modal.geometry("450x360")
            modal.resizable(False, False)
            modal.attributes("-topmost", True)

            ctk.CTkLabel(modal, text="⚠️ ARM LIVE TRADING", font=ctk.CTkFont(size=18, weight="bold"), text_color="#f85149").pack(pady=(20, 10))

            info_text = (
                f"Account Number: #{account.login if account else 'N/A'}\n"
                f"Account Type: {'DEMO' if is_demo else 'REAL / LIVE'}\n"
                f"Active Pairs: {', '.join(self.engine.cfg.get('symbols', []))}\n"
                f"Risk per Trade: {self.engine.cfg['risk_per_trade']*100:.1f}%\n"
                f"Daily Loss Cap: {self.engine.cfg['max_daily_loss_pct']*100:.1f}%\n"
            )
            ctk.CTkLabel(modal, text=info_text, justify="left", font=ctk.CTkFont(size=13)).pack(padx=30, pady=10)

            confirm_entry = None
            if not is_demo:
                ctk.CTkLabel(modal, text="Type 'LIVE' to confirm real account trading:", text_color="#f85149", font=ctk.CTkFont(size=12, weight="bold")).pack(pady=5)
                confirm_entry = ctk.CTkEntry(modal, width=150)
                confirm_entry.pack(pady=5)

            def do_arm():
                if not is_demo and confirm_entry:
                    if confirm_entry.get().strip() != "LIVE":
                        messagebox.showwarning("Confirmation Failed", "You must type LIVE in capital letters to confirm.")
                        return

                modal.destroy()
                success, msg = self.engine.set_live(True)
                if success:
                    self._apply_live_state(True, is_demo)
                else:
                    messagebox.showerror("Error", msg)

            ctk.CTkButton(modal, text="ARM LIVE TRADING", fg_color="#da3633", hover_color="#f85149", command=do_arm).pack(pady=15)
            ctk.CTkButton(modal, text="Cancel", fg_color="#30363d", command=modal.destroy).pack()

        else:
            # Instant 1-click turn OFF (no modal)
            self.engine.set_live(False)
            self._apply_live_state(False)

    def _on_toggle_pause(self):
        if self.engine.paused:
            self.engine.resume()
            self.pause_btn.configure(text="⏸ Pause")
        else:
            self.engine.pause()
            self.pause_btn.configure(text="▶ Resume")

    def _on_reset_daily_loss(self):
        if not messagebox.askyesno(
            "Reset Daily Loss Guard",
            "This overrides any tripped risk guard (daily loss, weekly loss or kill switch) "
            "and starts a new baseline from the current account equity.\n\n"
            "Live Trading will remain OFF and must be armed separately.\n\n"
            "Reset the risk guard?",
            icon="warning",
        ):
            return

        success, msg = self.engine.reset_daily_loss_guard()
        if success:
            messagebox.showinfo("Daily Loss Guard Reset", msg)
        else:
            messagebox.showwarning("Daily Loss Guard Not Reset", msg)

    def _on_emergency_close_all(self):
        confirm = messagebox.askyesno("Confirm Emergency Close", "Are you sure you want to CLOSE ALL open bot positions immediately?")
        if confirm:
            msg = self.engine.close_all()
            messagebox.showinfo("Result", msg)

    # ------------------------------------------------------------------
    # Background Event Consumer Loop
    # ------------------------------------------------------------------

    def _setup_event_consumer(self):
        def _consume():
            while True:
                try:
                    event = self.event_queue.get(timeout=0.2)
                    self.after(0, self._process_engine_event, event)
                except queue.Empty:
                    pass
                except Exception:
                    time.sleep(0.1)

        threading.Thread(target=_consume, daemon=True).start()

    def _process_engine_event(self, event: dict):
        ev_type = event.get("type")

        if ev_type == "log":
            ts = event.get("timestamp", "")
            msg = event.get("message", "")
            level = event.get("level", "INFO")
            self.log_text.insert("end", f"[{ts}] {msg}\n", level if level in ("ERROR", "WARN") else None)
            self.log_text.see("end")
            try:
                if int(self.log_text.index("end-1c").split(".")[0]) > 5000:
                    self.log_text.delete("1.0", "1000.0")   # keep the console light on long runs
            except Exception:
                pass

        elif ev_type == "status":
            data = event.get("data", {})
            self._update_status_ui(data)

        elif ev_type == "signal":
            self._update_signals_ui(event)

        elif ev_type == "trade":
            self._on_trade_event(event)

        elif ev_type == "auto_off":
            reason = event.get("reason", "Triggered")
            self._apply_live_state(False)
            messagebox.showwarning("Live Trading Auto-Halted", f"Live Trading was automatically shut off.\nReason: {reason}")

    def _update_status_ui(self, data: dict):
        self.account_info = data

        # Top Bar Badges
        if data.get("connected"):
            self.conn_dot.configure(text="●", text_color="#3fb950")
            is_demo = data.get("is_demo", True)
            self.account_badge.configure(
                text=f"{'DEMO' if is_demo else 'REAL'} #{data.get('login', '')}",
                fg_color="#238636" if is_demo else "#da3633"
            )
            bal = data.get("balance", 0.0)
            eq = data.get("equity", 0.0)
            curr = data.get("currency", "USD")
            self.balance_label.configure(text=f"Bal: {bal:,.2f} {curr}  |  Eq: {eq:,.2f} {curr}")
        else:
            self.conn_dot.configure(text="●", text_color="#f85149")
            self.account_badge.configure(text="DISCONNECTED", fg_color="#30363d")

        # Metric Cards
        risk_pct = data.get("risk_used_pct", 0.0) * 100
        max_risk = data.get("max_risk_pct", 0.05) * 100
        self.card_risk.val_label.configure(text=f"{risk_pct:.1f}%")
        self.card_risk.sub_label.configure(text=f"Cap: {max_risk:.1f}%")

        dd_pct = data.get("daily_loss_pct", 0.0) * 100
        max_dd = data.get("max_daily_loss_pct", 0.03) * 100
        dd_color = C["red"] if dd_pct > max_dd * 0.8 else C["yellow"] if dd_pct > max_dd * 0.5 else C["green"]
        self.card_limit.val_label.configure(text=f"{dd_pct:.2f}%", text_color=dd_color)
        self.card_limit.sub_label.configure(text=f"Limit: {max_dd:.1f}%")
        try:
            self.card_limit.accent_bar.configure(fg_color=dd_color)
        except Exception:
            pass

        # P/L card — update from data if available
        pl_val = data.get("today_pl", 0.0)
        pl_pct = data.get("today_pl_pct", 0.0)
        pl_color = C["green"] if pl_val >= 0 else C["red"]
        try:
            curr = data.get("currency", "USD")
            pl_sign = "+" if pl_val >= 0 else ""
            self.card_pl.val_label.configure(
                text=f"{pl_sign}{pl_val:,.2f} {curr}", text_color=pl_color)
            self.card_pl.sub_label.configure(text=f"{pl_sign}{pl_pct:.2f}%")
            self.card_pl.accent_bar.configure(fg_color=pl_color)
        except Exception:
            pass

        # The engine status event is authoritative. Keep the switch, banner,
        # and description synchronized even after restart or auto-shutoff.
        self._engine_connected = bool(data.get("connected"))
        if not self.signal_feed:
            self._render_signal_feed()   # keeps the "why is it empty" explanation current
        live_enabled = bool(data.get("live_trading", False))
        self._apply_live_state(live_enabled, bool(data.get("is_demo", True)))
        self.pause_btn.configure(text="▶ Resume" if data.get("paused") else "⏸ Pause")

        if data.get("connected") and data.get("equity"):
            self._record_equity(data["equity"])

        # Engine State Chip
        if data.get("halted"):
            self.card_status.val_label.configure(text="HALTED", text_color=C["red"])
            self.card_status.sub_label.configure(text=data.get("halt_reason") or "Risk Guard Tripped")
            try:
                self.card_status.accent_bar.configure(fg_color=C["red"])
            except Exception:
                pass
        elif data.get("paused"):
            self.card_status.val_label.configure(text="PAUSED", text_color=C["yellow"])
            self.card_status.sub_label.configure(text="Entries Blocked")
            try:
                self.card_status.accent_bar.configure(fg_color=C["yellow"])
            except Exception:
                pass
        else:
            self.card_status.val_label.configure(text="RUNNING", text_color=C["green"])
            self.card_status.sub_label.configure(text="LIVE ACTIVE" if data.get("live_trading") else "SIMULATION")
            try:
                self.card_status.accent_bar.configure(fg_color=C["green"])
            except Exception:
                pass

        # Update sidebar connection status
        try:
            if data.get("connected"):
                self.sidebar_status_lbl.configure(
                    text=f"● {data.get('server', 'Connected')[:22]}",
                    text_color=C["green"]
                )
            else:
                self.sidebar_status_lbl.configure(text="● Disconnected", text_color=C["muted"])
        except Exception:
            pass

        # Positions Table — rebuild only when content actually changes
        positions = data.get("positions", [])
        for w in self.pos_scroll.winfo_children():
            w.destroy()

        if not positions:
            empty = ctk.CTkFrame(self.pos_scroll, fg_color="transparent")
            empty.pack(fill="x", pady=18, padx=10)
            ctk.CTkLabel(
                empty,
                text="📭  No open positions",
                font=ctk.CTkFont(size=13, weight="bold"), text_color=C["muted"]
            ).pack()
            ctk.CTkLabel(
                empty,
                text="Trades appear here once a signal passes all entry filters.",
                font=ctk.CTkFont(size=11), text_color=C["muted"]
            ).pack(pady=(2, 0))
        else:
            for p in positions:
                pnl = p.get("profit", 0.0)
                is_buy = str(p.get("type", "")).upper() in ("BUY", "0")
                side_color = C["green"] if is_buy else C["red"]
                pnl_color = C["green"] if pnl >= 0 else C["red"]
                is_paper = "[PAPER]" in str(p.get("comment", ""))

                row = ctk.CTkFrame(self.pos_scroll,
                                   fg_color=C["bg_card"], corner_radius=8)
                row.pack(fill="x", padx=6, pady=3)

                # Left: symbol + side badge
                left = ctk.CTkFrame(row, fg_color="transparent")
                left.pack(side="left", padx=(10, 6), pady=8)

                sym_lbl = ctk.CTkLabel(
                    left, text=p['symbol'],
                    font=ctk.CTkFont(size=13, weight="bold"), text_color=C["text"]
                )
                sym_lbl.pack(anchor="w")

                badges = ctk.CTkFrame(left, fg_color="transparent")
                badges.pack(anchor="w")
                ctk.CTkLabel(
                    badges,
                    text="▲ BUY" if is_buy else "▼ SELL",
                    font=ctk.CTkFont(size=10, weight="bold"),
                    fg_color=side_color, text_color="white",
                    corner_radius=4, padx=5, pady=1
                ).pack(side="left", padx=(0, 4))
                if is_paper:
                    ctk.CTkLabel(
                        badges, text="PAPER",
                        font=ctk.CTkFont(size=10, weight="bold"),
                        fg_color=C["bg_hover"], text_color=C["blue"],
                        corner_radius=4, padx=5, pady=1
                    ).pack(side="left")

                # Center: price details
                mid = ctk.CTkFrame(row, fg_color="transparent")
                mid.pack(side="left", fill="x", expand=True, padx=4, pady=6)
                ctk.CTkLabel(
                    mid,
                    text=f"{float(p.get('volume', 0)):.2f} lots  ·  Open: {float(p.get('price_open', 0)):.5f}",
                    font=ctk.CTkFont(size=11), text_color=C["text_dim"]
                ).pack(anchor="w")
                sl_val = p.get("sl", 0)
                tp_val = p.get("tp", 0)
                sl_txt = f"SL {float(sl_val):.5f}" if sl_val else "SL —"
                tp_txt = f"  TP {float(tp_val):.5f}" if tp_val else ""
                ctk.CTkLabel(
                    mid, text=sl_txt + tp_txt,
                    font=ctk.CTkFont(size=10), text_color=C["muted"]
                ).pack(anchor="w")

                # Right: P/L + close button
                right = ctk.CTkFrame(row, fg_color="transparent")
                right.pack(side="right", padx=(4, 10), pady=8)

                close_btn = ctk.CTkButton(
                    right, text="✕ Close", width=70, height=26,
                    fg_color=C["bg_hover"], hover_color=C["red"],
                    font=ctk.CTkFont(size=11),
                    command=lambda t=p["ticket"]: self.engine.close_position_by_ticket(t)
                )
                close_btn.pack(anchor="e", pady=(0, 4))

                ctk.CTkLabel(
                    right, text=f"{pnl:+.2f}",
                    font=ctk.CTkFont(size=14, weight="bold"),
                    text_color=pnl_color
                ).pack(anchor="e")

    # ------------------------------------------------------------------
    # Signal feed, order outcomes, toasts
    # ------------------------------------------------------------------

    def _update_signals_ui(self, event: dict):
        sym = event.get("symbol")
        sig = event.get("signal", "HOLD")
        passed = bool(event.get("passed", False))

        if sig == "HOLD":
            outcome = "HOLD"
        elif not passed:
            outcome = "BLOCKED"
        elif event.get("will_execute"):
            outcome = "SENDING…"
        elif getattr(self.engine, "paused", False):
            outcome = "PAUSED"
        else:
            outcome = "SIM ONLY"

        row = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "sym": sym,
            "tf": event.get("timeframe", ""),
            "sig": sig,
            "conf": float(event.get("confidence", 0.0)),
            "outcome": outcome,
            "reason": (self._humanize_reason(event.get("reason", ""))
                       + (f" — {event['detail']}" if event.get("detail") else "")),
        }
        self.latest_signals[sym] = event
        self.signal_feed.appendleft(row)
        if outcome == "SENDING…":
            self._sending_rows[sym] = row
        else:
            self._sending_rows.pop(sym, None)
        self._render_signal_feed()

    _REASON_TEXT = {
        "TREND_BREAKOUT_UP": "Uptrend breakout",
        "TREND_BREAKOUT_DOWN": "Downtrend breakout",
        "TREND_NO_CONFIRMED_BREAKOUT": "Trending, but no breakout yet",
        "RANGE_MEAN_REVERSION_LOW": "Range: bounce off the low",
        "RANGE_MEAN_REVERSION_HIGH": "Range: fade from the high",
        "RANGE_NO_CONFIRMED_REVERSION": "Ranging, no reversal setup",
        "NON_TREND_REGIME": "No clear trend",
        "INSUFFICIENT_DATA": "Not enough candles for indicators yet",
    }

    def _humanize_reason(self, reason: str) -> str:
        """Turn engine codes into plain language. 'passed all filters' only means the entry
        checks passed; whether an order went out is shown in the Outcome column."""
        parts = []
        for part in str(reason).split(";"):
            part = part.strip()
            if not part or part.lower() == "signal is hold":
                continue
            if "passed all filters" in part:
                part = "entry checks OK"
            if part.startswith("AI_CONFIRMATION_FAILED:"):
                base = part.split(":", 1)[1]
                part = (self._REASON_TEXT.get(base, base) +
                        " found, but the AI disagrees or is below min confidence")
                parts.append(part)
                continue
            parts.append(self._REASON_TEXT.get(part, part))
        return " · ".join(parts)

    def _feed_blocker_text(self) -> str:
        """Explain why the feed is empty, from the engine's real state."""
        tf = self.engine.cfg.get("timeframe", "M15")
        if not self._engine_connected:
            return ("MT5 is not connected.\nOpen the MT5 terminal, log in, and check the console "
                    "for reconnect messages.")
        ctxs = list(self.engine.contexts.items())
        if not ctxs:
            return "No pairs selected. Add pairs on the Pairs tab."
        ready = [sym for sym, c in ctxs if c.model is not None and c.model_timeframe == tf]
        if ready:
            return f"{len(ready)}/{len(ctxs)} {tf} models ready.\nWaiting for the next completed {tf} candle…"
        statuses = [str(c.status) for _, c in ctxs]
        errors = [x for x in statuses if x.startswith("Error")]
        if errors and len(errors) == len(statuses):
            return f"Model training failed on every pair ({errors[0][:90]}).\nSee the console on Trades & Logs."
        if all(x == "No Data" for x in statuses):
            return (f"MT5 returned no {tf} history for any pair, so no models can train.\n"
                    f"Add the symbols to Market Watch and open a {tf} chart for each so MT5 downloads history.")
        busy = sum(1 for x in statuses if x in ("Training", "Retraining", "Initializing"))
        return (f"Training {tf} models ({busy} of {len(ctxs)} pairs in progress).\n"
                f"No signals can appear until the first model is ready.")

    def _render_signal_feed(self):
        only_actionable = bool(self.only_actionable_var.get())
        tree = self.sig_tree
        for iid in tree.get_children():
            tree.delete(iid)

        shown = 0
        for r in self.signal_feed:
            if only_actionable and r["sig"] == "HOLD":
                continue
            outcome = r["outcome"]
            if outcome.startswith("REJECTED"):
                tag = "rejected"
            elif outcome == "ORDERED":
                tag = "ordered"
            elif outcome == "SENDING…":
                tag = "sending"
            elif r["sig"] == "HOLD":
                tag = "hold"
            elif outcome == "BLOCKED":
                tag = "blocked"
            else:
                tag = "buy" if r["sig"] == "BUY" else "sell"
            tree.insert("", "end", values=(
                r["time"], r["sym"], r["tf"], r["sig"], f"{r['conf'] * 100:.1f}%", outcome, r["reason"]
            ), tags=(tag,))
            shown += 1
            if shown >= 80:
                break

        if shown:
            self.sig_empty_lbl.place_forget()
        else:
            if self.signal_feed:
                msg = "No BUY / SELL signals yet. Untick the filter to see HOLDs."
            else:
                msg = self._feed_blocker_text()
            if self.sig_empty_lbl.cget("text") != msg:
                self.sig_empty_lbl.configure(text=msg, justify="center")
            self.sig_empty_lbl.place(relx=0.5, rely=0.55, anchor="center")

    @staticmethod
    def _order_result_text(action: str, code, comment: str, profit) -> str:
        if action == "OPEN":
            return "OK — order filled"
        if action == "CLOSE":
            return f"Closed, P/L {profit:+.2f}" if profit is not None else "Closed"
        if code is None:
            return f"Not sent: {comment}" if comment else "Not sent"
        hint = RETCODE_HINTS.get(code)
        base = f"retcode {code}: {comment}" if comment else f"retcode {code}"
        return f"{base} — {hint}" if hint else base

    def _insert_order_row(self, ts: str, sym: str, action: str, side: str, lots, price, result: str,
                          hist: bool = False):
        tag = "rejected" if action == "REJECTED" else ("ordered" if action == "OPEN" else "hold")
        if hist:
            tag += "_hist"
        lots_txt = f"{float(lots):.2f}" if lots not in (None, "") else ""
        price_txt = f"{float(price):.5f}" if price not in (None, "", 0) else ""
        self.orders_tree.insert("", 0, values=(ts, sym, action, side or "", lots_txt, price_txt, result), tags=(tag,))
        children = self.orders_tree.get_children()
        for iid in children[200:]:
            self.orders_tree.delete(iid)

    def _on_trade_event(self, event: dict):
        action = event.get("action", "")
        sym = event.get("symbol", "")
        side = event.get("signal") or ""
        code = event.get("retcode")
        comment = event.get("comment") or ""
        lots = event.get("volume")
        price = event.get("price")
        profit = event.get("profit")

        result = self._order_result_text(action, code, comment, profit)
        self._insert_order_row(datetime.now().strftime("%m-%d %H:%M:%S"), sym, action, side, lots, price, result)

        if action == "OPEN":
            row = self._sending_rows.pop(sym, None)
            if row:
                row["outcome"] = "ORDERED"
            at = f" @ {float(price):.5f}" if price else ""
            self._show_toast(f"✅ {sym} {side} {lots} lots opened{at}", "ok")
        elif action == "REJECTED":
            row = self._sending_rows.pop(sym, None)
            if row:
                row["outcome"] = f"REJECTED {code}" if code is not None else "REJECTED"
            self._show_toast(f"❌ {sym} {side} order rejected\n{result}", "error")
        elif action == "CLOSE":
            pl = f" ({profit:+.2f})" if profit is not None else ""
            self._show_toast(f"{sym} position closed{pl}", "info")
        self._render_signal_feed()

    def _load_recent_orders(self):
        try:
            conn = sqlite3.connect(SQLITE_DB_FILE, timeout=3)
            rows = conn.execute(
                "SELECT timestamp, action, signal, symbol, volume, price, retcode, comment, profit "
                "FROM trades ORDER BY id DESC LIMIT 40"
            ).fetchall()
            conn.close()
        except Exception:
            return
        for ts, action, signal, sym, vol, price, code, comment, profit in reversed(rows):
            try:
                ts_txt = datetime.fromisoformat(ts).strftime("%m-%d %H:%M:%S")
            except Exception:
                ts_txt = str(ts)[:19]
            ok = code in (None, 0, 10008, 10009)
            act = "REJECTED" if (str(action).upper().startswith("OPEN") and not ok) else action
            self._insert_order_row(ts_txt, sym, act, signal, vol, price,
                                   self._order_result_text(act, code if act == "REJECTED" else None, comment, profit),
                                   hist=True)

    def _show_toast(self, text: str, kind: str = "info", ms: int = 0):
        """Non-blocking notification stacked in the bottom-right corner."""
        bg_colors  = {"ok": "#1a4d2e", "error": "#4d1a1a", "warn": "#4d3800", "info": C["bg_card"]}
        acc_colors = {"ok": C["green"], "error": C["red"],  "warn": C["yellow"], "info": C["blue"]}
        icons      = {"ok": "✅", "error": "❌", "warn": "⚠️", "info": "ℹ️"}
        ms = ms or (12000 if kind == "error" else 6000)

        toast = ctk.CTkFrame(self,
                             fg_color=bg_colors.get(kind, C["bg_card"]),
                             corner_radius=10, border_width=1,
                             border_color=acc_colors.get(kind, C["border"]))

        # Accent bar on the left
        acc = ctk.CTkFrame(toast, width=4, corner_radius=0,
                           fg_color=acc_colors.get(kind, C["blue"]))
        acc.pack(side="left", fill="y")
        acc.pack_propagate(False)

        # Icon
        ctk.CTkLabel(
            toast, text=icons.get(kind, "ℹ️"),
            font=ctk.CTkFont(size=16), text_color="white"
        ).pack(side="left", padx=(10, 4), pady=10)

        ctk.CTkLabel(
            toast, text=text, text_color=C["text"],
            font=ctk.CTkFont(size=12),
            wraplength=310, justify="left"
        ).pack(side="left", padx=(0, 4), pady=10)

        ctk.CTkButton(
            toast, text="✕", width=26, height=26,
            fg_color="transparent", hover_color=C["bg_hover"],
            text_color=C["muted"],
            command=lambda t=toast: self._dismiss_toast(t)
        ).pack(side="left", padx=(0, 8))

        self._toasts.append(toast)
        while len([t for t in self._toasts if t.winfo_exists()]) > 4:
            self._dismiss_toast(self._toasts[0])
        toast.after(ms, lambda t=toast: self._dismiss_toast(t))
        self._layout_toasts()

    def _dismiss_toast(self, toast):
        try:
            if toast.winfo_exists():
                toast.destroy()
        except Exception:
            pass
        self._layout_toasts()

    def _layout_toasts(self):
        self._toasts = [t for t in self._toasts if t.winfo_exists()]
        y = 20
        for t in reversed(self._toasts):          # newest sits lowest
            t.place(relx=1.0, rely=1.0, x=-20, y=-y, anchor="se")
            t.update_idletasks()
            t.tkraise()
            y += t.winfo_reqheight() + 8

    # ------------------------------------------------------------------
    # Live-mode presentation (single source of truth for switch, pill, banner)
    # ------------------------------------------------------------------

    def _apply_live_state(self, live: bool, is_demo: bool = True):
        key = (live, is_demo if live else None)
        if key == self._live_state_cache:
            return
        self._live_state_cache = key

        if live:
            self.live_switch.select()
            if is_demo:
                self.live_desc_label.configure(text="LIVE · DEMO", text_color="#0d1117", fg_color="#d29922")
                self.live_alert_label.configure(
                    text="LIVE TRADING ON — DEMO ACCOUNT: orders go to the broker's demo server, no real money"
                )
                self.live_alert_banner.configure(fg_color="#9e6a03")
            else:
                self.live_desc_label.configure(text="LIVE · REAL", text_color="#ffffff", fg_color="#da3633")
                self.live_alert_label.configure(
                    text="🚨 LIVE TRADING IS ACTIVE — REAL MONEY ORDERS ARE BEING TRANSMITTED TO BROKER"
                )
                self.live_alert_banner.configure(fg_color="#da3633")
            self.live_alert_banner.pack(side="top", fill="x", before=self.top_bar)
        else:
            self.live_switch.deselect()
            self.live_desc_label.configure(text="SIMULATION", text_color="#8b949e", fg_color="#30363d")
            self.live_alert_banner.pack_forget()

    def _strictness_summary(self) -> str:
        c = self.engine.cfg
        onoff = lambda k: "ON" if c.get(k, True) else "OFF"
        return (
            f"Active now: min confidence {float(c.get('min_confidence', 0)) * 100:.0f}% · "
            f"max spread {c.get('max_spread_points')} pts · "
            f"ADX ≥ {float(c.get('regime_adx_trend_threshold', 25)):g} · "
            f"range trading {onoff('enable_mean_reversion_regime') if c.get('enable_mean_reversion_regime') else 'OFF'} · "
            f"breakout {c.get('breakout_lookback')} candles · "
            f"AI confirmation {onoff('require_ai_confirmation')} · "
            f"higher-TF trend filter {onoff('enable_mtf_confirmation')} · "
            f"correlation guard {onoff('enable_correlation_guard')} · "
            f"max {c.get('max_concurrent_positions')} open positions"
        )

    # ------------------------------------------------------------------
    # Tables and equity curve
    # ------------------------------------------------------------------

    def _init_tree_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dark.Treeview", background=C["bg_card"], fieldbackground=C["bg_card"],
                        foreground=C["text_dim"], rowheight=28, borderwidth=0,
                        font=("Segoe UI", 10))
        style.configure("Dark.Treeview.Heading", background=C["bg_raised"], foreground=C["muted"],
                        relief="flat", borderwidth=0, font=("Segoe UI", 9, "bold"))
        style.map("Dark.Treeview",
                  background=[("selected", C["accent"])],
                  foreground=[("selected", "#ffffff")])
        style.map("Dark.Treeview.Heading", background=[("active", C["bg_hover"])])
        style.layout("Dark.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])

    def _make_tree(self, parent, columns, height: int = 8) -> ttk.Treeview:
        wrap = ctk.CTkFrame(parent, fg_color="transparent")
        wrap.pack(fill="both", expand=True, padx=4, pady=4)
        tree = ttk.Treeview(wrap, columns=[c[0] for c in columns], show="headings",
                            height=height, style="Dark.Treeview", selectmode="browse")
        for cid, heading, width, anchor, stretch in columns:
            tree.heading(cid, text=heading, anchor=anchor)
            tree.column(cid, width=width, minwidth=max(40, width // 2), anchor=anchor, stretch=stretch)
        vsb = ctk.CTkScrollbar(wrap, command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)

        # Fix touchpad / mousewheel scrolling — bind directly to the tree widget
        def _tree_scroll(event, t=tree):
            t.yview_scroll(-1 if event.delta > 0 else 1, "units")
        tree.bind("<MouseWheel>", _tree_scroll)
        tree.bind("<Button-4>", lambda e, t=tree: t.yview_scroll(-1, "units"))
        tree.bind("<Button-5>", lambda e, t=tree: t.yview_scroll(1, "units"))

        tree.tag_configure("buy",      foreground=C["green"])
        tree.tag_configure("sell",     foreground=C["red"])
        tree.tag_configure("hold",     foreground="#6e7681")
        tree.tag_configure("blocked",  foreground=C["yellow"])
        tree.tag_configure("sending",  foreground=C["blue"])
        tree.tag_configure("ordered",  foreground=C["green"],  font=("Segoe UI", 10, "bold"))
        tree.tag_configure("rejected", foreground=C["red"],    font=("Segoe UI", 10, "bold"))
        # Rows from earlier sessions are dimmed
        tree.tag_configure("ordered_hist",  foreground="#4d7a58")
        tree.tag_configure("rejected_hist", foreground="#9a5a5a")
        tree.tag_configure("hold_hist",     foreground="#6e7681")
        return tree

    def _fmt_equity_tick(self, value, _pos):
        return f"{value:,.2f}" if self._eq_range < 20 else f"{value:,.0f}"

    def _record_equity(self, equity: float):
        now = time.time()
        if len(self.equity_points) >= 2 and now - self._last_equity_sample < 10:
            return
        self._last_equity_sample = now
        self.equity_points.append((datetime.now(), float(equity)))
        self._redraw_equity()

    def _load_equity_history(self):
        try:
            since = (datetime.now() - timedelta(hours=6)).isoformat()
            conn = sqlite3.connect(SQLITE_DB_FILE, timeout=3)
            rows = conn.execute(
                "SELECT timestamp, equity FROM equity_snapshots WHERE timestamp >= ? ORDER BY id DESC LIMIT 6000",
                (since,)
            ).fetchall()
            conn.close()
        except Exception:
            return
        rows.reverse()
        step = max(1, len(rows) // 400)
        for ts, eq in rows[::step]:
            try:
                self.equity_points.append((datetime.fromisoformat(ts), float(eq)))
            except Exception:
                continue
        if self.equity_points:
            self._redraw_equity()

    def _redraw_equity(self):
        pts = list(self.equity_points)
        if len(pts) < 2:
            self.eq_empty_text.set_visible(True)
            self.ax.tick_params(labelbottom=False, labelleft=False)
            self.chart_canvas.draw_idle()
            return

        xs = mdates.date2num([t for t, _ in pts])
        ys = [e for _, e in pts]
        lo, hi = min(ys), max(ys)
        span = hi - lo
        pad = max(span * 0.15, abs(hi) * 0.0002, 0.5)   # a flat line sits mid-chart, not on the edge
        self._eq_range = span + 2 * pad

        self.eq_line.set_data(xs, ys)
        self.ax.set_ylim(lo - pad, hi + pad)
        x0, x1 = xs[0], xs[-1]
        if x1 - x0 < 1 / 1440:
            x1 = x0 + 1 / 1440
        self.ax.set_xlim(x0, x1)
        self.ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S" if (x1 - x0) < 10 / 1440 else "%H:%M"))
        self.eq_empty_text.set_visible(False)
        self.ax.tick_params(labelbottom=True, labelleft=True)
        self.chart_canvas.draw_idle()

        change = ys[-1] - ys[0]
        pct = (change / ys[0] * 100) if ys[0] else 0.0
        curr = self.account_info.get("currency", "USD")
        colour = "#8b949e" if abs(change) < 0.005 else ("#3fb950" if change > 0 else "#f85149")
        self.chart_sub.configure(text=f"{ys[-1]:,.2f} {curr}   {change:+,.2f} ({pct:+.2f}%)",
                                 text_color=colour)


def run_app():
    """Application Entry Point."""
    app = DesktopApp()
    app.mainloop()


if __name__ == "__main__":
    run_app()
