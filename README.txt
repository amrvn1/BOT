MT5 AI Bot — Unified Desktop Station & Engine
=================================================

New Architecture:
-----------------
The bot has been unified into a single application where the GUI runs on the
main thread and communicates with an internal BotEngine worker thread over a
thread-safe event queue.

Files in this workspace:

  MT5AIBot.py         - Main application entrypoint. Double-click or run:
                        python MT5AIBot.py

  desktop_app.py      - Modern CustomTkinter desktop interface featuring:
                        • Startup checklist & MT5 terminal auto-detection
                        • Persistent Top Bar with Account Badge & Live/Sim Switch
                        • Dashboard with metrics, open positions, signal reasons,
                          and live Matplotlib Equity Curve
                        • Pairs Manager with broker symbol discovery & quick-add
                        • Risk & Strategy sliders with live risk-$ readout
                        • Real-time console logs and SQLite trade audit
                        • System tray minimization via pystray

  bot_engine.py       - Core decoupled, thread-safe trading engine running in a
                        worker thread. Zero UI code. Manages models, MT5 connection,
                        order execution, and safety auto-shutoff triggers.

  app_config.py       - Settings and state persistence located safely in
                        %APPDATA%\MT5AIBot\ to avoid permission errors.

  build_exe.py        - Build script to package the station into a standalone
                        Windows executable:
                        python build_exe.py

  test_bot_engine.py  - Unit test harness for BotEngine (preflight checks,
                        event streaming, live toggle guards, config updates).

  test_bot_logic.py   - Dry-run test harness for core trading decision logic.

  mt5_ai_bot_v5.py    - Standalone script version with 16 V6 features.
  mt5_bot_gui.py      - Classic Tkinter control panel.

Integrated Strategy:
--------------------
The desktop engine now applies a deterministic regime-aware gate before any
entry can reach the existing AI/risk/execution path:

  • Trend regime: ADX >= 25, EMA(21)/EMA(89) alignment, and a completed-bar
    20-bar breakout confirmation.
  • Range regime: mean reversion is disabled by default and must be explicitly
    enabled in settings after separate validation.
  • AI confirmation: enabled by default; the model direction and confidence
    must agree with the deterministic signal.
  • Safety: M15 is the supplied configuration default, live trading remains
    disabled on launch, and existing spread/session/daily-loss/cooldown/risk
    guards remain active.

The backtester applies the same trend-breakout gate and remains paper-only.
Breakout levels are shifted by one bar to prevent lookahead bias. Validate on
demo data with realistic spread/slippage before enabling any live setting.

Quick Start:
------------
1. Verify unit tests:
     python test_bot_engine.py
     python test_bot_logic.py

2. Run the Desktop Station:
     python MT5AIBot.py

3. Build the Windows Executable (.exe):
     python build_exe.py
   (Output located in dist\MT5AIBot\MT5AIBot.exe)
