"""
MT5AIBot.py — Single-Executable Entry Point for MT5 AI Bot.

Initializes Windows DPI awareness, configures UTF-8 encoding,
and launches the unified desktop station application.
"""

import sys
import os
import ctypes

# Force UTF-8 stream encoding
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Enable Windows High DPI scaling if available
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

from desktop_app import run_app


def main():
    try:
        run_app()
    except Exception as e:
        import traceback
        err_msg = f"Fatal Error: {e}\n\n{traceback.format_exc()}"
        print(err_msg)
        try:
            from tkinter import messagebox
            messagebox.showerror("MT5 AI Bot Crash", err_msg)
        except Exception:
            pass


if __name__ == "__main__":
    main()
