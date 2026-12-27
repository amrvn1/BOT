"""
build_exe.py — Automated build script to package MT5AIBot into a standalone Windows executable.

Usage:
    python build_exe.py
"""

import os
import sys
import subprocess

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def build():
    print("=" * 60)
    print("[*] PACKAGING MT5 AI BOT INTO STANDALONE WINDOWS EXECUTABLE")
    print("=" * 60)

    spec_file = "MT5AIBot.spec"
    if not os.path.isfile(spec_file):
        print(f"[ERROR] {spec_file} not found.")
        sys.exit(1)

    cmd = [sys.executable, "-m", "PyInstaller", spec_file, "--noconfirm", "--clean"]
    print(f"Running: {' '.join(cmd)}\n")

    result = subprocess.run(cmd)
    if result.returncode == 0:
        dist_dir = os.path.abspath(os.path.join("dist", "MT5AIBot_App"))
        print("\n" + "=" * 60)
        print("[SUCCESS] BUILD COMPLETE!")
        print(f"Executable output folder: {dist_dir}")
        print(f"Launch file: {os.path.join(dist_dir, 'MT5AIBot.exe')}")
        print("=" * 60)
    else:
        print("\n[ERROR] Build failed. Check the error log above.")


if __name__ == "__main__":
    build()
