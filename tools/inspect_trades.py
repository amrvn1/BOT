"""Read-only viewer for the bot's trade database.

Run:  python tools/inspect_trades.py            (shows the newest 40 rows)
      python tools/inspect_trades.py 200        (shows the newest 200 rows)

Use it to see exactly what is stored, with the raw action / retcode / comment values.
Nothing is modified or deleted.
"""
import os
import sqlite3
import sys

appdata = os.environ.get("APPDATA")
base = os.path.join(appdata, "MT5AIBot") if appdata else os.path.join(os.path.expanduser("~"), ".mt5aibot")
db = os.path.join(base, "bot_trades.db")
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 40

print("Database:", db)
if not os.path.isfile(db):
    sys.exit("No database file found.")

conn = sqlite3.connect(db)
rows = conn.execute(
    "SELECT id, timestamp, action, signal, symbol, volume, price, retcode, comment "
    "FROM trades ORDER BY id DESC LIMIT ?", (limit,)
).fetchall()
print(f"{'id':>5}  {'timestamp':<26} {'action':<12} {'side':<5} {'symbol':<8} {'lots':>6} {'price':>9} {'retcode':>7}  comment")
for r in rows:
    print(f"{r[0]:>5}  {str(r[1]):<26} {str(r[2]):<12} {str(r[3]):<5} {str(r[4]):<8} {r[5] or 0:>6.2f} {r[6] or 0:>9.5f} {str(r[7]):>7}  {r[8]}")
print(f"\n{len(rows)} row(s) shown. Total in table:", conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0])
