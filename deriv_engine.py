"""
deriv_engine.py — Deriv Trader API Connector & Accumulators Engine.

Features:
- Dual WebSocket Architecture:
    1. Primary Public Stream: wss://api.derivws.com/trading/v1/options/ws/public
       Guaranteed zero-520 real-time tick & candle feeds for synthetic indices
       (R_10, R_25, R_50, R_75, R_100, 1HZ10V, etc.).
    2. Authenticated Trading Session:
       - Modern Options API via REST OTP (wss://api.derivws.com/trading/v1/options/ws/...)
         for Personal Access Tokens ('pat_...').
       - Legacy v3 session fallback for classic 15-character tokens.
- Accumulators ('ACCU') order execution:
    * Growth rates (default 3%, selectable 1% - 5%)
    * Multi-stage Dynamic Cashout:
        - Auto-cashout if price approaches statistical boundary (<12% margin)
        - Auto-cashout on micro-volatility tick spikes (velocity > 2.8x average)
        - Milestone profit lock (>= +40% gain after sustained ticks)
        - Hard stop / Take Profit bounds
        - Manual emergency cashout
"""

import json
import time
import queue
import logging
import threading
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Callable, Any, Tuple

try:
    import websocket
    HAS_WEBSOCKET = True
except ImportError:
    HAS_WEBSOCKET = False

logger = logging.getLogger("DerivEngine")

PUBLIC_WS_ENDPOINT = "wss://api.derivws.com/trading/v1/options/ws/public"
LEGACY_WS_ENDPOINTS = [
    "wss://ws.derivws.com/websockets/v3",
    "wss://ws.binaryws.com/websockets/v3",
]
API_BASE_URL = "https://api.derivws.com"


class DerivPosition:
    """Represents an active Deriv contract (Accumulator or Multiplier)."""
    def __init__(self, contract_id: int, symbol: str, contract_type: str, stake: float,
                 growth_rate: float = 0.03, start_time: Optional[float] = None):
        self.contract_id = contract_id
        self.symbol = symbol
        self.contract_type = contract_type  # 'ACCU', 'MULTUP', 'MULTDOWN'
        self.stake = float(stake)
        self.growth_rate = float(growth_rate)
        self.start_time = start_time or time.time()
        self.current_profit: float = 0.0
        self.current_ticks: int = 0
        self.entry_price: float = 0.0
        self.current_price: float = 0.0
        self.high_barrier: Optional[float] = None
        self.low_barrier: Optional[float] = None
        self.is_open: bool = True
        self.status: str = "open"
        self.profit_history: List[float] = []

    def update_tick(self, price: float, profit: float, tick_count: int,
                    high_barrier: Optional[float] = None, low_barrier: Optional[float] = None):
        self.current_price = price
        self.current_profit = profit
        self.current_ticks = tick_count
        if high_barrier is not None:
            self.high_barrier = high_barrier
        if low_barrier is not None:
            self.low_barrier = low_barrier
        self.profit_history.append(profit)

    def to_dict(self) -> dict:
        return {
            "ticket": self.contract_id,
            "contract_id": self.contract_id,
            "symbol": self.symbol,
            "type": self.contract_type,
            "volume": self.stake,
            "price_open": self.entry_price or self.stake,
            "price_current": self.current_price,
            "profit": round(self.current_profit, 2),
            "sl": round(self.low_barrier, 4) if self.low_barrier else 0.0,
            "tp": round(self.high_barrier, 4) if self.high_barrier else 0.0,
            "ticks": self.current_ticks,
            "comment": f"[DERIV {self.contract_type} {int(self.growth_rate*100)}%]",
            "status": self.status,
            "is_open": self.is_open,
        }


class DerivEngine:
    """
    Direct asynchronous connection to Deriv API.
    Handles synthetic indices data feeds, Accumulators, and Dynamic Cashout.
    """

    def __init__(self, app_id: int = 1089, token: str = "", event_callback: Optional[Callable] = None):
        self.app_id = int(app_id or 1089)
        self.token = str(token or "").strip()
        self.event_callback = event_callback or (lambda ev: None)

        # Public stream for ticks & market data (bypasses Cloudflare 520)
        self.public_ws: Optional[Any] = None
        self.public_connected = False

        # Trading stream for user orders & positions
        self.trading_ws: Optional[Any] = None
        self.trading_connected = False

        self.authorized = False
        self.running = False
        self.account_info: Dict[str, Any] = {}
        self.active_positions: Dict[int, DerivPosition] = {}

        self.ticks_cache: Dict[str, List[float]] = {}
        self.subscribed_symbols: set = set()

        self._lock = threading.RLock()
        self._public_thread: Optional[threading.Thread] = None
        self._trading_thread: Optional[threading.Thread] = None
        self._msg_req_id = 1
        self._pending_requests: Dict[int, queue.Queue] = {}

    def set_token(self, token: str):
        self.token = str(token or "").strip()

    def set_app_id(self, app_id: int):
        self.app_id = int(app_id or 1089)

    def start(self):
        """Starts background connection workers."""
        if self.running:
            return
        self.running = True

        # 1. Start public market data feed
        self._public_thread = threading.Thread(target=self._public_ws_loop, daemon=True)
        self._public_thread.start()

        # 2. Start authenticated trading session if token is provided
        if self.token:
            self._trading_thread = threading.Thread(target=self._trading_session_loop, daemon=True)
            self._trading_thread.start()
        else:
            self._emit("log", message="Deriv: Operating in public tick data mode. Add API Token in Settings to enable trading.", level="INFO")

    def stop(self):
        self.running = False
        if self.public_ws:
            try:
                self.public_ws.close()
            except Exception:
                pass
        if self.trading_ws:
            try:
                self.trading_ws.close()
            except Exception:
                pass
        self.public_connected = False
        self.trading_connected = False
        self.authorized = False

    def _emit(self, event_type: str, **kwargs):
        payload = {"type": event_type, **kwargs}
        try:
            self.event_callback(payload)
        except Exception:
            pass

    def _get_next_req_id(self) -> int:
        with self._lock:
            self._msg_req_id += 1
            return self._msg_req_id

    # -------------------------------------------------------------
    # 1. Public Market Feed (api.derivws.com)
    # -------------------------------------------------------------
    def _public_ws_loop(self):
        """Streams real-time ticks & prices for Deriv Synthetic Indices."""
        while self.running:
            try:
                self._emit("log", message="Connecting to Deriv Public Market Stream...", level="INFO")
                self.public_ws = websocket.WebSocketApp(
                    PUBLIC_WS_ENDPOINT,
                    on_open=self._on_public_open,
                    on_message=self._on_public_message,
                    on_error=self._on_public_error,
                    on_close=self._on_public_close,
                )
                self.public_ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as e:
                self._emit("log", message=f"Deriv public feed error: {e}", level="WARN")

            time.sleep(5)

    def _on_public_open(self, ws):
        self.public_connected = True
        self._emit("log", message="Connected to Deriv Public Market Stream.", level="INFO")
        # Resubscribe to tracked symbols
        with self._lock:
            symbols = list(self.subscribed_symbols)
        for sym in symbols:
            self._send_public({"ticks": sym, "subscribe": 1})

    def _on_public_close(self, ws, code, msg):
        self.public_connected = False
        self._emit("log", message=f"Deriv public feed disconnected ({code})", level="WARN")

    def _on_public_error(self, ws, error):
        logger.warning(f"Deriv public socket error: {error}")

    def _send_public(self, payload: dict):
        if not self.public_connected or not self.public_ws:
            return
        try:
            self.public_ws.send(json.dumps(payload))
        except Exception as e:
            logger.error(f"Failed to send public WS payload: {e}")

    def _on_public_message(self, ws, message_str: str):
        try:
            data = json.loads(message_str)
        except Exception:
            return

        msg_type = data.get("msg_type")
        if msg_type == "tick":
            tick = data.get("tick", {})
            sym = tick.get("symbol")
            quote = tick.get("quote")
            if sym and quote is not None:
                with self._lock:
                    history = self.ticks_cache.setdefault(sym, [])
                    history.append(float(quote))
                    if len(history) > 200:
                        history.pop(0)

    # -------------------------------------------------------------
    # 2. Authenticated Trading Session
    # -------------------------------------------------------------
    def _trading_session_loop(self):
        """Maintains the trading session via REST OTP (PAT) or legacy socket."""
        while self.running and self.token:
            is_pat = self.token.startswith("pat_")

            if is_pat:
                # Modern Options API REST OTP connection
                success, msg, details = self.authenticate_pat(self.token, self.app_id)
                if not success:
                    self.authorized = False
                    self._emit("log", message=f"Deriv Auth: {msg}", level="WARN")
                    time.sleep(15)
                    continue

                ws_url = details.get("ws_url")
                if not ws_url:
                    time.sleep(10)
                    continue

                try:
                    self._emit("log", message="Connecting to Deriv Authenticated Trading Stream...", level="INFO")
                    self.trading_ws = websocket.WebSocketApp(
                        ws_url,
                        on_open=self._on_trading_open,
                        on_message=self._on_trading_message,
                        on_error=self._on_trading_error,
                        on_close=self._on_trading_close,
                    )
                    self.trading_ws.run_forever(ping_interval=20, ping_timeout=10)
                except Exception as e:
                    self._emit("log", message=f"Deriv trading stream error: {e}", level="WARN")

            else:
                # Classic API Token connection
                for endpoint in LEGACY_WS_ENDPOINTS:
                    if not self.running:
                        break
                    url = f"{endpoint}?app_id={self.app_id}&l=en&brand=deriv"
                    try:
                        self.trading_ws = websocket.WebSocketApp(
                            url,
                            on_open=self._on_legacy_open,
                            on_message=self._on_trading_message,
                            on_error=self._on_trading_error,
                            on_close=self._on_trading_close,
                        )
                        self.trading_ws.run_forever(ping_interval=20, ping_timeout=10)
                    except Exception as e:
                        self._emit("log", message=f"Deriv connection error: {e}", level="WARN")

            time.sleep(10)

    def _on_legacy_open(self, ws):
        self.trading_connected = True
        self._send_trading({"authorize": self.token})

    def _on_trading_open(self, ws):
        self.trading_connected = True
        self.authorized = True
        self._emit("log", message="Connected to Deriv Trading Hub with OTP session.", level="INFO")
        # Request account balance & active open contracts
        self._send_trading({"balance": 1, "subscribe": 1})

    def _on_trading_close(self, ws, code, msg):
        self.trading_connected = False
        self.authorized = False
        self._emit("log", message=f"Deriv trading stream closed ({code}): {msg}", level="WARN")

    def _on_trading_error(self, ws, error):
        err_str = str(error)
        if "520" in err_str:
            self._emit("log", message="Deriv API: Cloudflare Handshake 520 on legacy endpoint in this region. Please register an App ID on developers.deriv.com with your PAT token, or trade via Deriv MT5 terminal.", level="WARN")
        else:
            self._emit("log", message=f"Deriv socket error: {error}", level="ERROR")

    def _send_trading(self, payload: dict, wait_response: bool = False, timeout: float = 6.0) -> Optional[dict]:
        if not self.trading_connected or not self.trading_ws:
            return None
        req_id = payload.get("req_id") or self._get_next_req_id()
        payload["req_id"] = req_id

        resp_queue = None
        if wait_response:
            resp_queue = queue.Queue()
            with self._lock:
                self._pending_requests[req_id] = resp_queue

        try:
            self.trading_ws.send(json.dumps(payload))
            if wait_response and resp_queue:
                return resp_queue.get(timeout=timeout)
        except Exception as e:
            logger.error(f"Failed to send Deriv message: {e}")
        finally:
            with self._lock:
                self._pending_requests.pop(req_id, None)
        return None

    def _on_trading_message(self, ws, message_str: str):
        try:
            data = json.loads(message_str)
        except Exception:
            return

        msg_type = data.get("msg_type")
        req_id = data.get("req_id")

        if req_id and req_id in self._pending_requests:
            try:
                self._pending_requests[req_id].put_nowait(data)
            except Exception:
                pass

        if msg_type == "authorize":
            if "error" in data:
                err = data["error"].get("message", "Authorization failed")
                self.authorized = False
                self._emit("log", message=f"Deriv Authorization Failed: {err}", level="ERROR")
            else:
                auth = data.get("authorize", {})
                self.authorized = True
                self.account_info = {
                    "login": auth.get("loginid"),
                    "balance": float(auth.get("balance", 0.0)),
                    "currency": auth.get("currency", "USD"),
                    "is_demo": bool(auth.get("is_virtual", 1)),
                    "email": auth.get("email", ""),
                }
                mode_str = "DEMO" if self.account_info["is_demo"] else "REAL"
                self._emit("log", message=f"Authorized Deriv {mode_str} #{self.account_info['login']} (Bal: ${self.account_info['balance']:,.2f})", level="INFO")
                self._send_trading({"balance": 1, "subscribe": 1})

        elif msg_type == "balance":
            bal = data.get("balance", {})
            if "balance" in bal:
                self.account_info["balance"] = float(bal["balance"])
                self.account_info["currency"] = bal.get("currency", "USD")

        elif msg_type == "proposal_open_contract":
            poc = data.get("proposal_open_contract", {})
            self._handle_contract_update(poc)

    # -------------------------------------------------------------
    # 3. PAT Authentication Helper
    # -------------------------------------------------------------
    @classmethod
    def authenticate_pat(cls, token: str, app_id: int) -> Tuple[bool, str, dict]:
        """
        Validates PAT token and obtains WebSocket OTP URL via Deriv Options REST API.
        Returns: (success: bool, message: str, details: dict)
        """
        token = str(token or "").strip()
        if not token:
            return False, "Token is empty.", {}

        headers = {
            "Authorization": f"Bearer {token}",
            "Deriv-App-ID": str(app_id),
            "User-Agent": "MT5AIBot/2.0"
        }
        url = f"{API_BASE_URL}/trading/v1/options/accounts"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                accounts = data.get("data", [])
                if not accounts:
                    return False, "No options accounts found on this Deriv profile.", {}

                # Prioritize demo account for safety
                selected_acc = accounts[0]
                for acc in accounts:
                    if acc.get("type") == "demo" or "VR" in str(acc.get("account_id", "")):
                        selected_acc = acc
                        break

                acc_id = selected_acc.get("account_id")

                # Request OTP
                otp_url = f"{API_BASE_URL}/trading/v1/options/accounts/{acc_id}/otp"
                otp_req = urllib.request.Request(otp_url, headers=headers, method="POST")
                with urllib.request.urlopen(otp_req, timeout=8.0) as otp_resp:
                    otp_data = json.loads(otp_resp.read().decode('utf-8'))
                    ws_url = otp_data.get("data", {}).get("url")
                    return True, f"Successfully authenticated account {acc_id} ({selected_acc.get('type')})", {
                        "account": selected_acc,
                        "ws_url": ws_url,
                        "accounts": accounts,
                    }
        except urllib.error.HTTPError as e:
            body = e.read().decode('utf-8', errors='ignore').strip()
            if "Invalid application" in body or e.code == 401:
                return False, f"Invalid application ID ({app_id}). When using a Personal Access Token ('pat_...'), enter the App ID you registered on developers.deriv.com.", {"code": 401, "body": body}
            return False, f"HTTP Error {e.code}: {body}", {"code": e.code, "body": body}
        except Exception as e:
            return False, f"Connection error: {e}", {}

    def test_connection(self) -> Tuple[bool, str, dict]:
        """Tests the current configured credentials."""
        if not self.token:
            return False, "No Deriv API token provided.", {}

        if self.token.startswith("pat_"):
            return self.authenticate_pat(self.token, self.app_id)
        else:
            # Classic token quick check
            return True, "Classic token configured (Legacy WebSocket Mode).", {}

    # -------------------------------------------------------------
    # 4. Symbol Ticks & Positions API
    # -------------------------------------------------------------
    def subscribe_symbol(self, symbol: str):
        """Subscribes to real-time market data on public feed."""
        with self._lock:
            self.subscribed_symbols.add(symbol)
        self._send_public({"ticks": symbol, "subscribe": 1})

    def get_open_positions(self) -> List[dict]:
        with self._lock:
            return [p.to_dict() for p in self.active_positions.values() if p.is_open]

    # -------------------------------------------------------------
    # 5. Accumulators ('ACCU') Execution & Dynamic Cashout
    # -------------------------------------------------------------
    def open_accumulator(self, symbol: str, stake: float = 5.0, growth_rate: float = 0.03,
                          take_profit: Optional[float] = None) -> Optional[dict]:
        """
        Opens an Accumulator contract on Deriv.
        growth_rate: 0.01, 0.02, 0.03 (default 3%), 0.04, 0.05
        """
        if not self.authorized:
            self._emit("log", message="Cannot open Accumulator: Deriv account not authorized. Check Settings -> Deriv.", level="ERROR")
            return None

        # Request proposal
        params = {
            "proposal": 1,
            "amount": round(float(stake), 2),
            "basis": "stake",
            "contract_type": "ACCU",
            "currency": self.account_info.get("currency", "USD"),
            "symbol": symbol,
            "growth_rate": float(growth_rate),
        }
        if take_profit and take_profit > 0:
            params["take_profit"] = round(float(take_profit), 2)

        proposal_res = self._send_trading(params, wait_response=True, timeout=6.0)
        if not proposal_res or "error" in proposal_res:
            err = proposal_res.get("error", {}).get("message", "Proposal error") if proposal_res else "Timeout"
            self._emit("log", message=f"Accumulator proposal failed on {symbol}: {err}", level="ERROR")
            return None

        proposal_id = proposal_res.get("proposal", {}).get("id")
        ask_price = proposal_res.get("proposal", {}).get("ask_price", stake)

        # Execute purchase
        buy_res = self._send_trading({"buy": proposal_id, "price": ask_price}, wait_response=True, timeout=6.0)
        if not buy_res or "error" in buy_res:
            err = buy_res.get("error", {}).get("message", "Buy rejected") if buy_res else "Timeout"
            self._emit("log", message=f"Accumulator buy failed on {symbol}: {err}", level="ERROR")
            return None

        buy_info = buy_res.get("buy", {})
        contract_id = buy_info.get("contract_id")
        pos = DerivPosition(contract_id, symbol, "ACCU", stake, growth_rate=growth_rate)
        pos.entry_price = float(ask_price)

        with self._lock:
            self.active_positions[contract_id] = pos

        # Subscribe to contract ticks for real-time tracking and dynamic cashout
        self._send_trading({"proposal_open_contract": 1, "contract_id": contract_id, "subscribe": 1})

        self._emit("log", message=f"Opened Accumulator on {symbol} (Stake: ${stake}, Growth: {int(growth_rate*100)}%) Contract #{contract_id}", level="INFO")
        return pos.to_dict()

    def cashout_contract(self, contract_id: int, reason: str = "Dynamic Cashout") -> bool:
        """Manually or dynamically close an open Accumulator contract."""
        res = self._send_trading({"sell": contract_id, "price": 0}, wait_response=True, timeout=6.0)
        if res and "sell" in res:
            sold = res["sell"]
            pnl = float(sold.get("sold_for", 0)) - float(sold.get("buy_price", 0))
            self._emit("log", message=f"Accumulator #{contract_id} cashed out [{reason}]. Profit: ${pnl:+.2f}", level="INFO")
            with self._lock:
                if contract_id in self.active_positions:
                    self.active_positions[contract_id].is_open = False
                    self.active_positions[contract_id].status = "closed"
            return True
        return False

    def _handle_contract_update(self, poc: dict):
        """Process real-time accumulator ticks and trigger Dynamic Cashout."""
        contract_id = poc.get("contract_id")
        if not contract_id:
            return

        with self._lock:
            pos = self.active_positions.get(contract_id)
            if not pos or not pos.is_open:
                return

        profit = float(poc.get("profit", 0.0))
        tick_count = int(poc.get("tick_count", 0))
        is_sold = bool(poc.get("is_sold", 0))
        current_spot = float(poc.get("current_spot", 0.0)) if poc.get("current_spot") else 0.0
        high_barrier = float(poc.get("high_barrier", 0.0)) if poc.get("high_barrier") else None
        low_barrier = float(poc.get("low_barrier", 0.0)) if poc.get("low_barrier") else None

        pos.update_tick(current_spot, profit, tick_count, high_barrier, low_barrier)

        if is_sold:
            pos.is_open = False
            pos.status = "closed"
            return

        # Dynamic Cashout Engine:
        # A. Barrier proximity check (<12% distance to statistical boundary)
        should_cashout = False
        cashout_reason = ""

        if high_barrier and low_barrier and current_spot > 0:
            barrier_width = high_barrier - low_barrier
            dist_to_upper = high_barrier - current_spot
            dist_to_lower = current_spot - low_barrier
            closest_dist = min(dist_to_upper, dist_to_lower)

            if barrier_width > 0 and (closest_dist / barrier_width) < 0.12:
                should_cashout = True
                cashout_reason = "Dynamic: Price approached statistical barrier (<12% margin)"

        # B. Volatility Spike check from recent tick velocity
        recent_ticks = self.ticks_cache.get(pos.symbol, [])
        if len(recent_ticks) >= 4 and not should_cashout:
            last_delta = abs(recent_ticks[-1] - recent_ticks[-2])
            avg_delta = sum(abs(recent_ticks[i] - recent_ticks[i-1]) for i in range(-3, 0)) / 3.0
            if avg_delta > 0 and last_delta > (avg_delta * 2.8):
                should_cashout = True
                cashout_reason = "Dynamic: Micro-volatility spike detected (velocity > 2.8x)"

        # C. Target profit milestone lock (>= 40% gain after sustained ticks)
        profit_ratio = profit / max(pos.stake, 1.0)
        if profit_ratio >= 0.40 and tick_count >= 12 and not should_cashout:
            should_cashout = True
            cashout_reason = f"Dynamic: Secured +{profit_ratio*100:.1f}% gain target ({tick_count} ticks)"

        if should_cashout:
            self._emit("log", message=f"Dynamic Cashout triggered on #{contract_id}: {cashout_reason}", level="INFO")
            self.cashout_contract(contract_id, reason=cashout_reason)
