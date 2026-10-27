"""Alpaca Broker & Paper Simulation Execution Bridge.

Supports both:
1. Real / Paper Alpaca API v2 (via direct REST requests, zero external package dependencies).
2. Built-in Simulation Broker Engine (works out-of-the-box with zero credentials required).
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .jsonstore import atomic_write_json, read_json

logger = logging.getLogger(__name__)

SIM_ORDERS_PATH = Path(".data/paper_orders.json")


@dataclass
class BracketOrder:
    symbol: str
    qty: int
    side: str
    limit_price: float
    stop_loss_price: float
    take_profit_price: float
    take_profit_2: Optional[float] = None
    time_in_force: str = "day"
    setup_name: str = "Swing Setup"


class AlpacaExecutionBridge:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.api_key = getattr(config, "alpaca_api_key", "") or ""
        self.secret_key = getattr(config, "alpaca_secret_key", "") or ""
        self.base_url = getattr(config, "alpaca_base_url", "https://paper-api.alpaca.markets") or "https://paper-api.alpaca.markets"
        self.is_live = bool(self.api_key and self.secret_key and not getattr(config, "offline_mode", False))

    def _headers(self) -> Dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
            "Content-Type": "application/json",
            "User-Agent": "SwingTradePro/1.0",
        }

    def get_account(self) -> Dict[str, Any]:
        """Fetch account balance & buying power from Alpaca, or return paper simulation account."""
        if not self.is_live:
            # Paper simulation account
            orders = read_json(SIM_ORDERS_PATH, default=[])
            return {
                "id": "SIMULATED-PAPER-ACCOUNT",
                "status": "ACTIVE",
                "currency": "USD",
                "equity": "100000.00",
                "cash": "100000.00",
                "buying_power": "200000.00",
                "mode": "Simulation (Offline Paper Engine)",
                "open_orders_count": len([o for o in orders if o.get("status") == "accepted"]),
            }

        url = f"{self.base_url.rstrip('/')}/v2/account"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                data["mode"] = "Alpaca Paper / Live API"
                return data
        except Exception as exc:
            logger.warning("Alpaca account fetch failed: %s", exc)
            return {"error": str(exc), "mode": "Connection Error"}

    def submit_bracket_order(self, order: BracketOrder) -> Dict[str, Any]:
        """Submit a bracket order to Alpaca API or the built-in paper simulation engine."""
        logger.info("Submitting bracket order: %s", order)

        # ── 1. Live / Paper API Dispatch via REST ────────────────────────────
        if self.is_live:
            url = f"{self.base_url.rstrip('/')}/v2/orders"
            payload = {
                "symbol": order.symbol.upper(),
                "qty": str(order.qty),
                "side": order.side.lower(),
                "type": "limit",
                "time_in_force": order.time_in_force,
                "limit_price": str(round(order.limit_price, 2)),
                "order_class": "bracket",
                "take_profit": {
                    "limit_price": str(round(order.take_profit_price, 2)),
                },
                "stop_loss": {
                    "stop_price": str(round(order.stop_loss_price, 2)),
                },
            }
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    res["mode"] = "Alpaca API"
                    return res
            except urllib.error.HTTPError as http_err:
                err_content = http_err.read().decode("utf-8")
                logger.error("Alpaca API error %s: %s", http_err.code, err_content)
                return {"error": f"Alpaca HTTP {http_err.code}: {err_content}"}
            except Exception as exc:
                logger.error("Failed to connect to Alpaca API: %s", exc)
                return {"error": f"Alpaca connection failed: {exc}"}

        # ── 2. Paper Simulation Engine Dispatch (When no API keys) ────────────
        sim_id = f"sim-{int(time.time()*1000)%1000000:06d}"
        sim_record = {
            "id": sim_id,
            "client_order_id": f"cli-{sim_id}",
            "symbol": order.symbol.upper(),
            "qty": order.qty,
            "side": order.side.lower(),
            "type": "limit",
            "time_in_force": order.time_in_force,
            "limit_price": round(order.limit_price, 2),
            "stop_loss": round(order.stop_loss_price, 2),
            "take_profit_1": round(order.take_profit_price, 2),
            "take_profit_2": round(order.take_profit_2, 2) if order.take_profit_2 else None,
            "setup_name": order.setup_name,
            "status": "accepted",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "Simulation (Built-in Paper Engine)",
        }

        # Persist to simulation orders store
        try:
            orders = read_json(SIM_ORDERS_PATH, default=[])
            orders.append(sim_record)
            atomic_write_json(SIM_ORDERS_PATH, orders)
        except Exception as exc:
            logger.warning("Could not persist paper order: %s", exc)

        return sim_record
