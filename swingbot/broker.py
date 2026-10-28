"""Broker Execution Bridge: Alpaca API v2 REST and Local Paper Engine."""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from typing import Any, Dict
from .risk import OrderSpec
from .config import BotConfig

logger = logging.getLogger(__name__)


class BrokerBridge:
    """Universal execution bridge dispatching bracket orders to Alpaca or built-in Paper simulation."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.is_live = bool(config.alpaca_api_key and config.alpaca_secret_key)

    def _headers(self) -> Dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.config.alpaca_api_key,
            "APCA-API-SECRET-KEY": self.config.alpaca_secret_key,
            "Content-Type": "application/json",
        }

    def dispatch_bracket(self, order: OrderSpec) -> Dict[str, Any]:
        """Dispatch GTC bracket limit order."""
        if self.is_live:
            url = f"{self.config.alpaca_base_url.rstrip('/')}/v2/orders"
            payload = {
                "symbol": order.symbol.upper(),
                "qty": str(order.share_qty),
                "side": "buy",
                "type": "limit",
                "time_in_force": "gtc",
                "limit_price": str(round(order.entry_price, 2)),
                "order_class": "bracket",
                "take_profit": {
                    "limit_price": str(round(order.target_1, 2)),
                },
                "stop_loss": {
                    "stop_price": str(round(order.stop_price, 2)),
                },
            }
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return {
                        "id": data.get("id", "alpaca-ord"),
                        "status": data.get("status", "accepted"),
                        "mode": "Alpaca Live/Paper API",
                    }
            except Exception as exc:
                logger.error("Alpaca API order dispatch failed: %s", exc)
                return {"error": str(exc)}

        # Local Paper Simulation Dispatch
        sim_id = f"sim-{int(time.time()*1000)%1000000:06d}"
        return {
            "id": sim_id,
            "status": "staged",
            "mode": "Local Paper Engine",
            "symbol": order.symbol,
            "shares": order.share_qty,
            "limit": order.entry_price,
            "stop": order.stop_price,
            "target": order.target_1,
        }

