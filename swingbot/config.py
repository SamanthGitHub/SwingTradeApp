"""Configuration settings for SwingBot quantitative execution engine."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BotConfig:
    """Master configuration for headless quantitative execution."""

    account_equity: float = 100_000.0
    risk_per_trade_pct: float = 1.0  # 1.0% risk per trade in Trade regime
    caution_risk_pct: float = 0.5    # 0.5% risk in Caution regime
    max_open_positions: int = 5      # Maximum concurrent open positions (5% total capital risk)
    min_rr_ratio: float = 2.0        # Strict minimum R:R to Target 1
    target_2_r_multiple: float = 3.5 # Target 2 runner expectation

    # Broker settings (Alpaca API or Simulation)
    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_base_url: str = "https://paper-api.alpaca.markets"

    # Notification Webhooks
    discord_webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Storage paths
    db_path: Path = Path(".data/trades.db")
    data_dir: Path = Path(".data")

    @classmethod
    def load(cls) -> "BotConfig":
        """Load configuration from environment variables with sensible defaults."""
        return cls(
            account_equity=float(os.environ.get("BOT_ACCOUNT_EQUITY", 100_000.0)),
            risk_per_trade_pct=float(os.environ.get("BOT_RISK_PCT", 1.0)),
            caution_risk_pct=float(os.environ.get("BOT_CAUTION_RISK_PCT", 0.5)),
            max_open_positions=int(os.environ.get("BOT_MAX_POSITIONS", 5)),
            alpaca_api_key=os.environ.get("ALPACA_API_KEY", "").strip(),
            alpaca_secret_key=os.environ.get("ALPACA_SECRET_KEY", "").strip(),
            alpaca_base_url=os.environ.get("ALPACA_BASE_URL", "https://paper-api.alpaca.markets").strip(),
            discord_webhook_url=os.environ.get("DISCORD_WEBHOOK_URL", "").strip(),
            telegram_bot_token=os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(),
            telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID", "").strip(),
        )

