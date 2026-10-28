"""Master Daily Quantitative Pipeline Coordinator."""

from __future__ import annotations

import logging
from typing import Any, Dict, List
from .config import BotConfig
from .regime import evaluate_market_regime
from .lifecycle import process_active_portfolio, LifecycleEvent
from .data import prefetch_universe
from .setups import scan_for_setups
from .risk import size_order, OrderSpec
from .broker import BrokerBridge
from .db import insert_new_trade, get_open_trades, get_all_trades
from .notify import format_terminal_report, send_discord_alert

logger = logging.getLogger(__name__)


class SwingEngine:
    """The master headless execution engine."""

    def __init__(self, config: Optional[BotConfig] = None):
        self.config = config or BotConfig.load()
        self.broker = BrokerBridge(self.config)

    def run_daily_pipeline(self, dry_run: bool = False) -> Dict[str, Any]:
        """Execute the complete end-of-day 4-stage quant trading pipeline."""
        logger.info("Executing SwingBot daily pipeline (dry_run=%s)", dry_run)

        # Stage 1: Macro Regime Gate
        regime = evaluate_market_regime()

        # Stage 2: Active Portfolio Lifecycle Desk
        lifecycle_events = process_active_portfolio()

        # Stage 3: High-Expectancy Scanner & 1% Sizer
        new_orders: List[OrderSpec] = []
        open_positions = get_open_trades()
        slots_available = max(0, self.config.max_open_positions - len(open_positions))

        if regime.allows_longs and slots_available > 0:
            universe_data = prefetch_universe()
            # Filter out symbols already open in portfolio
            open_symbols = {t["symbol"] for t in open_positions}
            eligible_data = {s: df for s, df in universe_data.items() if s not in open_symbols}

            signals = scan_for_setups(eligible_data)

            # Take only the top setups up to available slots (max 2 per day)
            for sig in signals[:min(slots_available, 2)]:
                order = size_order(
                    signal=sig,
                    account_equity=self.config.account_equity,
                    risk_factor=regime.risk_factor,
                    risk_pct_base=self.config.risk_per_trade_pct,
                )
                new_orders.append(order)

                if not dry_run:
                    # Stage order in broker & record in SQLite
                    self.broker.dispatch_bracket(order)
                    insert_new_trade(
                        symbol=order.symbol,
                        entry=order.entry_price,
                        stop=order.stop_price,
                        target_1=order.target_1,
                        target_2=order.target_2,
                        qty=order.share_qty,
                        setup_name=order.setup_name,
                        dollar_risk=order.dollar_risk,
                        db_path=self.config.db_path,
                    )

        # Stage 4: Executive Reporting & Webhook Dispatch
        report_text = format_terminal_report(
            regime=regime,
            lifecycle_events=lifecycle_events,
            new_orders=new_orders,
        )

        if not dry_run and self.config.discord_webhook_url:
            send_discord_alert(self.config.discord_webhook_url, report_text)

        return {
            "regime": regime,
            "lifecycle_events": lifecycle_events,
            "new_orders": new_orders,
            "report_text": report_text,
        }

