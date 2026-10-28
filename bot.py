#!/usr/bin/env python3
"""SwingBot CLI: Headless Quantitative Swing Trading Engine.

Usage:
  python bot.py               # Run the complete closing-bell daily execution pipeline
  python bot.py --scan        # Scan universe for highest-conviction setups only
  python bot.py --lifecycle   # Process active portfolio mark-to-market & trailing stops
  python bot.py --report      # Print cumulative performance metrics and trade journal
  python bot.py --dry-run     # Simulate daily pipeline without staging real orders
"""

from __future__ import annotations

import argparse
import sys
import warnings

warnings.filterwarnings("ignore")
from swingbot.config import BotConfig
from swingbot.engine import SwingEngine
from swingbot.regime import evaluate_market_regime
from swingbot.data import prefetch_universe
from swingbot.setups import scan_for_setups
from swingbot.risk import size_order
from swingbot.lifecycle import process_active_portfolio
from swingbot.db import get_all_trades, get_open_trades


def main() -> None:
    # Ensure UTF-8 output in Windows PowerShell terminal
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="SwingBot: Headless Quantitative Swing Trading Engine")
    parser.add_argument("--scan", action="store_true", help="Scan universe for highest-conviction setups only")
    parser.add_argument("--lifecycle", action="store_true", help="Process open positions and trailing stops only")
    parser.add_argument("--report", action="store_true", help="Print performance metrics and trade ledger")
    parser.add_argument("--dry-run", action="store_true", help="Simulate pipeline without modifying database or staging orders")
    args = parser.parse_args()

    config = BotConfig.load()
    engine = SwingEngine(config)

    # 1. Performance Report Only
    if args.report:
        trades = get_all_trades(config.db_path)
        open_pos = [t for t in trades if t["status"] == "open"]
        closed = [t for t in trades if t["status"] == "closed"]

        print("\n=======================================================")
        print("📊 SWINGBOT PERFORMANCE ATTRIBUTION & LEDGER")
        print("=======================================================")
        print(f"Total Trades Logged: {len(trades)} ({len(open_pos)} Open | {len(closed)} Closed)")

        if closed:
            wins = [t for t in closed if t.get("pnl", 0) > 0]
            losses = [t for t in closed if t.get("pnl", 0) <= 0]
            win_rate = (len(wins) / len(closed)) * 100.0
            tot_pnl = sum(t.get("pnl", 0) for t in closed)
            gross_win = sum(t.get("pnl", 0) for t in wins)
            gross_loss = abs(sum(t.get("pnl", 0) for t in losses))
            pf = (gross_win / gross_loss) if gross_loss > 0 else 99.9
            avg_r = sum(t.get("r_multiple", 0) for t in closed) / len(closed)

            print(f"Realized P&L:        ${tot_pnl:+,.2f}")
            print(f"Win Rate:            {win_rate:.1f}% ({len(wins)}W / {len(losses)}L)")
            print(f"Profit Factor:       {pf:.2f}x")
            print(f"Average Expectancy:  {avg_r:+.2f}R")

        if open_pos:
            print("\nActive Open Positions:")
            for t in open_pos:
                print(f"  • #{t['id']} {t['symbol']} | Qty: {t['qty']} | Entry: ${t['entry_price']:.2f} | Stop: ${t['stop_price']:.2f} | T1: ${t['target_price']:.2f} ({t['stage']})")
        print("=======================================================\n")
        return

    # 2. Setup Scanner Only
    if args.scan:
        print("\n🔍 Scanning institutional universe for high-expectancy setups...")
        data = prefetch_universe()
        signals = scan_for_setups(data)
        if not signals:
            print("Zero setups cleared the strict quality and R:R filters today.")
        else:
            print(f"Found {len(signals)} setup(s) meeting strict institutional criteria:")
            for idx, s in enumerate(signals[:5], 1):
                print(f"  {idx}. {s.symbol} ({s.setup_name}) | Score: {s.score}/100 | Entry: ${s.entry_price:.2f} | Stop: ${s.stop_price:.2f} | T1 (+2R): ${s.target_1:.2f} | T2: ${s.target_2:.2f}")
        return

    # 3. Portfolio Lifecycle Desk Only
    if args.lifecycle:
        print("\n💼 Processing active portfolio against today's closing prices...")
        events = process_active_portfolio()
        if not events:
            print("No active open positions in portfolio.")
        else:
            for ev in events:
                print(f"  [{ev.action_type}] #{ev.trade_id} {ev.symbol}: {ev.message}")
        return

    # 4. Default: Run Complete Daily Closing Pipeline
    res = engine.run_daily_pipeline(dry_run=args.dry_run)
    print(res["report_text"])


if __name__ == "__main__":
    main()
