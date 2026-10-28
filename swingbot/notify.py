"""Terminal formatting and Webhook notification dispatch."""

from __future__ import annotations

import json
import urllib.request
from typing import List, Optional
from .regime import RegimeVerdict
from .lifecycle import LifecycleEvent
from .risk import OrderSpec


class TerminalColors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    RESET = "\033[0m"


def format_terminal_report(
    regime: RegimeVerdict,
    lifecycle_events: List[LifecycleEvent],
    new_orders: List[OrderSpec],
) -> str:
    """Format an executive ANSI terminal summary of today's closing pipeline."""
    c = TerminalColors
    lines: List[str] = []

    lines.append(f"\n{c.BOLD}======================================================================{c.RESET}")
    lines.append(f"{c.BOLD}🚀 SWINGBOT QUANTITATIVE DAILY EXECUTION REPORT{c.RESET}")
    lines.append(f"{c.BOLD}======================================================================{c.RESET}")

    # 1. Macro Regime Gate
    reg_color = c.GREEN if regime.status == "TRADE" else (c.YELLOW if regime.status == "CAUTION" else c.RED)
    lines.append(f"\n{c.BOLD}1. MACRO REGIME GATE:{c.RESET}")
    lines.append(f"   {reg_color}{regime.headline}{c.RESET}")
    lines.append(f"   SPY: ${regime.spy_price:.2f} | 200-SMA: ${regime.spy_200_sma:.2f} | 50-SMA: ${regime.spy_50_sma:.2f} | VIX: {regime.vix:.1f}")
    for r in regime.reasons:
        lines.append(f"   - {r}")

    # 2. Portfolio Lifecycle Desk
    lines.append(f"\n{c.BOLD}2. ACTIVE PORTFOLIO LIFECYCLE DESK:{c.RESET}")
    if not lifecycle_events:
        lines.append("   (No active open positions in portfolio)")
    else:
        for ev in lifecycle_events:
            ev_col = c.GREEN if "SCALE" in ev.action_type else (c.RED if "STOP" in ev.action_type else c.CYAN)
            lines.append(f"   {ev_col}[{ev.action_type}]{c.RESET} #{ev.trade_id} {ev.symbol}: {ev.message}")

    # 3. New Orders Staged
    lines.append(f"\n{c.BOLD}3. TODAY'S ACTIONABLE TRADES (ASYMMETRIC RISK):{c.RESET}")
    if not new_orders:
        if not regime.allows_longs:
            lines.append(f"   {c.YELLOW}🛑 No new orders staged: Macro Regime is STAND ASIDE (Cash Only).{c.RESET}")
        else:
            lines.append(f"   {c.CYAN}ℹ️ Zero setups cleared the strict quality and R:R filters today.{c.RESET}")
    else:
        for idx, o in enumerate(new_orders, 1):
            lines.append(f"   {c.BOLD}TRADE #{idx}: BUY {o.symbol} ({o.setup_name}){c.RESET}")
            lines.append(f"     • Entry Limit:  ${o.entry_price:.2f}")
            lines.append(f"     • Stop-Loss:    ${o.stop_price:.2f} (-{o.per_share_risk/o.entry_price*100:.1f}%)")
            lines.append(f"     • Target 1:     ${o.target_1:.2f} (+2.0R · Exit 50% & Move Stop to BE)")
            lines.append(f"     • Target 2:     ${o.target_2:.2f} (+3.5R · Runner Trail 10 EMA)")
            lines.append(f"     • Position Size: {c.GREEN}{o.share_qty} shares{c.RESET} (${o.position_value:,.2f} · {o.allocation_pct}% of acct)")
            lines.append(f"     • Dollar Risk:   {c.RED}${o.dollar_risk:,.2f}{c.RESET} (Capped at 1.0% portfolio risk)")
            lines.append(f"     • Blended R:R:   {o.blended_rr:.2f}x (Potential: +${o.profit_t1 + o.profit_t2:,.2f})")

    lines.append(f"\n{c.BOLD}======================================================================\n{c.RESET}")
    return "\n".join(lines)


def send_discord_alert(webhook_url: str, message: str) -> bool:
    """Dispatch clean alert to Discord channel via webhook."""
    if not webhook_url:
        return False
    # Strip ANSI colors for webhook
    clean_msg = message
    for c in ["\033[95m", "\033[94m", "\033[96m", "\033[92m", "\033[93m", "\033[91m", "\033[1m", "\033[4m", "\033[0m"]:
        clean_msg = clean_msg.replace(c, "")

    payload = {"content": f"```{clean_msg[:1950]}```"}
    try:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            webhook_url, data=body,
            headers={"Content-Type": "application/json", "User-Agent": "SwingBot/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8):
            return True
    except Exception:
        return False

