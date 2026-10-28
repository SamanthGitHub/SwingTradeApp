"""Active Portfolio Lifecycle Desk: Target 1 scale-outs and 10-EMA trailing runner exits."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List
import pandas as pd
from .db import get_open_trades, update_trade_scale_out, update_trade_close
from .data import fetch_daily_bars

logger = logging.getLogger(__name__)


@dataclass
class LifecycleEvent:
    """Action taken on an active open position."""
    trade_id: int
    symbol: str
    action_type: str    # "SCALE_OUT_T1" | "STOP_LOSS_HIT" | "RUNNER_10EMA_EXIT" | "HOLD"
    price: float
    message: str
    pnl_realized: float = 0.0
    r_multiple: float = 0.0


def process_active_portfolio() -> List[LifecycleEvent]:
    """Process all open trades against today's closing prices and trigger automated exits/scale-outs."""
    open_trades = get_open_trades()
    events: List[LifecycleEvent] = []

    if not open_trades:
        return events

    for t in open_trades:
        sym = t["symbol"]
        t_id = t["id"]
        entry_p = float(t["entry_price"])
        stop_p = float(t["stop_price"])
        target_1 = float(t["target_price"])
        qty = int(t["qty"])
        stage = t["stage"]

        # Fetch latest daily bars
        df = fetch_daily_bars(sym, days=30)
        if df.empty or len(df) < 10:
            events.append(LifecycleEvent(
                trade_id=t_id, symbol=sym, action_type="HOLD",
                price=entry_p, message=f"No recent bar data for {sym}; holding position.",
            ))
            continue

        closes = df["Close"].values
        highs = df["High"].values if "High" in df.columns else closes
        lows = df["Low"].values if "Low" in df.columns else closes

        cur_price = float(closes[-1])
        cur_high = float(highs[-1])
        cur_low = float(lows[-1])
        ema10 = float(pd.Series(closes).ewm(span=10, adjust=False).mean().iloc[-1])

        # ── Rule 1: Target 1 Hit (+2.0R) -> Scale 50% & Move Stop to Breakeven ─────
        if stage == "OPEN_FULL" and cur_high >= target_1:
            half_qty = max(1, qty // 2)
            part_pnl = round((target_1 - entry_p) * half_qty, 2)
            update_trade_scale_out(t_id, exit_price=target_1, half_qty=half_qty, part_pnl=part_pnl)
            events.append(LifecycleEvent(
                trade_id=t_id,
                symbol=sym,
                action_type="SCALE_OUT_T1",
                price=target_1,
                message=f"🎯 Target 1 hit (${target_1:.2f})! Scaled out {half_qty} shares (+${part_pnl:,.2f}). Stop moved to Breakeven (${entry_p:.2f}).",
                pnl_realized=part_pnl,
                r_multiple=2.0,
            ))
            continue

        # ── Rule 2: Stop-Loss Hit -> Cut Loss Immediately ─────────────────────
        if cur_low <= stop_p:
            exit_p = min(cur_price, stop_p)
            update_trade_close(t_id, exit_price=exit_p, reason="Stop Loss Triggered")
            is_breakeven = (stage == "SCALED_50_PCT" and abs(stop_p - entry_p) < 0.1)
            loss_desc = "Breakeven Stop (0.0R)" if is_breakeven else "Stop-Loss (-1.0R)"
            events.append(LifecycleEvent(
                trade_id=t_id,
                symbol=sym,
                action_type="STOP_LOSS_HIT",
                price=exit_p,
                message=f"🛑 {loss_desc} hit at ${exit_p:.2f}. Position fully closed to preserve capital.",
                pnl_realized=round((exit_p - entry_p) * qty, 2),
                r_multiple=0.0 if is_breakeven else -1.0,
            ))
            continue

        # ── Rule 3: Runner Exit on Daily Close Below 10 EMA ───────────────────
        if stage == "SCALED_50_PCT" and cur_price < ema10:
            update_trade_close(t_id, exit_price=cur_price, reason="10-day EMA Close Break")
            events.append(LifecycleEvent(
                trade_id=t_id,
                symbol=sym,
                action_type="RUNNER_10EMA_EXIT",
                price=cur_price,
                message=f"🏃 Runner exit triggered: Close (${cur_price:.2f}) fell below 10-period EMA (${ema10:.2f}). Locked remaining runner profit.",
                pnl_realized=round((cur_price - entry_p) * qty, 2),
                r_multiple=2.5,
            ))
            continue

        # ── Position Holds ────────────────────────────────────────────────────
        unrealized = round((cur_price - entry_p) * qty, 2)
        events.append(LifecycleEvent(
            trade_id=t_id,
            symbol=sym,
            action_type="HOLD",
            price=cur_price,
            message=f"Holding {qty} shares ({stage}). Mark: ${cur_price:.2f} (P&L: ${unrealized:+,.2f}). Stop: ${stop_p:.2f} | 10-EMA: ${ema10:.2f}",
        ))

    return events

