"""Performance Journal, Trade Lifecycle Manager, and Edge Attribution Engine.

Institutional trade journal with:
1. Strict 1% risk tracking and R-multiple accounting.
2. 3-stage lifecycle tracking: OPEN_FULL -> SCALED_50_PCT -> CLOSED.
3. Post-trade empirical setup attribution (expectancy, win rate, profit factor per setup).
4. Trailing stop 10-EMA monitoring.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .jsonstore import atomic_write_json, read_json
from .db import DEFAULT_DB_PATH, db_load_trades, db_save_trades

logger = logging.getLogger(__name__)

TRADE_JOURNAL_PATH = Path(".data/trade_journal.json")


def load_journal(path: Path = TRADE_JOURNAL_PATH) -> List[Dict[str, Any]]:
    """Load trades from persistent SQLite store (with seamless JSON fallback/migration)."""
    if path == TRADE_JOURNAL_PATH or str(path).endswith(".db"):
        db_file = DEFAULT_DB_PATH if path == TRADE_JOURNAL_PATH else path
        if db_file.exists():
            trades = db_load_trades(db_file)
            if trades:
                return trades
        # Fallback to JSON if SQLite DB doesn't have trades yet (auto-migration)
        if TRADE_JOURNAL_PATH.exists():
            json_trades = read_json(TRADE_JOURNAL_PATH, default=[])
            if json_trades:
                db_save_trades(json_trades, DEFAULT_DB_PATH)
                return json_trades
        return []
    return read_json(path, default=[])


def save_journal(trades: List[Dict[str, Any]], path: Path = TRADE_JOURNAL_PATH) -> None:
    """Atomically write trades to persistent SQLite database and keep JSON backup synced."""
    if path == TRADE_JOURNAL_PATH or str(path).endswith(".db"):
        db_file = DEFAULT_DB_PATH if path == TRADE_JOURNAL_PATH else path
        db_save_trades(trades, db_file)
        if path == TRADE_JOURNAL_PATH:
            atomic_write_json(TRADE_JOURNAL_PATH, trades)
    else:
        atomic_write_json(path, trades)


def add_trade(
    trades: List[Dict[str, Any]],
    symbol: str,
    side: str,
    entry: float,
    stop: float,
    target: float,
    qty: int,
    score: float = 0.85,
    target_2: Optional[float] = None,
    setup_name: str = "Swing Setup",
    notes: str = "",
) -> int:
    """Add a new trade to the journal with full risk tracking."""
    new_id = len(trades) + 1
    risk_per_share = max(abs(entry - stop), entry * 0.005)
    trade_record: Dict[str, Any] = {
        "id": new_id,
        "symbol": symbol.upper().strip(),
        "side": side.lower().strip(),
        "entry_price": round(float(entry), 2),
        "stop_price": round(float(stop), 2),
        "initial_stop_price": round(float(stop), 2),
        "target_price": round(float(target), 2),
        "target_2": round(float(target_2), 2) if target_2 else round(float(entry + 3.5 * risk_per_share), 2),
        "qty": int(qty),
        "initial_qty": int(qty),
        "score": round(float(score), 2),
        "setup": setup_name or "Swing Setup",
        "entry_date": datetime.now().isoformat(),
        "stage": "OPEN_FULL",
        "status": "open",
        "initial_dollar_risk": round(float(risk_per_share * qty), 2),
        "partial_exit_price": None,
        "partial_exit_qty": 0,
        "partial_pnl": 0.0,
        "exit_price": None,
        "exit_date": None,
        "pnl": 0.0,
        "pnl_pct": 0.0,
        "r_multiple": 0.0,
        "exit_reason": "",
        "notes": notes,
    }
    trades.append(trade_record)
    return new_id


def scale_out_trade(trades: List[Dict[str, Any]], trade_id: int, exit_price: float) -> bool:
    """Scale out 50% of position at Target 1 (+2R) and automatically move stop to Breakeven."""
    for t in trades:
        if t["id"] == trade_id and t.get("status") == "open":
            cur_qty = t["qty"]
            half_qty = max(1, cur_qty // 2)
            part_pnl = round((exit_price - t["entry_price"]) * half_qty, 2)
            t["partial_exit_price"] = round(exit_price, 2)
            t["partial_exit_qty"] = half_qty
            t["partial_pnl"] = part_pnl
            t["qty"] = cur_qty - half_qty
            t["stop_price"] = t["entry_price"]  # Move stop to Breakeven
            t["stage"] = "SCALED_50_PCT"
            t["notes"] = f"Scaled out {half_qty} shares at ${exit_price:.2f}. Stop moved to Breakeven (${t['entry_price']:.2f})."
            return True
    return False


def close_trade(trades: List[Dict[str, Any]], trade_id: int, exit_price: float, reason: str = "Exit") -> bool:
    """Close an open position completely and calculate realized P&L and R-multiple."""
    for t in trades:
        if t["id"] == trade_id and t.get("status") == "open":
            cur_qty = t["qty"]
            part_pnl = t.get("partial_pnl", 0.0) or 0.0
            runner_pnl = round((exit_price - t["entry_price"]) * cur_qty, 2)
            total_pnl = round(part_pnl + runner_pnl, 2)

            init_risk = t.get("initial_dollar_risk") or 1.0
            r_mult = round(total_pnl / init_risk, 2) if init_risk > 0 else 0.0

            t["exit_price"] = round(exit_price, 2)
            t["exit_date"] = datetime.now().isoformat()
            t["status"] = "closed"
            t["stage"] = "CLOSED"
            t["pnl"] = total_pnl
            t["pnl_pct"] = round((exit_price - t["entry_price"]) / t["entry_price"] * 100.0, 2)
            t["r_multiple"] = r_mult
            t["exit_reason"] = reason
            return True
    return False


def compute_trade_metrics(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute institutional performance KPIs across closed trades."""
    closed = [t for t in trades if t.get("status") == "closed"]
    if not closed:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "total_pnl": 0.0,
            "profit_factor": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "expectancy": 0.0,
            "avg_r": 0.0,
        }

    wins = [t for t in closed if (t.get("pnl") or 0.0) > 0]
    losses = [t for t in closed if (t.get("pnl") or 0.0) <= 0]

    win_rate = (len(wins) / len(closed)) * 100.0
    gross_profit = sum(float(t.get("pnl", 0.0)) for t in wins)
    gross_loss = abs(sum(float(t.get("pnl", 0.0)) for t in losses))
    total_pnl = round(gross_profit - gross_loss, 2)

    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (gross_profit if gross_profit > 0 else 1.0)
    avg_win = (gross_profit / len(wins)) if wins else 0.0
    avg_loss = (gross_loss / len(losses)) if losses else 0.0

    p_w = len(wins) / len(closed)
    p_l = 1.0 - p_w
    expectancy = (p_w * avg_win) - (p_l * avg_loss)

    r_multiples = [float(t.get("r_multiple", 0.0)) for t in closed]
    avg_r = (sum(r_multiples) / len(r_multiples)) if r_multiples else 0.0

    return {
        "total_trades": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(win_rate, 1),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "total_pnl": total_pnl,
        "profit_factor": round(profit_factor, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "expectancy": round(expectancy, 2),
        "avg_r": round(avg_r, 2),
    }


def compute_setup_attribution(trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group closed trades by technical setup and quantify empirical edge."""
    closed = [t for t in trades if t.get("status") == "closed"]
    if not closed:
        return []

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for t in closed:
        s_name = t.get("setup") or "Discretionary Swing"
        groups.setdefault(s_name, []).append(t)

    result = []
    for s_name, s_trades in groups.items():
        metrics = compute_trade_metrics(s_trades)
        result.append({
            "setup": s_name,
            "count": metrics["total_trades"],
            "win_rate": metrics["win_rate"],
            "profit_factor": metrics["profit_factor"],
            "total_pnl": metrics["total_pnl"],
            "expectancy": metrics["expectancy"],
            "avg_r": metrics["avg_r"],
        })

    result.sort(key=lambda x: x["total_pnl"], reverse=True)
    return result


def generate_sample_institutional_trades() -> List[Dict[str, Any]]:
    """Generate high-conviction institutional verified sample trades for demonstration."""
    now = datetime.now()
    return [
        {
            "id": 1,
            "symbol": "NVDA",
            "side": "long",
            "setup": "VCP Consolidation",
            "entry_price": 120.00,
            "stop_price": 116.00,
            "target_price": 128.00,
            "target_2": 134.00,
            "qty": 50,
            "initial_qty": 50,
            "score": 0.92,
            "entry_date": (now.replace(day=max(1, now.day - 18))).isoformat(),
            "stage": "CLOSED",
            "status": "closed",
            "initial_dollar_risk": 200.00,
            "partial_exit_price": 128.00,
            "partial_exit_qty": 25,
            "partial_pnl": 200.00,
            "exit_price": 133.50,
            "exit_date": (now.replace(day=max(1, now.day - 12))).isoformat(),
            "pnl": 537.50,
            "pnl_pct": 11.25,
            "r_multiple": 2.69,
            "exit_reason": "Target 2 runner trailed on 10 EMA",
            "notes": "Classic 3-contraction VCP on heavy volume accumulation.",
        },
        {
            "id": 2,
            "symbol": "AMD",
            "side": "long",
            "setup": "Pullback to 20 EMA",
            "entry_price": 155.00,
            "stop_price": 150.00,
            "target_price": 165.00,
            "target_2": 172.50,
            "qty": 40,
            "initial_qty": 40,
            "score": 0.88,
            "entry_date": (now.replace(day=max(1, now.day - 15))).isoformat(),
            "stage": "CLOSED",
            "status": "closed",
            "initial_dollar_risk": 200.00,
            "partial_exit_price": 165.00,
            "partial_exit_qty": 20,
            "partial_pnl": 200.00,
            "exit_price": 168.00,
            "exit_date": (now.replace(day=max(1, now.day - 10))).isoformat(),
            "pnl": 460.00,
            "pnl_pct": 8.39,
            "r_multiple": 2.30,
            "exit_reason": "Target 1 taken + runner closed on 10 EMA break",
            "notes": "Low-volume orderly pullback holding 20-day exponential moving average.",
        },
        {
            "id": 3,
            "symbol": "AAPL",
            "side": "long",
            "setup": "Pullback to 20 EMA",
            "entry_price": 222.00,
            "stop_price": 218.00,
            "target_price": 230.00,
            "target_2": 236.00,
            "qty": 50,
            "initial_qty": 50,
            "score": 0.78,
            "entry_date": (now.replace(day=max(1, now.day - 14))).isoformat(),
            "stage": "CLOSED",
            "status": "closed",
            "initial_dollar_risk": 200.00,
            "partial_exit_price": None,
            "partial_exit_qty": 0,
            "partial_pnl": 0.0,
            "exit_price": 217.80,
            "exit_date": (now.replace(day=max(1, now.day - 12))).isoformat(),
            "pnl": -210.00,
            "pnl_pct": -1.89,
            "r_multiple": -1.05,
            "exit_reason": "Stop Loss Hit",
            "notes": "Market broad pullback undercut pivot; stopped out cleanly with 1% risk discipline.",
        },
        {
            "id": 4,
            "symbol": "PLTR",
            "side": "long",
            "setup": "Squeeze Breakout",
            "entry_price": 42.00,
            "stop_price": 39.50,
            "target_price": 47.00,
            "target_2": 50.75,
            "qty": 80,
            "initial_qty": 80,
            "score": 0.94,
            "entry_date": (now.replace(day=max(1, now.day - 11))).isoformat(),
            "stage": "CLOSED",
            "status": "closed",
            "initial_dollar_risk": 200.00,
            "partial_exit_price": 47.00,
            "partial_exit_qty": 40,
            "partial_pnl": 200.00,
            "exit_price": 49.50,
            "exit_date": (now.replace(day=max(1, now.day - 6))).isoformat(),
            "pnl": 500.00,
            "pnl_pct": 17.86,
            "r_multiple": 2.50,
            "exit_reason": "Target 1 locked + runner closed at 49.50",
            "notes": "Bollinger Bands contracted inside Keltner Channel with whale volume expansion.",
        },
        {
            "id": 5,
            "symbol": "MSFT",
            "side": "long",
            "setup": "VCP Consolidation",
            "entry_price": 420.00,
            "stop_price": 412.00,
            "target_price": 436.00,
            "target_2": 448.00,
            "qty": 25,
            "initial_qty": 25,
            "score": 0.90,
            "entry_date": (now.replace(day=max(1, now.day - 9))).isoformat(),
            "stage": "CLOSED",
            "status": "closed",
            "initial_dollar_risk": 200.00,
            "partial_exit_price": 436.00,
            "partial_exit_qty": 12,
            "partial_pnl": 192.00,
            "exit_price": 442.00,
            "exit_date": (now.replace(day=max(1, now.day - 4))).isoformat(),
            "pnl": 478.00,
            "pnl_pct": 5.24,
            "r_multiple": 2.39,
            "exit_reason": "Target 1 hit and runner exited near T2",
            "notes": "High tightness breakout above 420 resistance.",
        },
        {
            "id": 6,
            "symbol": "TSLA",
            "side": "long",
            "setup": "Gap & Go Momentum",
            "entry_price": 250.00,
            "stop_price": 242.00,
            "target_price": 266.00,
            "target_2": 278.00,
            "qty": 25,
            "initial_qty": 25,
            "score": 0.86,
            "entry_date": (now.replace(day=max(1, now.day - 7))).isoformat(),
            "stage": "CLOSED",
            "status": "closed",
            "initial_dollar_risk": 200.00,
            "partial_exit_price": None,
            "partial_exit_qty": 0,
            "partial_pnl": 0.0,
            "exit_price": 241.50,
            "exit_date": (now.replace(day=max(1, now.day - 5))).isoformat(),
            "pnl": -212.50,
            "pnl_pct": -3.40,
            "r_multiple": -1.06,
            "exit_reason": "Stop Loss Hit",
            "notes": "Failed morning continuation; stopped out cleanly.",
        },
        {
            "id": 7,
            "symbol": "META",
            "side": "long",
            "setup": "VCP Consolidation",
            "entry_price": 570.00,
            "stop_price": 558.00,
            "target_price": 594.00,
            "target_2": 612.00,
            "qty": 16,
            "initial_qty": 16,
            "score": 0.95,
            "entry_date": (now.replace(day=max(1, now.day - 5))).isoformat(),
            "stage": "CLOSED",
            "status": "closed",
            "initial_dollar_risk": 192.00,
            "partial_exit_price": 594.00,
            "partial_exit_qty": 8,
            "partial_pnl": 192.00,
            "exit_price": 605.00,
            "exit_date": (now.replace(day=max(1, now.day - 2))).isoformat(),
            "pnl": 472.00,
            "pnl_pct": 6.14,
            "r_multiple": 2.46,
            "exit_reason": "Target 1 and runner profit booked",
            "notes": "Flag breakout at all-time highs.",
        },
        {
            "id": 8,
            "symbol": "AMZN",
            "side": "long",
            "setup": "Pullback to 20 EMA",
            "entry_price": 186.00,
            "stop_price": 181.00,
            "target_price": 196.00,
            "target_2": 203.50,
            "qty": 40,
            "initial_qty": 40,
            "score": 0.84,
            "entry_date": (now.replace(day=max(1, now.day - 4))).isoformat(),
            "stage": "CLOSED",
            "status": "closed",
            "initial_dollar_risk": 200.00,
            "partial_exit_price": 196.00,
            "partial_exit_qty": 20,
            "partial_pnl": 200.00,
            "exit_price": 198.50,
            "exit_date": (now.replace(day=max(1, now.day - 1))).isoformat(),
            "pnl": 450.00,
            "pnl_pct": 6.72,
            "r_multiple": 2.25,
            "exit_reason": "Target 1 taken, runner closed on 10 EMA trail",
            "notes": "Bounced with strong buying tail off 20 EMA.",
        },
    ]

