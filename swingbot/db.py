"""Database layer for SwingBot trade persistence using SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_DIR = Path(".data")
DEFAULT_DB_PATH = DB_DIR / "trades.db"


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Get active SQLite connection with row factory and schema guaranteed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    """Create tables and indexes."""
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL DEFAULT 'long',
                entry_price REAL NOT NULL,
                stop_price REAL NOT NULL,
                initial_stop_price REAL,
                target_price REAL NOT NULL,
                target_2 REAL,
                qty INTEGER NOT NULL,
                initial_qty INTEGER NOT NULL,
                score REAL,
                setup TEXT NOT NULL,
                entry_date TEXT NOT NULL,
                stage TEXT NOT NULL,        -- 'OPEN_FULL' | 'SCALED_50_PCT' | 'CLOSED'
                status TEXT NOT NULL,       -- 'open' | 'closed'
                initial_dollar_risk REAL,
                partial_exit_price REAL,
                partial_exit_qty INTEGER DEFAULT 0,
                partial_pnl REAL DEFAULT 0.0,
                exit_price REAL,
                exit_date TEXT,
                pnl REAL DEFAULT 0.0,
                pnl_pct REAL DEFAULT 0.0,
                r_multiple REAL DEFAULT 0.0,
                exit_reason TEXT,
                notes TEXT
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol)")


def get_open_trades(db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve all active open positions."""
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM trades WHERE status = 'open' ORDER BY id ASC")
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def get_all_trades(db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve all trades (open and closed)."""
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM trades ORDER BY id ASC")
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def insert_new_trade(
    symbol: str,
    entry: float,
    stop: float,
    target_1: float,
    target_2: float,
    qty: int,
    setup_name: str,
    dollar_risk: float,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a new open position record."""
    from datetime import datetime
    conn = get_connection(db_path)
    try:
        with conn:
            cur = conn.execute("""
                INSERT INTO trades (
                    symbol, side, entry_price, stop_price, initial_stop_price,
                    target_price, target_2, qty, initial_qty, score, setup,
                    entry_date, stage, status, initial_dollar_risk, partial_exit_qty,
                    partial_pnl, pnl, r_multiple, notes
                ) VALUES (?, 'long', ?, ?, ?, ?, ?, ?, ?, 0.90, ?, ?, 'OPEN_FULL', 'open', ?, 0, 0.0, 0.0, 0.0, '')
            """, (
                symbol.upper(), round(entry, 2), round(stop, 2), round(stop, 2),
                round(target_1, 2), round(target_2, 2), qty, qty, setup_name,
                datetime.now().isoformat(), round(dollar_risk, 2)
            ))
            return int(cur.lastrowid or 0)
    finally:
        conn.close()


def update_trade_scale_out(
    trade_id: int,
    exit_price: float,
    half_qty: int,
    part_pnl: float,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Scale out 50% profit at Target 1 and advance stop to Breakeven."""
    conn = get_connection(db_path)
    try:
        with conn:
            # Move stop to entry price (breakeven)
            conn.execute("""
                UPDATE trades
                SET stage = 'SCALED_50_PCT',
                    qty = qty - ?,
                    stop_price = entry_price,
                    partial_exit_price = ?,
                    partial_exit_qty = ?,
                    partial_pnl = ?,
                    notes = 'Target 1 hit (+2.0R): Sold 50% profit; stop moved to Breakeven.'
                WHERE id = ?
            """, (half_qty, round(exit_price, 2), half_qty, round(part_pnl, 2), trade_id))
    finally:
        conn.close()


def update_trade_close(
    trade_id: int,
    exit_price: float,
    reason: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Close position completely and calculate final P&L and R-multiple."""
    from datetime import datetime
    conn = get_connection(db_path)
    try:
        with conn:
            cur = conn.execute("SELECT * FROM trades WHERE id = ?", (trade_id,))
            row = cur.fetchone()
            if not row:
                return

            t = dict(row)
            entry_p = t["entry_price"]
            rem_qty = t["qty"]
            partial_pnl = t.get("partial_pnl", 0.0) or 0.0
            init_risk = t.get("initial_dollar_risk") or (abs(entry_p - t["stop_price"]) * t["initial_qty"])

            final_leg_pnl = (exit_price - entry_p) * rem_qty
            total_pnl = round(partial_pnl + final_leg_pnl, 2)
            r_multiple = round(total_pnl / init_risk, 2) if init_risk > 0 else 0.0
            pnl_pct = round((total_pnl / (entry_p * t["initial_qty"])) * 100.0, 2)

            conn.execute("""
                UPDATE trades
                SET stage = 'CLOSED',
                    status = 'closed',
                    exit_price = ?,
                    exit_date = ?,
                    pnl = ?,
                    pnl_pct = ?,
                    r_multiple = ?,
                    exit_reason = ?,
                    notes = notes || ' | Full exit: ' || ?
                WHERE id = ?
            """, (
                round(exit_price, 2), datetime.now().isoformat(), total_pnl,
                pnl_pct, r_multiple, reason, reason, trade_id
            ))
    finally:
        conn.close()

