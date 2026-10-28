"""SQLite database engine for ACID persistence of trades, settings, and journal records."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_DIR = Path(".data")
DEFAULT_DB_PATH = DB_DIR / "trades.db"

TRADE_COLUMNS = [
    "id",
    "symbol",
    "side",
    "entry_price",
    "stop_price",
    "initial_stop_price",
    "target_price",
    "target_2",
    "qty",
    "initial_qty",
    "score",
    "setup",
    "entry_date",
    "stage",
    "status",
    "initial_dollar_risk",
    "partial_exit_price",
    "partial_exit_qty",
    "partial_pnl",
    "exit_price",
    "exit_date",
    "pnl",
    "pnl_pct",
    "r_multiple",
    "exit_reason",
    "notes",
]


def get_db_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Connect to SQLite database and ensure schema exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    _init_db(conn)
    return conn


def _init_db(conn: sqlite3.Connection) -> None:
    """Initialize SQLite tables and indexes."""
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                stop_price REAL NOT NULL,
                initial_stop_price REAL,
                target_price REAL NOT NULL,
                target_2 REAL,
                qty INTEGER NOT NULL,
                initial_qty INTEGER,
                score REAL,
                setup TEXT,
                entry_date TEXT NOT NULL,
                stage TEXT NOT NULL,
                status TEXT NOT NULL,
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
        conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_setup ON trades(setup)")


def db_load_trades(db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Load all trades from SQLite database as dictionaries."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM trades ORDER BY id ASC")
        rows = cursor.fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def db_save_trades(trades: List[Dict[str, Any]], db_path: Path = DEFAULT_DB_PATH) -> None:
    """Atomically replace all trades in SQLite inside a transaction."""
    conn = get_db_connection(db_path)
    try:
        with conn:
            conn.execute("DELETE FROM trades")
            for t in trades:
                t_copy = dict(t)
                if "initial_stop_price" not in t_copy:
                    t_copy["initial_stop_price"] = t_copy.get("stop_price", 0.0)
                if "initial_qty" not in t_copy:
                    t_copy["initial_qty"] = t_copy.get("qty", 1)
                cols = [c for c in TRADE_COLUMNS if c in t_copy]
                placeholders = ", ".join(["?"] * len(cols))
                col_names = ", ".join(cols)
                values = [t_copy[c] for c in cols]
                conn.execute(
                    f"INSERT INTO trades ({col_names}) VALUES ({placeholders})",
                    values,
                )
    finally:
        conn.close()


def db_insert_trade(trade: Dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> int:
    """Insert a single trade into SQLite."""
    conn = get_db_connection(db_path)
    try:
        with conn:
            t_copy = dict(trade)
            if "initial_stop_price" not in t_copy:
                t_copy["initial_stop_price"] = t_copy.get("stop_price", 0.0)
            if "initial_qty" not in t_copy:
                t_copy["initial_qty"] = t_copy.get("qty", 1)
            cols = [c for c in TRADE_COLUMNS if c in t_copy]
            placeholders = ", ".join(["?"] * len(cols))
            col_names = ", ".join(cols)
            values = [t_copy[c] for c in cols]
            cur = conn.execute(
                f"INSERT INTO trades ({col_names}) VALUES ({placeholders})",
                values,
            )
            return int(cur.lastrowid or 0)
    finally:
        conn.close()
