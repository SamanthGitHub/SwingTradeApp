"""Unit test suite for SwingBot quantitative headless engine."""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from swingbot.config import BotConfig
from swingbot.regime import RegimeVerdict
from swingbot.setups import SetupSignal, detect_vcp, detect_20ema_pullback
from swingbot.risk import size_order
from swingbot.db import (
    get_connection,
    get_open_trades,
    get_all_trades,
    insert_new_trade,
    update_trade_scale_out,
    update_trade_close,
)


def _make_bullish_bars(n: int = 150) -> pd.DataFrame:
    """Generate synthetic bullish Stage 2 price series."""
    np.random.seed(42)
    dates = pd.date_range("2026-01-01", periods=n, freq="B")
    
    # Upward trending series from $50 to $100
    trend = np.linspace(50.0, 100.0, n)
    noise = np.random.normal(0, 0.5, n)
    closes = trend + noise
    highs = closes + np.random.uniform(0.5, 1.5, n)
    lows = closes - np.random.uniform(0.5, 1.5, n)
    opens = closes + np.random.uniform(-0.5, 0.5, n)
    volumes = np.random.uniform(1_000_000, 3_000_000, n)

    return pd.DataFrame({
        "Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes
    }, index=dates)


def test_risk_order_sizing():
    """Verify exact 1% portfolio risk calculation and +2R/+3.5R staged brackets."""
    signal = SetupSignal(
        symbol="TEST",
        setup_name="VCP Consolidation",
        score=92.0,
        current_price=100.0,
        entry_price=102.0,
        stop_price=96.0,  # $6 risk per share
        target_1=114.0,   # +2.0R ($12 profit/share)
        target_2=123.0,   # +3.5R ($21 profit/share)
        risk_per_share=6.0,
        risk_reward_t1=2.0,
        risk_reward_t2=3.5,
        reasons=["Tight base"],
        volume_surge=0.6,
        atr=2.5,
    )

    # 1. Full 1.0% risk on $100,000 account ($1,000 dollar risk)
    order = size_order(signal, account_equity=100_000.0, risk_factor=1.0, risk_pct_base=1.0)
    # Expected shares = 1000 / 6 = 166 shares
    assert order.share_qty == 166
    assert order.half_qty == 83
    assert order.runner_qty == 83
    assert order.dollar_risk == 166 * 6.0  # $996.00 <= $1,000
    assert order.profit_t1 == 83 * 12.0    # $996.00
    assert order.profit_t2 == 83 * 21.0    # $1,743.00
    assert order.blended_rr >= 2.5

    # 2. Caution 0.5% risk ($500 dollar risk)
    order_caution = size_order(signal, account_equity=100_000.0, risk_factor=0.5, risk_pct_base=1.0)
    # Expected shares = 500 / 6 = 83 shares
    assert order_caution.share_qty == 83
    assert order_caution.dollar_risk == 83 * 6.0  # $498.00 <= $500


def test_sqlite_trade_lifecycle_desk():
    """Verify SQLite lifecycle: entry -> Target 1 scale-out -> stop move to breakeven -> close."""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_db = Path(tmpdir) / "test_trades.db"

        # 1. Insert new trade
        t_id = insert_new_trade(
            symbol="EQT",
            entry=50.0,
            stop=47.0,  # $3 risk
            target_1=56.0,  # +2R
            target_2=60.5,  # +3.5R
            qty=100,
            setup_name="20 EMA Pullback",
            dollar_risk=300.0,
            db_path=test_db,
        )
        assert t_id == 1

        open_pos = get_open_trades(test_db)
        assert len(open_pos) == 1
        t = open_pos[0]
        assert t["symbol"] == "EQT"
        assert t["stage"] == "OPEN_FULL"
        assert t["stop_price"] == 47.0
        assert t["qty"] == 100

        # 2. Trigger Target 1 scale-out (50% sold at $56, stop moved to $50 breakeven)
        update_trade_scale_out(
            trade_id=t_id,
            exit_price=56.0,
            half_qty=50,
            part_pnl=300.0,  # 50 shares * $6 = +$300 (+2.0R)
            db_path=test_db,
        )

        open_pos2 = get_open_trades(test_db)
        assert len(open_pos2) == 1
        t2 = open_pos2[0]
        assert t2["stage"] == "SCALED_50_PCT"
        assert t2["qty"] == 50
        assert t2["stop_price"] == 50.0  # Moved to Breakeven
        assert t2["partial_pnl"] == 300.0

        # 3. Trigger runner close at $59
        update_trade_close(
            trade_id=t_id,
            exit_price=59.0,
            reason="10 EMA Trailing Exit",
            db_path=test_db,
        )

        # Ensure no open positions remain
        assert len(get_open_trades(test_db)) == 0

        # Verify finalized ledger
        all_trades = get_all_trades(test_db)
        assert len(all_trades) == 1
        closed_t = all_trades[0]
        assert closed_t["status"] == "closed"
        assert closed_t["stage"] == "CLOSED"
        # Total PnL = $300 (partial) + (59 - 50)*50 ($450) = $750
        assert closed_t["pnl"] == 750.0
        # R-multiple = $750 / $300 initial risk = +2.5R
        assert closed_t["r_multiple"] == 2.5
        assert "10 EMA" in closed_t["exit_reason"]

