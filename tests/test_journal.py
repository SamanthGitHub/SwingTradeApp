"""Tests for swingtradeapp/journal.py."""

from __future__ import annotations

import tempfile
from pathlib import Path

from swingtradeapp.journal import (
    add_trade,
    close_trade,
    compute_setup_attribution,
    compute_trade_metrics,
    generate_sample_institutional_trades,
    load_journal,
    save_journal,
    scale_out_trade,
)


def test_add_trade_initializes_risk_and_stage():
    trades = []
    t_id = add_trade(
        trades,
        symbol="NVDA",
        side="long",
        entry=100.0,
        stop=95.0,
        target=110.0,
        qty=100,
        score=0.90,
        setup_name="VCP Consolidation",
    )
    assert t_id == 1
    assert len(trades) == 1
    t = trades[0]
    assert t["symbol"] == "NVDA"
    assert t["stage"] == "OPEN_FULL"
    assert t["status"] == "open"
    assert t["initial_dollar_risk"] == 500.0  # (100 - 95) * 100
    assert t["stop_price"] == 95.0


def test_scale_out_and_close_lifecycle():
    trades = []
    add_trade(
        trades,
        symbol="TSLA",
        side="long",
        entry=200.0,
        stop=190.0,  # $10 risk/share * 20 = $200 initial risk
        target=220.0,  # +2R target
        qty=20,
        setup_name="Squeeze Breakout",
    )
    # 1. Scale out 50% at Target 1 ($220)
    scaled = scale_out_trade(trades, trade_id=1, exit_price=220.0)
    assert scaled is True
    t = trades[0]
    assert t["stage"] == "SCALED_50_PCT"
    assert t["qty"] == 10  # 20 - 10
    assert t["partial_exit_qty"] == 10
    assert t["partial_pnl"] == 200.0  # ($220 - $200) * 10 = $200
    assert t["stop_price"] == 200.0  # Stop moved to Breakeven!

    # 2. Close remaining runner at $230 (+3R)
    closed = close_trade(trades, trade_id=1, exit_price=230.0, reason="Runner exit")
    assert closed is True
    t = trades[0]
    assert t["stage"] == "CLOSED"
    assert t["status"] == "closed"
    # Total PnL: $200 partial + ($230 - $200) * 10 = $200 + $300 = $500
    assert t["pnl"] == 500.0
    # R-multiple: $500 / $200 initial risk = +2.5R
    assert t["r_multiple"] == 2.5


def test_stop_out_trade():
    trades = []
    add_trade(
        trades,
        symbol="AAPL",
        side="long",
        entry=150.0,
        stop=145.0,  # $5 risk * 40 = $200 initial risk
        target=160.0,
        qty=40,
        setup_name="Pullback to 20 EMA",
    )
    closed = close_trade(trades, trade_id=1, exit_price=145.0, reason="Stop Loss Hit")
    assert closed is True
    t = trades[0]
    assert t["stage"] == "CLOSED"
    assert t["pnl"] == -200.0
    assert t["r_multiple"] == -1.0


def test_compute_trade_metrics_and_attribution():
    sample = generate_sample_institutional_trades()
    assert len(sample) >= 8
    metrics = compute_trade_metrics(sample)
    assert metrics["total_trades"] == len(sample)
    assert metrics["win_rate"] > 50.0
    assert metrics["profit_factor"] > 1.5
    assert metrics["expectancy"] > 0.0
    assert metrics["avg_r"] > 1.0

    attrib = compute_setup_attribution(sample)
    assert len(attrib) >= 3
    # Top setup should have positive expectancy and total pnl
    assert attrib[0]["total_pnl"] > 0
    assert "setup" in attrib[0]


def test_journal_json_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "test_trades.json"
        trades = []
        add_trade(trades, "MSFT", "long", 400.0, 390.0, 420.0, 10)
        save_journal(trades, path=tmp_path)

        loaded = load_journal(path=tmp_path)
        assert len(loaded) == 1
        assert loaded[0]["symbol"] == "MSFT"



def test_journal_sqlite_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "test_trades.db"
        trades = []
        add_trade(trades, "NVDA", "long", 125.0, 118.0, 139.0, 50, setup_name="VCP Consolidation")
        add_trade(trades, "EQT", "long", 36.0, 34.0, 40.0, 100, setup_name="20 EMA Pullback")
        save_journal(trades, path=tmp_db)

        loaded = load_journal(path=tmp_db)
        assert len(loaded) == 2
        assert loaded[0]["symbol"] == "NVDA"
        assert loaded[1]["symbol"] == "EQT"
        assert loaded[0]["setup"] == "VCP Consolidation"
        assert loaded[1]["setup"] == "20 EMA Pullback"
