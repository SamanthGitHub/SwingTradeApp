import numpy as np
import pytest
from swingtradeapp.confluence_engine import evaluate_confluence


def test_confluence_clean_long_setup():
    np.random.seed(42)
    # Generate 100 upward trending bars
    closes = np.linspace(100, 150, 100) + np.random.normal(0, 1, 100)
    highs = closes + 1.5
    lows = closes - 1.5
    volumes = np.full(100, 1_000_000.0)
    volumes[-1] = 2_500_000.0  # Big volume surge on last day

    setup_hit = {
        "setup": "VCP Breakout",
        "score": 85.0,
        "price": closes[-1],
        "entry": closes[-1],
        "stop": closes[-1] - 3.0,
        "target": closes[-1] + 7.5,
        "rr": 2.5,
        "tags": "fvg, sweep",
        "why": "Volatility contraction pivot cleared",
    }

    score = evaluate_confluence(
        symbol="TEST",
        setup_hit=setup_hit,
        closes=closes,
        highs=highs,
        lows=lows,
        volumes=volumes,
        sector_ret_30d=5.2,
        regime_verdict="Trade",
    )

    assert score.symbol == "TEST"
    assert score.grade in ("A+", "A")
    assert score.conviction_score >= 80.0
    assert score.target_1 > score.entry
    assert score.target_2 > score.target_1
    assert score.rr_target_1 == 2.0
    assert score.rr_target_2 == 3.5
    assert score.regime_allowed is True
    assert "technicals" in score.breakdown
    assert "whale_volume" in score.breakdown


def test_confluence_stand_aside_regime():
    closes = np.linspace(100, 80, 60)
    highs = closes + 1.0
    lows = closes - 1.0
    volumes = np.full(60, 500_000.0)

    setup_hit = {
        "setup": "20-EMA Pullback",
        "score": 70.0,
        "entry": 80.0,
        "stop": 76.0,
    }

    score = evaluate_confluence(
        symbol="BEAR",
        setup_hit=setup_hit,
        closes=closes,
        highs=highs,
        lows=lows,
        volumes=volumes,
        sector_ret_30d=-4.0,
        regime_verdict="Stand-aside",
    )

    assert score.regime_allowed is False
    assert score.conviction_score < 60.0

