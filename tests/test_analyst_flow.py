"""Unit tests for the Institutional Analyst Flow and Briefing Engine."""

from __future__ import annotations

from swingtradeapp.analyst import Brief, Dossier, build_brief, market_brief
from swingtradeapp import analysis_guide as ag


def test_dossier_and_brief_generation():
    d = Dossier(
        symbol="NVDA",
        price=125.00,
        change_pct=2.5,
        name="NVIDIA Corporation",
        sector="Technology",
        signal_type="long",
        score=0.92,
        rsi=58.5,
        macd_hist=0.45,
        vol_surge=1.8,
        atr=3.20,
        sma20=120.00,
        sma50=112.00,
        entry=125.00,
        stop=118.60,
        target=137.80,
        reasons=["RSI healthy", "SMA20 > SMA50", "Heavy volume accumulation"],
        setups=[{"name": "VCP Consolidation", "score": 0.95}],
        regime={"verdict": "Trade", "drivers": ["SPY > 200 SMA", "VIX 15.2"]},
        whale={"signal": "Accumulation", "whale_score": 85, "rvol": 1.8},
        news={"positive_pct": 0.85, "count": 6},
        fundamentals={"pe_ratio": 35.0, "profit_margin": 32.0, "roe": 28.0, "debt_to_equity": 0.3},
        earnings_days=45,
    )

    brief = build_brief(d)
    assert isinstance(brief, Brief)
    assert brief.symbol == "NVDA"
    assert "NVDA" in brief.headline
    assert brief.confidence >= 60

    # Ensure all expected sections are generated
    section_titles = [t for t, _p in brief.paragraphs]
    assert "Trend & momentum" in section_titles
    assert "Smart money & volume" in section_titles
    assert "Trade plan" in section_titles
    assert "Risks & invalidation" in section_titles
    assert "Bottom line" in section_titles

    # Verify verified source attribution
    assert "trend signal" in brief.sources
    assert "setup scanner" in brief.sources
    assert "whale detector" in brief.sources
    assert "fundamentals" in brief.sources


def test_market_morning_tape_brief():
    # 1. Bullish / Risk-On
    brief_bull = market_brief(
        mood_score=72.0,
        bias="bullish",
        regime={"verdict": "Trade", "drivers": ["SPY > 200 SMA", "Low VIX"]},
        vix=14.5,
        breadth_pct=0.75,
    )
    assert isinstance(brief_bull, Brief)
    assert "risk-on" in brief_bull.headline.lower() or any("risk-on" in p[1].lower() for p in brief_bull.paragraphs)
    assert "Trade" in brief_bull.headline or any("Trade" in p[1] for p in brief_bull.paragraphs)

    # 2. Bearish / Risk-Off
    brief_bear = market_brief(
        mood_score=28.0,
        bias="bearish",
        regime={"verdict": "Stand Aside", "drivers": ["SPY < 200 SMA", "High VIX"]},
        vix=28.0,
        breadth_pct=0.25,
    )
    assert isinstance(brief_bear, Brief)
    assert "risk-off" in brief_bear.headline.lower() or any("risk-off" in p[1].lower() for p in brief_bear.paragraphs)


def test_seven_step_scorecard_grading():
    grades = {
        "trend": ag.grade_trend(price=105.0, sma20=100.0, sma50=95.0),
        "momentum": ag.grade_momentum(rsi=55.0, macd_hist=0.2),
        "volume": ag.grade_volume(vol_surge=1.6, whale_signal="Accumulation"),
        "rr": ag.grade_rr(rr=2.5),
        "fundamentals": ag.grade_fundamentals(pe=22.0, profit_margin=15.0, roe=18.0, debt_to_equity=0.4),
        "sentiment": ag.grade_sentiment(positive_pct=75.0, days_to_earnings=30),
        "risk": ag.grade_risk(kelly_fraction=0.01),
    }

    assert grades["trend"].mark == "pass"
    assert grades["momentum"].mark == "pass"
    assert grades["volume"].mark == "pass"
    assert grades["rr"].mark == "pass"

    n_pass, n_graded, verdict = ag.summarize({k: g.mark for k, g in grades.items()})
    assert n_graded == 7
    assert n_pass >= 5
    assert "strong" in verdict.lower() or "pass" in verdict.lower()


def test_active_trade_symbol_synchronization():
    """Verify that set_active_trade properly synchronizes active_trade_symbol across widget keys and resets old brackets."""
    import streamlit as st
    from app import set_active_trade

    # 1. Set trade with full brackets (e.g. from Focus List)
    set_active_trade("EQT", entry=36.5, stop=34.0, target=41.5, target2=45.0, setup_name="VCP Consolidation")

    assert st.session_state["active_trade_symbol"] == "EQT"
    assert st.session_state["dossier_symbol_input"] == "EQT"
    assert st.session_state["exec_terminal_symbol_input"] == "EQT"
    assert st.session_state["active_symbol_for_brackets"] == "EQT"
    assert st.session_state["active_trade_entry"] == 36.5
    assert st.session_state["active_trade_stop"] == 34.0
    assert st.session_state["active_trade_target"] == 41.5
    assert st.session_state["active_trade_target2"] == 45.0
    assert st.session_state["active_trade_setup"] == "VCP Consolidation"

    # 2. Switch symbol without explicit brackets (e.g. typing in Dossier or Execution Terminal)
    set_active_trade("TSLA")

    assert st.session_state["active_trade_symbol"] == "TSLA"
    assert st.session_state["dossier_symbol_input"] == "TSLA"
    assert st.session_state["exec_terminal_symbol_input"] == "TSLA"
    assert st.session_state["active_symbol_for_brackets"] == "TSLA"
    # Ensure stale brackets from EQT were cleared so TSLA doesn't inherit them
    assert "active_trade_entry" not in st.session_state
    assert "active_trade_stop" not in st.session_state
    assert "active_trade_target" not in st.session_state
    assert "active_trade_target2" not in st.session_state
    assert "active_trade_setup" not in st.session_state
