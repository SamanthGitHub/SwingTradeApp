"""Market Regime Filter and Macro Capital Gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class RegimeVerdict:
    """Quantitative macro regime read."""
    status: str           # "TRADE" | "CAUTION" | "STAND_ASIDE"
    allows_longs: bool
    risk_factor: float    # 1.0 (Full), 0.5 (Half), 0.0 (None)
    spy_price: float
    spy_200_sma: float
    spy_50_sma: float
    vix: float
    headline: str
    reasons: List[str]


def evaluate_market_regime() -> RegimeVerdict:
    """Evaluate macro regime using SPY 200/50-day moving averages and VIX volatility stress."""
    reasons: List[str] = []
    
    # 1. Fetch SPY daily bars
    try:
        spy_df = yf.download("SPY", period="1y", interval="1d", progress=False, auto_adjust=True)
        if isinstance(spy_df.columns, pd.MultiIndex):
            spy_df.columns = spy_df.columns.get_level_values(0)
    except Exception:
        spy_df = pd.DataFrame()

    if spy_df.empty or len(spy_df) < 200:
        # Fallback defensive state if data connection drops
        return RegimeVerdict(
            status="CAUTION",
            allows_longs=True,
            risk_factor=0.5,
            spy_price=500.0,
            spy_200_sma=490.0,
            spy_50_sma=495.0,
            vix=18.0,
            headline="🟡 CAUTION: Insufficient macro data, defaulting to 50% defensive size.",
            reasons=["Incomplete SPY history; operating in defensive mode."],
        )

    spy_closes = spy_df["Close"].dropna()
    spy_price = float(spy_closes.iloc[-1])
    spy_200_sma = float(spy_closes.rolling(200).mean().iloc[-1])
    spy_50_sma = float(spy_closes.rolling(50).mean().iloc[-1])
    sma200_trend_up = float(spy_closes.rolling(200).mean().iloc[-1]) > float(spy_closes.rolling(200).mean().iloc[-20])

    # 2. Fetch VIX
    try:
        vix_df = yf.download("^VIX", period="1mo", interval="1d", progress=False, auto_adjust=True)
        if isinstance(vix_df.columns, pd.MultiIndex):
            vix_df.columns = vix_df.columns.get_level_values(0)
        vix_val = float(vix_df["Close"].dropna().iloc[-1]) if not vix_df.empty else 17.5
    except Exception:
        vix_val = 17.5

    # 3. Deterministic Decision Tree
    is_above_200 = spy_price >= spy_200_sma
    is_above_50 = spy_price >= spy_50_sma

    if is_above_200:
        reasons.append(f"SPY (${spy_price:.2f}) > 200-SMA (${spy_200_sma:.2f})")
    else:
        reasons.append(f"SPY (${spy_price:.2f}) < 200-SMA (${spy_200_sma:.2f}) [Distribution Regime]")

    if sma200_trend_up:
        reasons.append("200-SMA long-term trend is upward sloping")
    else:
        reasons.append("200-SMA is flat/declining")

    if vix_val < 20.0:
        reasons.append(f"VIX ({vix_val:.1f}) indicates controlled institutional volatility")
    elif vix_val < 25.0:
        reasons.append(f"VIX ({vix_val:.1f}) is elevated; risk premium expanding")
    else:
        reasons.append(f"VIX ({vix_val:.1f}) indicates extreme volatility stress")

    # Final Verdict Gate
    if not is_above_200 or vix_val >= 28.0:
        return RegimeVerdict(
            status="STAND_ASIDE",
            allows_longs=False,
            risk_factor=0.0,
            spy_price=spy_price,
            spy_200_sma=spy_200_sma,
            spy_50_sma=spy_50_sma,
            vix=vix_val,
            headline="🔴 REGIME RED: STAND ASIDE IN CASH (Capital Preservation Mode)",
            reasons=reasons,
        )
    elif not is_above_50 or vix_val >= 22.0 or not sma200_trend_up:
        return RegimeVerdict(
            status="CAUTION",
            allows_longs=True,
            risk_factor=0.5,
            spy_price=spy_price,
            spy_200_sma=spy_200_sma,
            spy_50_sma=spy_50_sma,
            vix=vix_val,
            headline="🟡 REGIME YELLOW: CAUTION (Defensive Pullback — Trade at 0.5% Half Size)",
            reasons=reasons,
        )
    else:
        return RegimeVerdict(
            status="TRADE",
            allows_longs=True,
            risk_factor=1.0,
            spy_price=spy_price,
            spy_200_sma=spy_200_sma,
            spy_50_sma=spy_50_sma,
            vix=vix_val,
            headline="🟢 REGIME GREEN: TRADE ACTIVE (Full 1.0% Asymmetric Risk Authorized)",
            reasons=reasons,
        )

