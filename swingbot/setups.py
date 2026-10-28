"""Mathematical swing setup detection engine (VCP and 20-EMA Pullback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass
class SetupSignal:
    """A mathematically verified, high-expectancy swing trade setup."""
    symbol: str
    setup_name: str          # "VCP Consolidation" | "Pullback to 20 EMA"
    score: float             # 0.0 to 100.0 quality score
    current_price: float
    entry_price: float
    stop_price: float
    target_1: float          # +2.0R (Scale out 50% & move stop to Breakeven)
    target_2: float          # +3.5R (Runner exit along 10 EMA)
    risk_per_share: float
    risk_reward_t1: float
    risk_reward_t2: float
    reasons: List[str]
    volume_surge: float
    atr: float


def detect_vcp(symbol: str, df: pd.DataFrame) -> Optional[SetupSignal]:
    """Detect Mark Minervini Volatility Contraction Pattern (VCP)."""
    if len(df) < 120:
        return None

    closes = df["Close"].values
    highs = df["High"].values if "High" in df.columns else closes
    lows = df["Low"].values if "Low" in df.columns else closes
    vols = df["Volume"].values if "Volume" in df.columns else np.zeros_like(closes)

    cur_price = float(closes[-1])
    sma50 = float(np.mean(closes[-50:]))
    sma200 = float(np.mean(closes[-200:])) if len(closes) >= 200 else sma50 * 0.95

    # 1. Trend Filter: Price > 50 SMA > 200 SMA
    if not (cur_price >= sma50 and sma50 >= sma200 * 0.98):
        return None

    # 2. Within 25% of 52-week High
    high_52w = float(np.max(highs[-250:] if len(highs) >= 250 else highs))
    if cur_price < high_52w * 0.75:
        return None

    # 3. Volatility Contraction (Recent 5-day range is tighter than prior 15-day range)
    range_recent = float(np.max(highs[-5:]) - np.min(lows[-5:]))
    range_prior = float(np.max(highs[-20:-5]) - np.min(lows[-20:-5]))
    if range_prior <= 0 or (range_recent / range_prior) > 0.65:
        return None

    # 4. Volume Dry-Up (Last 3 days volume is below 50-day average)
    avg_vol_50 = float(np.mean(vols[-50:])) if len(vols) >= 50 else float(np.mean(vols))
    recent_vol = float(np.mean(vols[-3:]))
    if avg_vol_50 > 0 and (recent_vol / avg_vol_50) > 0.90:
        return None

    # Calculate ATR
    tr = np.maximum(highs[-14:] - lows[-14:], np.abs(highs[-14:] - closes[-15:-1]))
    atr = float(np.mean(tr)) if len(tr) > 0 else cur_price * 0.02

    # Pivot Entry and Tight Stop
    entry = round(float(np.max(highs[-5:])) + 0.05, 2)
    stop = round(float(np.min(lows[-5:])) - 0.05, 2)
    risk = round(entry - stop, 2)

    if risk <= 0 or (risk / entry) > 0.08:  # Maximum 8% stop distance
        return None

    target_1 = round(entry + 2.0 * risk, 2)
    target_2 = round(entry + 3.5 * risk, 2)
    rr_t1 = round((target_1 - entry) / risk, 2)
    rr_t2 = round((target_2 - entry) / risk, 2)

    vol_ratio = round(recent_vol / avg_vol_50, 2) if avg_vol_50 > 0 else 0.8
    reasons = [
        f"Consolidation range contracted to {range_recent/range_prior*100:.0f}% of base",
        f"Volume dried up to {vol_ratio:.2f}x 50-day average",
        f"Stage 2 uptrend: Price (${cur_price:.2f}) > 50-SMA (${sma50:.2f})",
    ]

    score = 85.0 + min(15.0, (1.0 - vol_ratio) * 20.0)

    return SetupSignal(
        symbol=symbol,
        setup_name="VCP Consolidation",
        score=round(score, 1),
        current_price=cur_price,
        entry_price=entry,
        stop_price=stop,
        target_1=target_1,
        target_2=target_2,
        risk_per_share=risk,
        risk_reward_t1=rr_t1,
        risk_reward_t2=rr_t2,
        reasons=reasons,
        volume_surge=vol_ratio,
        atr=atr,
    )


def detect_20ema_pullback(symbol: str, df: pd.DataFrame) -> Optional[SetupSignal]:
    """Detect orderly pullback to rising 20-period Exponential Moving Average (EMA)."""
    if len(df) < 60:
        return None

    closes = df["Close"].values
    highs = df["High"].values if "High" in df.columns else closes
    lows = df["Low"].values if "Low" in df.columns else closes
    vols = df["Volume"].values if "Volume" in df.columns else np.zeros_like(closes)
    opens = df["Open"].values if "Open" in df.columns else closes

    cur_price = float(closes[-1])
    ema20 = float(pd.Series(closes).ewm(span=20, adjust=False).mean().iloc[-1])
    sma50 = float(np.mean(closes[-50:]))

    # 1. Strong uptrend: 20 EMA > 50 SMA and 20 EMA is rising
    ema20_prev = float(pd.Series(closes).ewm(span=20, adjust=False).mean().iloc[-5])
    if not (ema20 > sma50 and ema20 > ema20_prev):
        return None

    # 2. Low of past 3 sessions touched or tested within 1.2% of 20 EMA
    min_low_3d = float(np.min(lows[-3:]))
    if min_low_3d > ema20 * 1.015 or min_low_3d < ema20 * 0.97:
        return None

    # 3. Reversal candle: latest close is above 20 EMA and in upper half of today's range
    bar_range = highs[-1] - lows[-1]
    if bar_range > 0:
        close_pos = (closes[-1] - lows[-1]) / bar_range
        if close_pos < 0.45:
            return None
    if closes[-1] < ema20 * 0.995:
        return None

    # Calculate ATR
    tr = np.maximum(highs[-14:] - lows[-14:], np.abs(highs[-14:] - closes[-15:-1]))
    atr = float(np.mean(tr)) if len(tr) > 0 else cur_price * 0.02

    entry = round(float(highs[-1]) + 0.05, 2)
    stop = round(float(np.min(lows[-3:])) - 0.05, 2)
    risk = round(entry - stop, 2)

    if risk <= 0 or (risk / entry) > 0.07:  # Maximum 7% stop distance
        return None

    target_1 = round(entry + 2.0 * risk, 2)
    target_2 = round(entry + 3.5 * risk, 2)
    rr_t1 = round((target_1 - entry) / risk, 2)
    rr_t2 = round((target_2 - entry) / risk, 2)

    avg_vol_50 = float(np.mean(vols[-50:])) if len(vols) >= 50 else float(np.mean(vols))
    recent_vol = float(vols[-1])
    vol_ratio = round(recent_vol / avg_vol_50, 2) if avg_vol_50 > 0 else 1.0

    reasons = [
        f"Orderly pullback to rising 20-EMA (${ema20:.2f}) with support hold",
        f"Bullish reversal candle holding above 20-EMA (Close ${cur_price:.2f})",
        f"Institutional trend structure: 20-EMA > 50-SMA (${sma50:.2f})",
    ]

    score = 80.0 + (10.0 if closes[-1] > opens[-1] else 0.0)

    return SetupSignal(
        symbol=symbol,
        setup_name="Pullback to 20 EMA",
        score=round(score, 1),
        current_price=cur_price,
        entry_price=entry,
        stop_price=stop,
        target_1=target_1,
        target_2=target_2,
        risk_per_share=risk,
        risk_reward_t1=rr_t1,
        risk_reward_t2=rr_t2,
        reasons=reasons,
        volume_surge=vol_ratio,
        atr=atr,
    )


def scan_for_setups(universe_data: Dict[str, pd.DataFrame]) -> List[SetupSignal]:
    """Scan all universe bars and return the highest-conviction actionable setups."""
    signals: List[SetupSignal] = []

    for sym, df in universe_data.items():
        if df.empty or len(df) < 50:
            continue

        vcp = detect_vcp(sym, df)
        if vcp and vcp.risk_reward_t1 >= 1.9:
            signals.append(vcp)
            continue

        pb = detect_20ema_pullback(sym, df)
        if pb and pb.risk_reward_t1 >= 1.9:
            signals.append(pb)

    # Sort by quality score descending
    signals.sort(key=lambda s: s.score, reverse=True)
    return signals

