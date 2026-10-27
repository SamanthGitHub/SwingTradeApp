"""Institutional Quantitative Confluence Engine.

Combines four independent quantitative pillars:
1. Structural Technical Setup Quality (VCP, 20-EMA Pullback, Double Bottom, Liquidity Sweep)
2. Smart-Money Footprint (Whale accumulation, relative volume surges, institutional closes)
3. Sector Inflow Momentum (Tailwind from top SPDR sector ETFs)
4. Macro Market Regime Gate (Trade allowed, caution half size, stand aside in cash)

Calibrates an honest 0–100 Conviction Score, calculates asymmetric bracket targets
(Target 1 at +2R, Target 2 at +3.5R runner), and assigns institutional grades (A+, A, B+, B).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
import numpy as np

from .num import clip01, ema
from .signals import compute_rsi


@dataclass
class ConfluenceScore:
    symbol: str
    setup_name: str
    price: float
    entry: float
    stop: float
    target_1: float
    target_2: float
    risk_per_share: float
    rr_target_1: float
    rr_target_2: float
    conviction_score: float  # 0 to 100
    grade: str               # 'A+', 'A', 'B+', 'B'
    breakdown: Dict[str, float] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    regime_allowed: bool = True


def evaluate_confluence(
    symbol: str,
    setup_hit: Dict,
    closes: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    volumes: Sequence[float],
    sector_ret_30d: Optional[float] = None,
    regime_verdict: str = "Trade",
) -> ConfluenceScore:
    """Evaluate a candidate setup hit across technical, whale, sector, and trend pillars."""
    closes = np.asarray(closes, dtype=float)
    highs = np.asarray(highs, dtype=float)
    lows = np.asarray(lows, dtype=float)
    volumes = np.asarray(volumes, dtype=float)

    n = len(closes)
    price = float(closes[-1]) if n > 0 else float(setup_hit.get("price", 0.0))
    entry = float(setup_hit.get("entry", price))
    stop = float(setup_hit.get("stop", price * 0.95))
    risk = max(abs(entry - stop), price * 0.005)

    is_long = entry >= stop
    t1 = round(entry + 2.0 * risk if is_long else entry - 2.0 * risk, 2)
    t2 = round(entry + 3.5 * risk if is_long else entry - 3.5 * risk, 2)
    rr1 = 2.0
    rr2 = 3.5

    reasons: List[str] = []
    tags = [t.strip() for t in str(setup_hit.get("tags", "")).split(",") if t.strip()]

    # ── Pillar 1: Technical Setup Quality (35% Weight) ────────────────────────
    tech_base = float(setup_hit.get("score", 65.0))
    tags_str = " ".join(tags).lower()
    tech_bonus = 0.0
    if "fvg" in tags_str:
        tech_bonus += 5.0
        reasons.append("Fair-Value Gap institutional defence zone confirmed")
    if "sweep" in tags_str:
        tech_bonus += 5.0
        reasons.append("Liquidity sweep of prior lows cleared weak hands")
    s_tech = float(np.clip(tech_base + tech_bonus, 20.0, 100.0))

    # ── Pillar 2: Whale / Smart Money Accumulation (25% Weight) ───────────────
    s_whale = 55.0
    if n >= 22:
        last_vol = float(volumes[-1])
        avg_vol = float(np.mean(volumes[-21:-1]))
        rvol = (last_vol / avg_vol) if avg_vol > 0 else 1.0

        hi, lo = float(highs[-1]), float(lows[-1])
        rng = hi - lo
        close_pos = (price - lo) / rng if rng > 0 else 0.5

        # Check accumulation vs distribution over last 20 bars
        up_vol_days = sum(1 for i in range(n - 20, n) if closes[i] > closes[i - 1] and volumes[i] > avg_vol)
        down_vol_days = sum(1 for i in range(n - 20, n) if closes[i] < closes[i - 1] and volumes[i] > avg_vol)

        # Continuous whale score scaling
        rvol_component = float(np.clip((rvol - 1.0) / 2.0, 0.0, 1.0)) * 50.0
        pos_component = float(np.clip(close_pos, 0.0, 1.0)) * 30.0
        acc_component = float(np.clip((up_vol_days - down_vol_days + 3) / 6.0, 0.0, 1.0)) * 20.0
        s_whale = float(np.clip(rvol_component + pos_component + acc_component, 25.0, 98.0))

        if rvol >= 1.5:
            reasons.append(f"Institutional volume surge ({rvol:.1f}x 20-day baseline)")
        if close_pos >= 0.60:
            reasons.append("Bulls controlled the tape into the close")
        if up_vol_days > down_vol_days:
            reasons.append(f"Net institutional accumulation ({up_vol_days} up-vol days vs {down_vol_days} down-vol)")

    # ── Pillar 3: Sector Tailwind & Relative Strength (20% Weight) ─────────────
    s_sector = 65.0
    if sector_ret_30d is not None:
        # Scale smoothly from -5% (35 pts) to +5% (95 pts)
        s_sector = float(np.clip(65.0 + sector_ret_30d * 6.0, 25.0, 98.0))
        if sector_ret_30d >= 3.0:
            reasons.append(f"Top leading sector tailwind ({sector_ret_30d:+.1f}% 30-day)")
        elif sector_ret_30d >= 0.5:
            reasons.append(f"Positive sector momentum ({sector_ret_30d:+.1f}% 30-day)")
        elif sector_ret_30d <= -2.0:
            reasons.append(f"Lagging sector drag ({sector_ret_30d:+.1f}% 30-day)")

    # ── Pillar 4: Trend Structure & Moving Average Squeeze (20% Weight) ────────
    s_trend = 65.0
    if n >= 50:
        ema20 = float(ema(closes, 20)[-1])
        sma50 = float(np.mean(closes[-50:]))
        rsi_val = float(compute_rsi(closes, 14))

        trend_score = 60.0
        if price > ema20 > sma50:
            trend_score += 25.0
            reasons.append("Bullish moving average alignment (Price > 20 EMA > 50 SMA)")
        elif price > ema20:
            trend_score += 15.0

        if 45.0 <= rsi_val <= 68.0:
            trend_score += 15.0
            reasons.append(f"Optimal momentum entry zone (RSI {rsi_val:.0f})")
        elif rsi_val > 78.0:
            trend_score -= 10.0
            reasons.append("RSI extended (>78) — elevated pullback risk")
        elif rsi_val < 35.0:
            trend_score -= 8.0

        s_trend = float(np.clip(trend_score, 25.0, 98.0))

    # ── Composite Scoring ─────────────────────────────────────────────────────
    raw_conviction = (
        0.35 * s_tech +
        0.25 * s_whale +
        0.20 * s_sector +
        0.20 * s_trend
    )

    regime_mult = 1.0
    regime_allowed = True
    if regime_verdict == "Caution":
        regime_mult = 0.88
        reasons.append("Caution regime: trade at half position size (0.5% risk)")
    elif regime_verdict == "Stand-aside":
        regime_mult = 0.50
        regime_allowed = False
        reasons.append("Bear market regime: long setups blocked from new execution")

    conviction = float(np.clip(raw_conviction * regime_mult, 10.0, 99.0))

    # Grade calibration
    if conviction >= 80.0 and rr2 >= 3.0:
        grade = "A+"
    elif conviction >= 72.0:
        grade = "A"
    elif conviction >= 62.0:
        grade = "B+"
    else:
        grade = "B"

    breakdown = {
        "technicals": round(s_tech, 1),
        "whale_volume": round(s_whale, 1),
        "sector_tailwind": round(s_sector, 1),
        "trend_structure": round(s_trend, 1),
    }

    if setup_hit.get("why"):
        reasons.insert(0, str(setup_hit["why"]))

    return ConfluenceScore(
        symbol=symbol,
        setup_name=str(setup_hit.get("setup", "Swing Setup")),
        price=round(price, 2),
        entry=round(entry, 2),
        stop=round(stop, 2),
        target_1=t1,
        target_2=t2,
        risk_per_share=round(risk, 2),
        rr_target_1=rr1,
        rr_target_2=rr2,
        conviction_score=round(conviction, 1),
        grade=grade,
        breakdown=breakdown,
        reasons=reasons,
        tags=tags,
        regime_allowed=regime_allowed,
    )

