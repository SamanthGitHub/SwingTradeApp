"""Institutional 1% Asymmetric Risk Sizer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from .setups import SetupSignal


@dataclass
class OrderSpec:
    """Institutional sized order with asymmetric brackets."""
    symbol: str
    setup_name: str
    entry_price: float
    stop_price: float
    target_1: float
    target_2: float
    share_qty: int
    half_qty: int
    runner_qty: int
    dollar_risk: float
    per_share_risk: float
    position_value: float
    allocation_pct: float
    profit_t1: float
    profit_t2: float
    blended_rr: float


def size_order(
    signal: SetupSignal,
    account_equity: float = 100_000.0,
    risk_factor: float = 1.0,
    risk_pct_base: float = 1.0,
) -> OrderSpec:
    """Calculate exact position sizing to risk exactly risk_pct_base * risk_factor."""
    effective_risk_pct = risk_pct_base * risk_factor
    target_dollar_risk = account_equity * (effective_risk_pct / 100.0)

    per_share_risk = max(0.01, signal.entry_price - signal.stop_price)
    raw_shares = target_dollar_risk / per_share_risk
    share_qty = max(1, int(math.floor(raw_shares)))

    # Cap single position allocation to 25% of portfolio equity (portfolio protection)
    max_shares_cap = int(math.floor((account_equity * 0.25) / signal.entry_price))
    if max_shares_cap > 0 and share_qty > max_shares_cap:
        share_qty = max_shares_cap

    half_qty = max(1, share_qty // 2)
    runner_qty = share_qty - half_qty

    actual_dollar_risk = round(share_qty * per_share_risk, 2)
    pos_value = round(share_qty * signal.entry_price, 2)
    alloc_pct = round((pos_value / account_equity) * 100.0, 1)

    profit_t1 = round((signal.target_1 - signal.entry_price) * half_qty, 2)
    profit_t2 = round((signal.target_2 - signal.entry_price) * runner_qty, 2)
    blended_profit = profit_t1 + profit_t2
    blended_rr = round(blended_profit / actual_dollar_risk, 2) if actual_dollar_risk > 0 else 2.5

    return OrderSpec(
        symbol=signal.symbol,
        setup_name=signal.setup_name,
        entry_price=signal.entry_price,
        stop_price=signal.stop_price,
        target_1=signal.target_1,
        target_2=signal.target_2,
        share_qty=share_qty,
        half_qty=half_qty,
        runner_qty=runner_qty,
        dollar_risk=actual_dollar_risk,
        per_share_risk=per_share_risk,
        position_value=pos_value,
        allocation_pct=alloc_pct,
        profit_t1=profit_t1,
        profit_t2=profit_t2,
        blended_rr=blended_rr,
    )

