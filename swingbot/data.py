"""Market data ingestion and local bar caching engine."""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".data/cache_bars")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Curated institutional liquid universe (High dollar-volume leaders with tight spreads)
CORE_LIQUID_UNIVERSE = [
    # Megacap Tech & Semis
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD", "QCOM", "ARM", "MU", "INTC", "TSM",
    # Enterprise Software & Cyber
    "ORCL", "CRM", "NOW", "PANW", "CRWD", "NET", "SNOW", "PLTR", "DDOG", "ZS",
    # Industrials & Defense
    "CAT", "DE", "GE", "LMT", "RTX", "NOC", "HON", "URI", "ETN",
    # Energy & Materials
    "XOM", "CVX", "COP", "EQT", "OXY", "SLB", "FCX", "NUE", "LIN",
    # Financials & FinTech
    "JPM", "GS", "MS", "V", "MA", "COIN", "HOOD", "PYPL", "AXP",
    # Healthcare & Biotech
    "LLY", "NVO", "UNH", "ISRG", "VRTX", "REGN", "ABBV",
    # Consumer & Retail
    "COST", "WMT", "HD", "NFLX", "SBUX", "NKE", "BKNG",
]


def fetch_daily_bars(symbol: str, days: int = 300, force_refresh: bool = False) -> pd.DataFrame:
    """Fetch daily OHLCV bars with fast local file caching."""
    symbol = symbol.strip().upper()
    cache_file = CACHE_DIR / f"{symbol}_{days}d.parquet"

    # Check local cache freshness (valid for 6 hours)
    if not force_refresh and cache_file.exists():
        file_age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
        if file_age_hours < 6.0:
            try:
                df = pd.read_parquet(cache_file)
                if not df.empty and len(df) >= 30:
                    return df
            except Exception:
                pass

    try:
        df = yf.download(symbol, period=f"{max(days, 60)}d", interval="1d", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Close"])
        if not df.empty and len(df) >= 20:
            try:
                df.to_parquet(cache_file)
            except Exception:
                pass
            return df
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", symbol, exc)

    return pd.DataFrame()


def prefetch_universe(symbols: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
    """Prefetch historical bars for an entire universe."""
    target_symbols = symbols or CORE_LIQUID_UNIVERSE
    results: Dict[str, pd.DataFrame] = {}
    for sym in target_symbols:
        df = fetch_daily_bars(sym)
        if not df.empty and len(df) >= 40:
            results[sym] = df
    return results
