"""SwingBot: Headless Quantitative Swing Trading Engine.

Automated 4-stage daily pipeline:
1. Market Regime Gate (SPY trend & VIX stress)
2. Active Portfolio Lifecycle Desk (Target 1 scale-out & 10-EMA trailing runner exit)
3. High-Expectancy Setup Engine (VCP & 20-EMA Pullbacks)
4. 1% Asymmetric Risk Sizer & Automated Broker Execution
"""

__version__ = "1.0.0"

