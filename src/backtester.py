# src/backtester.py
import pandas as pd
import numpy as np

def run_backtest(returns, signals, txn_cost_bps=5.0):
    """Vectorized backtest with transaction costs."""
    cost = txn_cost_bps / 10000.0
    
    # Position changes trigger costs
    pos_delta = signals.diff().abs().fillna(0.0)
    
    # Use the 'returns' Series directly instead of df['daily_ret']
    portfolio_returns = returns * signals - pos_delta * cost
    
    equity = (1 + portfolio_returns).cumprod()
    
    return pd.DataFrame({
        "nifty_returns": returns,
        "kelly_weight": signals,
        "portfolio_returns": portfolio_returns,
        "equity_curve": equity
    }, index=returns.index)