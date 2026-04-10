import numpy as np
import pandas as pd

def calc_metrics(returns: pd.Series, periods_per_year: int = 252) -> dict:
    """Calculate standard quant risk/return metrics."""
    ann_ret = returns.mean() * periods_per_year
    ann_vol = returns.std() * np.sqrt(periods_per_year)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-6 else 0.0
    cum_ret = (1 + returns).prod() - 1
    cagr = (1 + cum_ret) ** (periods_per_year / len(returns)) - 1
    
    rolling_max = (1 + returns).cummax()
    drawdown = (1 + returns).cumprod() / rolling_max - 1
    max_dd = drawdown.min()
    
    return {
        "CAGR": round(cagr, 4),
        "Ann_Vol": round(ann_vol, 4),
        "Sharpe": round(sharpe, 3),
        "Max_Drawdown": round(max_dd, 4),
        "Total_Return": round(cum_ret, 4)
    }