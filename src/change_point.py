import ruptures as rpt
import numpy as np
import pandas as pd
from typing import List

def detect_regimes(returns: pd.Series, penalty: float = 10.0) -> pd.Series:
    """Detect structural breaks in returns using PELT algorithm."""
    signal = returns.dropna().values.reshape(-1, 1)
    algo = rpt.Pelt(model="l2").fit(signal)
    bkps = algo.predict(pen=penalty)
    
    regime = np.zeros(len(returns), dtype=int)
    bps = [b-1 for b in bkps[:-1]]
    for i, bp in enumerate(bps):
        regime[bp+1:] = i + 1
    return pd.Series(regime, index=returns.index, name="regime")