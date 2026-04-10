import pandas as pd
import numpy as np
from src.change_point import detect_regimes
from src.kelly_optimizer import compute_regime_kelly

class WalkForwardValidator:
    """
    Expanding window validation to prevent regime look-ahead bias.
    Computes volatility and Kelly weights strictly on historical data.
    """
    
    def __init__(
        self, 
        returns: pd.Series, 
        train_initial: int = 500, 
        step: int = 21, 
        penalty: float = 12.0,
        kelly_fraction: float = 0.3,
        max_position: float = 0.25,
        vol_target: float = 0.15
    ):
        self.returns = returns
        self.train_initial = train_initial
        self.step = step
        self.penalty = penalty
        self.kelly_fraction = kelly_fraction
        self.max_position = max_position
        self.vol_target = vol_target

    def run(self) -> pd.Series:
        oos_kelly = pd.Series(np.nan, index=self.returns.index, name="kelly_weight")
        dates = self.returns.index
        n = len(dates)

        for i in range(self.train_initial, n - self.step, self.step):
            # Split data into Training (Past) and Test (Future) windows
            train_ret = self.returns.iloc[:i]
            test_idx = dates[i : i + self.step]

            # 1. Detect regimes on historical data
            train_regimes = detect_regimes(train_ret, penalty=self.penalty)

            # 2. Compute Volatility for the training window
            # (Required by compute_regime_kelly)
            train_vol = train_ret.rolling(window=20).std() * np.sqrt(252)

            # 3. Compute Kelly weights using ONLY past data
            train_kelly = compute_regime_kelly(
                returns=train_ret,
                regimes=train_regimes,
                volatility=train_vol,  # ✅ Added missing argument
                kelly_fraction=self.kelly_fraction,
                max_position=self.max_position,
                vol_target=self.vol_target
            )

            # 4. Forward-fill the last computed Kelly weight into the test window
            last_kelly = train_kelly.iloc[-1]
            oos_kelly.loc[test_idx] = last_kelly

        return oos_kelly.fillna(0.0)