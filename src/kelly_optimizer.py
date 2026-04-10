import pandas as pd
import numpy as np

def compute_regime_kelly(
    returns,
    regimes,
    volatility,
    kelly_fraction=1.0,
    max_position=0.6,
    vol_target=0.2
):
    kelly_series = pd.Series(index=returns.index, dtype=float)

    window = 63

    for i in range(len(returns)):
        if i < window:
            kelly_series.iloc[i] = 0.0
            continue

        hist = returns.iloc[i-window:i]

        mean = hist.mean()
        var = hist.var()

        kelly = mean / (var + 1e-8)
        kelly = max(0.0, kelly)

        vol = volatility.iloc[i]
        vol_scale = vol_target / max(vol, 1e-6)

        reg = regimes.iloc[i]
        reg_scale = 0.7 if reg > 0 else 1.0

        final_kelly = kelly * vol_scale * reg_scale * kelly_fraction
        final_kelly = np.clip(final_kelly, 0.05, max_position)

        kelly_series.iloc[i] = final_kelly

    return kelly_series.fillna(0.0)