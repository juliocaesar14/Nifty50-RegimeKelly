import pytest
import numpy as np
import pandas as pd
from src.change_point import detect_regimes
from src.kelly_optimizer import compute_regime_kelly
from src.backtester import run_backtest
from src.walk_forward import WalkForwardValidator

@pytest.fixture
def mock_returns():
    np.random.seed(42)
    r1 = np.random.normal(0.0005, 0.008, 300)
    r2 = np.random.normal(-0.0003, 0.025, 200)
    return pd.Series(np.concatenate([r1, r2]), index=pd.date_range("2020-01-01", periods=500, freq="B"))

def test_detect_regimes_alignment(mock_returns):
    regimes = detect_regimes(mock_returns, penalty=10.0)
    assert len(regimes) == len(mock_returns)
    assert set(regimes.index) == set(mock_returns.index)

def test_kelly_bounds(mock_returns):
    regimes = pd.Series(0, index=mock_returns.index)
    # Calculate volatility for the mock data
    volatility = mock_returns.rolling(window=20).std() * np.sqrt(252)
    
    kelly = compute_regime_kelly(
        mock_returns, 
        regimes, 
        volatility=volatility,  # ✅ Fixed: Pass volatility
        kelly_fraction=0.5, 
        max_position=0.3
    )
    assert (kelly >= 0.0).all()
    assert (kelly <= 0.3).all()

def test_backtest_shape(mock_returns):
    kelly = pd.Series(0.15, index=mock_returns.index)
    bt = run_backtest(mock_returns, kelly, txn_cost_bps=5.0)
    assert bt.shape == (len(mock_returns), 4)
    assert "equity_curve" in bt.columns

def test_walk_forward_output(mock_returns):
    wf = WalkForwardValidator(mock_returns, train_initial=300, step=20)
    oos = wf.run()
    assert len(oos) > 0
    assert oos.notna().all()
    assert (oos >= 0.0).all() and (oos <= 0.25).all()