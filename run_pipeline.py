import logging
import yaml
from pathlib import Path
import pandas as pd
from src.data_loader import fetch_and_prepare
from src.change_point import detect_regimes
from src.backtester import run_backtest
from src.metrics import calc_metrics
from src.visualize import plot_regimes_and_equity
from src.walk_forward import WalkForwardValidator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def load_config(path: str = "configs/params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_config()
    data_cfg = cfg["data"]
    wf_cfg = cfg["walk_forward"]
    kelly_cfg = cfg["kelly"]
    bt_cfg = cfg["backtest"]

    logging.info("📥 Fetching & preparing data...")
    df = fetch_and_prepare(**data_cfg)
    returns = df["daily_ret"]

    logging.info("🔍 Running Walk-Forward Validation...")
    wf = WalkForwardValidator(
        returns, 
        train_initial=wf_cfg["train_initial"], 
        step=wf_cfg["step"], 
        penalty=cfg["change_point"]["penalty"]
    )
    kelly_oos = wf.run()

    logging.info("📊 Running Backtest with Transaction Costs...")
    bt = run_backtest(df['daily_ret'], kelly_oos, txn_cost_bps=bt_cfg["txn_cost_bps"])

    bh_metrics = calc_metrics(returns, periods_per_year=bt_cfg["periods_per_year"])
    strat_metrics = calc_metrics(bt["portfolio_returns"], periods_per_year=bt_cfg["periods_per_year"])

    print("\n📈 Buy & Hold Metrics:", bh_metrics)
    print("📉 Regime-Kelly Metrics:", strat_metrics)

    # Plot regimes using historical detection (for visualization only)
    hist_regimes = detect_regimes(returns, penalty=cfg["change_point"]["penalty"])
    plot_regimes_and_equity(df["Close"], hist_regimes, bt)
    bt.to_csv("data/processed/backtest_walkforward.csv")
    logging.info("✅ Pipeline complete. Results saved to data/processed/")

if __name__ == "__main__":
    main()