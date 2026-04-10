import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np

def plot_regimes_and_equity(
    prices: pd.Series,
    regimes: pd.Series,
    bt_df: pd.DataFrame,
    save_path: str = "data/processed/regime_kelly_plot.png"
) -> None:
    # 1. Clean & align data for plotting
    plot_df = bt_df.dropna(subset=["equity_curve", "kelly_weight"]).copy()
    prices = prices[plot_df.index]
    regimes = regimes[plot_df.index]

    # 2. Calculate benchmark equity & strategy drawdown
    bh_equity = (1 + plot_df["nifty_returns"]).cumprod()
    rolling_max = plot_df["equity_curve"].cummax()
    drawdown = (plot_df["equity_curve"] - rolling_max) / rolling_max

    # 3. Create figure with optimized layout
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), 
                             gridspec_kw={'height_ratios': [2, 1, 1.5]}, sharex=True)
    fig.suptitle("Nifty 50 Regime-Aware Kelly Strategy", fontsize=16, fontweight='bold', y=0.98)

    # ─── PANEL 1: Price & Regime Background ───
    ax0 = axes[0]
    ax0.plot(prices.index, prices, color="#2C3E50", linewidth=1.5, label="Nifty 50 Close")
    unique_regs = sorted(regimes.dropna().unique())
    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0.2, 0.8, len(unique_regs)))
    legend_patches = []
    for i, reg in enumerate(unique_regs):
        mask = regimes == reg
        if mask.any():
            start, end = mask.index[0], mask.index[-1]
            ax0.axvspan(start, end, alpha=0.15, color=colors[i])
            legend_patches.append(plt.Line2D([0], [0], color=colors[i], lw=4, label=f"Regime {int(reg)}"))
    ax0.legend(handles=legend_patches, loc="upper left", framealpha=0.9)
    ax0.set_ylabel("Price (₹)", fontsize=12)
    ax0.grid(True, alpha=0.3, linestyle="--")
    ax0.set_title("Market Price & Structural Regimes", fontsize=13)

    # ─── PANEL 2: Kelly Allocation ───
    ax1 = axes[1]
    kelly = plot_df["kelly_weight"].fillna(0.0)
    ax1.plot(kelly.index, kelly, color="#3498DB", linewidth=1.5, drawstyle="steps-post")
    ax1.fill_between(kelly.index, 0, kelly, alpha=0.2, color="#3498DB")
    ax1.axhline(0.0, color="#E74C3C", linestyle="--", alpha=0.7, linewidth=1)
    ax1.set_ylabel("Position Size", fontsize=12)
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.set_title("Dynamic Kelly Allocation", fontsize=13)
    ax1.set_ylim(bottom=0)

    # ─── PANEL 3: Equity Curve & Drawdown ───
    ax2 = axes[2]
    ax2.plot(bh_equity.index, bh_equity, color="#95A5A6", linewidth=1.5, label="Buy & Hold")
    ax2.plot(plot_df.index, plot_df["equity_curve"], color="#27AE60", linewidth=2, label="Regime-Kelly")
    ax2.set_ylabel("Portfolio Value (₹)", fontsize=12)
    ax2.grid(True, alpha=0.3, linestyle="--")
    ax2.legend(loc="upper left", framealpha=0.9)

    # Drawdown overlay (inverted y-axis)
    ax2_dd = ax2.twinx()
    ax2_dd.fill_between(drawdown.index, drawdown, 0, color="#E74C3C", alpha=0.3, label="Drawdown")
    ax2_dd.set_ylabel("Drawdown (%)", fontsize=12)
    ax2_dd.set_ylim(-0.5, 0.05)
    ax2_dd.invert_yaxis()
    ax2_dd.grid(False)
    ax2_dd.legend(loc="lower right", framealpha=0.8)

    # ─── X-AXIS FORMATTING ───
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    fig.autofmt_xdate()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 Professional plot saved to {save_path}")