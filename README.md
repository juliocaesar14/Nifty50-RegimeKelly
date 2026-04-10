# 📈 Nifty50-RegimeKelly
Regime-aware position sizing using change point detection & fractional Kelly criterion.

## 🧪 Quick Start
\`\`\`bash
# Local
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v
python run_pipeline.py

# Docker
docker build -t nifty-regime-kelly .
docker run --rm -v "${PWD}://app/data" nifty-regime-kelly
\`\`\`

## 📊 Pipeline Flow
1. **Fetch & Cache**: Downloads `^NSEI` daily data (Yahoo Finance), caches to `data/raw/`
2. **Walk-Forward Validation**: Expanding windows detect regimes & compute Kelly weights **out-of-sample**
3. **Fractional Kelly**: `Kelly = (p*b - q)/b`, scaled by `0.3`, capped at `0.25`
4. **Vectorized Backtest**: Models transaction costs (`5 bps`), computes equity curve
5. **Metrics & Visualization**: CAGR, Sharpe, MaxDD + regime/weight/equity plots

## 📦 Data
- **Source**: Yahoo Finance (`^NSEI`)
- **Frequency**: Daily (2016–2025)
- **Fields Used**: Adjusted Close → Daily Returns
- **Note**: Research prototype. Production requires licensed market data.

## 🛠 Stack
Python 3.11, `ruptures`, `yfinance`, `pytest`, Docker, GitHub Actions, Black/Isort/Ruff

## 📜 Disclaimer
Academic/research prototype. Not intended for live trading.