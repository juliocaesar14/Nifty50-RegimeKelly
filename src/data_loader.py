import yfinance as yf
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def fetch_and_prepare(
    ticker: str = "^NSEI",
    start: str = "2016-01-01",
    end: str = "2025-12-31",
    data_dir: str = "data"
) -> pd.DataFrame:
    """Fetch index data, cache it, compute daily returns, and return processed DataFrame."""
    raw_path = Path(data_dir) / "raw" / "nifty_daily.csv"
    proc_path = Path(data_dir) / "processed" / "nifty_processed.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    proc_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_path.exists():
        logger.info("Loading cached raw data...")
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
    else:
        logger.info("Downloading data from Yahoo Finance...")
        df = yf.download(ticker, start=start, end=end, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Close"])
        df.to_csv(raw_path)

    proc = df[["Close"]].copy()
    proc["daily_ret"] = proc["Close"].pct_change()
    proc = proc.dropna()
    proc.to_csv(proc_path)
    logger.info(f"Prepared {len(proc)} trading days of returns.")
    return proc