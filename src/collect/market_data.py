"""
Market Data Collection Module
Fetches intraday (1h) and daily OHLCV bars using yfinance with UTC alignment.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class MarketDataCollector:
    """Collects and standardizes market data for HKEX and KRX equities."""

    def __init__(self, cache_dir: str = "data/raw"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_bars(
        self,
        ticker: str,
        lookback_days: int = 10,
        interval: str = "1h",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV price bars for a given ticker and ensure strict UTC alignment.
        
        Args:
            ticker: Yahoo Finance symbol (e.g., '0700.HK', '005930.KS')
            lookback_days: Number of days of historical data to pull
            interval: Bar resolution (e.g., '1h', '1d')
            force_refresh: Bypass cache if True
            
        Returns:
            pd.DataFrame with UTC DatetimeIndex and columns: Open, High, Low, Close, Volume
        """
        cache_file = self.cache_dir / f"prices_live_v1_{ticker.replace('.', '_')}_{interval}.parquet"
        csv_file = self.cache_dir / f"prices_live_v1_{ticker.replace('.', '_')}_{interval}.csv"

        cache_exists = cache_file.exists() or csv_file.exists()
        cache_is_fresh = False
        if cache_exists:
            cache_path = cache_file if cache_file.exists() else csv_file
            cache_is_fresh = (datetime.now(timezone.utc).timestamp() - cache_path.stat().st_mtime) < 20 * 60

        if not force_refresh and cache_is_fresh:
            try:
                if cache_file.exists():
                    df = pd.read_parquet(cache_file)
                else:
                    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
                logger.info(f"Loaded cached market data for {ticker} ({len(df)} bars)")
                return df
            except Exception as e:
                logger.warning(f"Failed to read cache for {ticker}: {e}. Refetching...")

        logger.info(f"Downloading {lookback_days}d of {interval} data for {ticker} via yfinance...")
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=lookback_days + 3)  # Buffer for weekends and holidays

        ticker_obj = yf.Ticker(ticker)
        df = ticker_obj.history(start=start_dt, end=end_dt, interval=interval)

        if df.empty:
            # Fallback to period parameter if start/end returns empty
            logger.warning(f"Start/end query returned empty for {ticker}; trying period='{lookback_days}d'...")
            df = ticker_obj.history(period=f"{lookback_days}d", interval=interval)

        if df.empty:
            raise ValueError(f"No market data returned for ticker {ticker}")

        # Keep only the requested observation window after the calendar buffer.
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        df = df.loc[df.index >= end_dt - timedelta(days=lookback_days)]
        if df.empty:
            raise ValueError(f"No {interval} market bars inside the requested {lookback_days}-day window for {ticker}")

        # Keep standard columns
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[cols].copy()
        if "Close" not in df.columns:
            raise ValueError(f"Market data for {ticker} has no Close column")
        df = df.dropna(subset=["Close"]).loc[lambda bars: bars["Close"] > 0]

        # Ensure index is timezone-aware UTC
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")

        df.index.name = "timestamp_utc"
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="last")]

        # Cache to disk
        try:
            df.to_parquet(cache_file)
        except Exception:
            df.to_csv(csv_file)

        logger.info(f"Successfully retrieved {len(df)} bars for {ticker}")
        return df

    def get_latest_price(self, ticker: str, df: Optional[pd.DataFrame] = None) -> float:
        """Returns the most recent closing price."""
        if df is None:
            df = self.fetch_bars(ticker, lookback_days=5)
        return float(df["Close"].iloc[-1])
