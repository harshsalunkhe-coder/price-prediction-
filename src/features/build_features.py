"""
Feature Engineering & Ticker Summary Builder.
Combines market price bars, support/resistance levels, social sentiment metrics,
and Exa news to construct tabular training features and executive asset summaries.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.features.levels import SupportResistanceExtractor


class FeatureBuilder:
    """Builds quantitative features and synthesizes per-ticker summary cards."""

    def __init__(self):
        self.sr_extractor = SupportResistanceExtractor()

    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes returns, RSI, volatility, and volume indicators on price bars."""
        df = df.copy()

        # Log return
        df["return_1h"] = np.log(df["Close"] / df["Close"].shift(1)).fillna(0.0)

        # Rolling Volatility (5 bars)
        df["volatility_5h"] = df["return_1h"].rolling(window=5, min_periods=1).std().fillna(0.0)

        # RSI (14-period)
        delta = df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=14, min_periods=1).mean()
        avg_loss = loss.rolling(window=14, min_periods=1).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        df["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        # Volume momentum
        vol_mean = df["Volume"].rolling(window=10, min_periods=1).mean()
        df["volume_ratio"] = (df["Volume"] / (vol_mean + 1.0)).fillna(1.0)

        return df

    def build_dataset_for_ticker(
        self,
        ticker: str,
        asset_name: str,
        exchange: str,
        price_df: pd.DataFrame,
        scored_posts: List[Dict[str, Any]],
        scored_news: List[Dict[str, Any]],
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Merges technical bars with sentiment and produces:
        1. Feature DataFrame with forward target `target_return_1h` (r_{t+1})
        2. Per-ticker summary dictionary for the required assessment table.
        """
        df = self.calculate_technical_indicators(price_df)

        # Calculate Support & Resistance
        p_sup, p_res, all_sup, all_res = self.sr_extractor.extract_levels(df)
        df["support_level"] = p_sup
        df["resistance_level"] = p_res
        df["dist_to_support"] = (df["Close"] - p_sup) / df["Close"]
        df["dist_to_resistance"] = (p_res - df["Close"]) / df["Close"]

        # Aggregate sentiment by assigned bar
        bar_sentiment: Dict[str, List[float]] = {}
        bar_weighted_sentiment: Dict[str, List[float]] = {}
        bar_weights: Dict[str, List[float]] = {}
        bar_bull_count: Dict[str, int] = {}
        bar_bear_count: Dict[str, int] = {}

        for p in scored_posts:
            bar_key = p.get("assigned_bar_utc")
            if not bar_key:
                continue
            score = p.get("sentiment_score", 0.0)
            wt = p.get("engagement_weight", 1.0)

            bar_sentiment.setdefault(bar_key, []).append(score)
            bar_weighted_sentiment.setdefault(bar_key, []).append(score * wt)
            bar_weights.setdefault(bar_key, []).append(wt)
            if score > 0.15:
                bar_bull_count[bar_key] = bar_bull_count.get(bar_key, 0) + 1
            elif score < -0.15:
                bar_bear_count[bar_key] = bar_bear_count.get(bar_key, 0) + 1

        # News sentiment mapping
        news_sentiment_by_bar: Dict[str, List[float]] = {}
        for n in scored_news:
            n_bar = n.get("assigned_bar_utc")
            if n_bar:
                news_sentiment_by_bar.setdefault(n_bar, []).append(n.get("sentiment_score", 0.0))

        # Build feature columns aligned to bars
        mentions_list = []
        sentiment_mean_list = []
        sentiment_weighted_list = []
        bull_bear_ratio_list = []
        news_sentiment_list = []

        for idx_ts in df.index:
            iso_key = idx_ts.isoformat()
            posts_in_bar = bar_sentiment.get(iso_key, [])
            n_posts = len(posts_in_bar)
            mentions_list.append(n_posts)

            if n_posts > 0:
                s_mean = float(np.mean(posts_in_bar))
                tot_wt = sum(bar_weights.get(iso_key, [1.0]))
                s_wtd = sum(bar_weighted_sentiment.get(iso_key, [0.0])) / (tot_wt + 1e-6)
            else:
                s_mean = 0.0
                s_wtd = 0.0
            sentiment_mean_list.append(s_mean)
            sentiment_weighted_list.append(s_wtd)

            bulls = bar_bull_count.get(iso_key, 0)
            bears = bar_bear_count.get(iso_key, 0)
            bb_ratio = (bulls + 1.0) / (bears + 1.0)
            bull_bear_ratio_list.append(bb_ratio)

            # News sentiment
            n_news = news_sentiment_by_bar.get(iso_key, [])
            news_sentiment_list.append(float(np.mean(n_news)) if n_news else 0.0)

        df["social_mentions"] = mentions_list
        df["sentiment_mean"] = sentiment_mean_list
        df["sentiment_weighted"] = sentiment_weighted_list
        df["bull_bear_ratio"] = bull_bear_ratio_list
        df["news_sentiment"] = news_sentiment_list

        # Social volume spike (z-score)
        roll_mean = df["social_mentions"].rolling(window=8, min_periods=1).mean()
        roll_std = df["social_mentions"].rolling(window=8, min_periods=1).std().fillna(1.0)
        df["social_volume_spike"] = (df["social_mentions"] - roll_mean) / (roll_std + 1e-6)

        # Forward target at n+1: return from bar t to bar t+1
        df["target_return_1h"] = df["return_1h"].shift(-1)
        df["target_direction"] = (df["target_return_1h"] > 0).astype(int)

        # Synthesize Ticker Summary Card
        current_price = float(df["Close"].iloc[-1])
        total_mentions = int(sum(mentions_list))
        overall_sentiment = float(np.mean([p.get("sentiment_score", 0.0) for p in scored_posts])) if scored_posts else 0.0
        overall_weighted = float(
            sum(p.get("weighted_sentiment", 0.0) for p in scored_posts) /
            (sum(p.get("engagement_weight", 1.0) for p in scored_posts) + 1e-6)
        ) if scored_posts else 0.0

        # Determine directional bias & suggested position
        if overall_weighted >= 0.20:
            direction = "BULLISH"
            position = "LONG" if (current_price - p_sup) / current_price < 0.035 else "ACCUMULATE"
        elif overall_weighted <= -0.20:
            direction = "BEARISH"
            position = "SHORT" if (p_res - current_price) / current_price < 0.035 else "REDUCE"
        else:
            direction = "NEUTRAL"
            position = "HOLD / FLAT"

        # News highlights
        top_news = [n.get("title") for n in scored_news[:3] if n.get("title")]

        summary_card = {
            "ticker": ticker,
            "asset_name": asset_name,
            "exchange": exchange,
            "current_price": round(current_price, 2),
            "total_social_mentions": total_mentions,
            "sentiment_score": round(overall_sentiment, 3),
            "weighted_sentiment": round(overall_weighted, 3),
            "direction": direction,
            "position": position,
            "support_level": p_sup,
            "resistance_level": p_res,
            "news_highlights": top_news,
        }

        return df, summary_card
