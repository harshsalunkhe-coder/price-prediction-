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

        # MACD histogram captures the difference between short and long EMA
        # momentum. It remains in price units, so models are fitted per ticker.
        ema_fast = df["Close"].ewm(span=12, adjust=False, min_periods=1).mean()
        ema_slow = df["Close"].ewm(span=26, adjust=False, min_periods=1).mean()
        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False, min_periods=1).mean()
        df["macd_histogram"] = df["macd"] - df["macd_signal"]

        # Yahoo Finance does not expose trade-side volume. Use signed candle
        # volume as a clearly named proxy, normalized by average volume.
        candle_direction = np.sign(df["Close"] - df["Open"].fillna(df["Close"]))
        signed_volume = candle_direction * df["Volume"].fillna(0.0)
        df["volume_delta_ratio"] = signed_volume / (vol_mean + 1.0)

        return df

    def build_dataset_for_ticker(
        self,
        ticker: str,
        asset_name: str,
        exchange: str,
        price_df: pd.DataFrame,
        scored_posts: List[Dict[str, Any]],
        scored_news: List[Dict[str, Any]],
        summary_posts: Optional[List[Dict[str, Any]]] = None,
        summary_news: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Merges technical bars with sentiment and produces:
        1. Feature DataFrame with forward target `target_return_1h` (r_{t+1})
        2. Per-ticker summary dictionary for the required assessment table.
        """
        df = self.calculate_technical_indicators(price_df)

        # Calculate each bar's levels from past bars only. Reusing levels
        # extracted from the full dataset would leak future highs/lows into
        # earlier model rows.
        supports: List[float] = []
        resistances: List[float] = []
        for idx in range(len(df)):
            history = df.iloc[max(0, idx - 47):idx + 1]
            support, resistance, _, _ = self.sr_extractor.extract_levels(history)
            supports.append(support)
            resistances.append(resistance)
        p_sup, p_res = supports[-1], resistances[-1]
        df["support_level"] = supports
        df["resistance_level"] = resistances
        df["dist_to_support"] = (df["Close"] - df["support_level"]) / df["Close"]
        df["dist_to_resistance"] = (df["resistance_level"] - df["Close"]) / df["Close"]

        # Aggregate sentiment by assigned bar
        bar_sentiment: Dict[str, List[float]] = {}
        bar_weighted_sentiment: Dict[str, List[float]] = {}
        bar_weights: Dict[str, List[float]] = {}
        bar_bull_count: Dict[str, int] = {}
        bar_bear_count: Dict[str, int] = {}
        bar_dispersion: Dict[str, List[float]] = {}
        bar_total_mentions: Dict[str, int] = {}
        display_posts = summary_posts if summary_posts is not None else scored_posts
        display_news = summary_news if summary_news is not None else scored_news

        for p in scored_posts:
            bar_key = p.get("assigned_bar_utc")
            if not bar_key:
                continue
            bar_total_mentions[bar_key] = bar_total_mentions.get(bar_key, 0) + 1
            if p.get("is_spam", False) or p.get("relevance_score", 1.0) < 0.25:
                continue
            score = p.get("sentiment_score", 0.0)
            wt = p.get("sentiment_weight", p.get("engagement_weight", 1.0))

            bar_sentiment.setdefault(bar_key, []).append(score)
            bar_dispersion.setdefault(bar_key, []).append(score)
            bar_weighted_sentiment.setdefault(bar_key, []).append(p.get("weighted_sentiment", score * wt))
            bar_weights.setdefault(bar_key, []).append(wt)
            if score > 0.15:
                bar_bull_count[bar_key] = bar_bull_count.get(bar_key, 0) + 1
            elif score < -0.15:
                bar_bear_count[bar_key] = bar_bear_count.get(bar_key, 0) + 1

        # News sentiment mapping
        news_sentiment_by_bar: Dict[str, List[float]] = {}
        news_weight_by_bar: Dict[str, List[float]] = {}
        for n in scored_news:
            n_bar = n.get("assigned_bar_utc")
            if n_bar and not n.get("is_spam", False) and n.get("relevance_score", 1.0) >= 0.25:
                news_sentiment_by_bar.setdefault(n_bar, []).append(n.get("weighted_sentiment", 0.0))
                news_weight_by_bar.setdefault(n_bar, []).append(n.get("sentiment_weight", n.get("engagement_weight", 1.0)))

        # Build feature columns aligned to bars
        mentions_list = []
        sentiment_mean_list = []
        sentiment_weighted_list = []
        bull_bear_ratio_list = []
        news_sentiment_list = []
        sentiment_dispersion_list = []

        for idx_ts in df.index:
            iso_key = idx_ts.isoformat()
            posts_in_bar = bar_sentiment.get(iso_key, [])
            n_posts = bar_total_mentions.get(iso_key, 0)
            mentions_list.append(n_posts)

            if posts_in_bar:
                s_mean = float(np.mean(posts_in_bar))
                tot_wt = sum(bar_weights.get(iso_key, [1.0]))
                s_wtd = sum(bar_weighted_sentiment.get(iso_key, [0.0])) / (tot_wt + 1e-6)
            else:
                s_mean = 0.0
                s_wtd = 0.0
            sentiment_mean_list.append(s_mean)
            sentiment_weighted_list.append(s_wtd)
            sentiment_dispersion_list.append(
                float(np.std(bar_dispersion.get(iso_key, []), ddof=0))
                if len(bar_dispersion.get(iso_key, [])) > 1 else 0.0
            )

            bulls = bar_bull_count.get(iso_key, 0)
            bears = bar_bear_count.get(iso_key, 0)
            bb_ratio = (bulls + 1.0) / (bears + 1.0)
            bull_bear_ratio_list.append(bb_ratio)

            # News sentiment
            n_news = news_sentiment_by_bar.get(iso_key, [])
            n_weights = news_weight_by_bar.get(iso_key, [])
            news_sentiment_list.append(
                float(sum(n_news) / (sum(n_weights) + 1e-6))
                if n_news and sum(n_weights) > 0 else 0.0
            )

        df["social_mentions"] = mentions_list
        df["sentiment_mean"] = sentiment_mean_list
        df["sentiment_weighted"] = sentiment_weighted_list
        df["sentiment_dispersion"] = sentiment_dispersion_list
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
        total_mentions = len(display_posts)
        social_source_names = sorted({str(p.get("source")) for p in display_posts if p.get("source")})
        eligible_posts = [p for p in display_posts if not p.get("is_spam", False) and p.get("relevance_score", 1.0) >= 0.25]
        overall_sentiment = float(np.mean([p.get("sentiment_score", 0.0) for p in eligible_posts])) if eligible_posts else None
        total_sentiment_weight = sum(p.get("sentiment_weight", p.get("engagement_weight", 1.0)) for p in eligible_posts)
        overall_weighted = (
            float(sum(p.get("weighted_sentiment", 0.0) for p in eligible_posts) / total_sentiment_weight)
            if eligible_posts and total_sentiment_weight > 0 else None
        )

        # Determine directional bias & suggested position
        if len(df) >= 6:
            sentiment_velocity = float(
                df["sentiment_weighted"].tail(3).mean()
                - df["sentiment_weighted"].iloc[-6:-3].mean()
            )
        else:
            sentiment_velocity = 0.0
        latest_rsi = float(df["rsi_14"].iloc[-1])
        distance_to_resistance = (p_res - current_price) / max(current_price, 1e-12)

        if overall_weighted is None:
            direction = "NO DATA"
            position = "N/A"
        elif overall_weighted >= 0.85 and distance_to_resistance <= 0.025 and latest_rsi >= 75:
            direction = "BULLISH"
            position = "FADE / TAKE-PROFIT CAUTION"
        elif overall_weighted >= 0.25:
            direction = "BULLISH"
            position = "LONG" if sentiment_velocity > 0 and current_price > p_sup else "WATCH"
        elif overall_weighted <= -0.25:
            direction = "BEARISH"
            position = "SHORT" if sentiment_velocity < 0 and current_price < p_res else "WATCH / REDUCE"
        else:
            direction = "NEUTRAL"
            position = "HOLD / FLAT"

        # News highlights
        top_news = [n.get("title") for n in display_news if n.get("title") and not n.get("is_spam", False) and n.get("relevance_score", 1.0) >= 0.25][:3]

        summary_card = {
            "ticker": ticker,
            "asset_name": asset_name,
            "exchange": exchange,
            "current_price": round(current_price, 2),
            "total_social_mentions": total_mentions,
            "sentiment_score": round(overall_sentiment, 3) if overall_sentiment is not None else None,
            "weighted_sentiment": round(overall_weighted, 3) if overall_weighted is not None else None,
            "sentiment_dispersion": round(float(np.std([p.get("sentiment_score", 0.0) for p in eligible_posts])), 3) if len(eligible_posts) > 1 else 0.0,
            "sentiment_velocity": round(sentiment_velocity, 4),
            "direction": direction,
            "position": position,
            "social_data_status": "available" if display_posts else "no_data",
            "aligned_social_post_count": len(scored_posts),
            "social_source_names": social_source_names,
            "social_sources_with_posts": len(social_source_names),
            "news_data_status": "available" if display_news else "no_data",
            "support_level": p_sup,
            "resistance_level": p_res,
            "news_highlights": top_news,
        }

        return df, summary_card
