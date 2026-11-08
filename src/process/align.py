"""
Data Cleaning & UTC Alignment Module.
Enforces strict anti-leakage rules, aligns social/news timestamps to OHLCV bars,
and rolls weekend/after-hours posts forward to the next trading bar.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple
import logging
import pandas as pd

logger = logging.getLogger(__name__)


class DataAligner:
    """Synchronizes multi-source alternative data with market price bars."""

    @staticmethod
    def parse_to_utc(dt_val: Any) -> pd.Timestamp:
        """Converts arbitrary timestamp strings/dates to timezone-aware UTC pd.Timestamp."""
        if isinstance(dt_val, pd.Timestamp):
            if dt_val.tz is None:
                return dt_val.tz_localize("UTC")
            return dt_val.tz_convert("UTC")

        ts = pd.to_datetime(dt_val)
        if ts.tz is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts

    def align_social_to_bars(
        self, price_df: pd.DataFrame, social_posts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Maps each social post to the appropriate price bar.
        
        Anti-Leakage Rule:
        A post published at timestamp `t_post` CANNOT be used to predict the bar that
        ended prior to `t_post`.
        
        If bar timestamps represent the bar END time (or start time):
        We map `t_post` to the earliest price bar where `bar_time >= t_post`.
        If `t_post` is after the latest available bar, it is assigned to the current active interval.
        """
        if price_df.empty or not social_posts:
            return social_posts

        bar_timestamps = sorted(price_df.index.tolist())
        aligned_posts = []

        for post in social_posts:
            post_copy = dict(post)
            try:
                p_time = self.parse_to_utc(post.get("timestamp_utc"))
            except Exception:
                logger.debug("Skipping social record without a parseable publication time")
                continue

            post_copy["parsed_utc"] = p_time

            # Find matching bar: first bar timestamp that is >= post_time
            assigned_bar = None
            for b_time in bar_timestamps:
                if b_time >= p_time:
                    assigned_bar = b_time
                    break

            # Future observations cannot be written back onto the last bar.
            if assigned_bar is None:
                continue

            post_copy["assigned_bar_utc"] = assigned_bar.isoformat()
            aligned_posts.append(post_copy)

        return aligned_posts

    def align_news_to_bars(
        self, price_df: pd.DataFrame, news_articles: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Maps news items to price bars using the same anti-leakage guarantee."""
        if price_df.empty or not news_articles:
            return news_articles

        bar_timestamps = sorted(price_df.index.tolist())
        aligned_news = []

        for article in news_articles:
            art_copy = dict(article)
            try:
                a_time = self.parse_to_utc(article.get("published_date_utc"))
            except Exception:
                logger.debug("Skipping news record without a parseable publication time")
                continue

            art_copy["parsed_utc"] = a_time

            assigned_bar = None
            for b_time in bar_timestamps:
                if b_time >= a_time:
                    assigned_bar = b_time
                    break

            if assigned_bar is None:
                continue

            art_copy["assigned_bar_utc"] = assigned_bar.isoformat()
            aligned_news.append(art_copy)

        return aligned_news
