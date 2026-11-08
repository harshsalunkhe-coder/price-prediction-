"""
Unit Tests for Anti-Leakage UTC Alignment, Multilingual Sentiment, and S/R Levels.
"""

from datetime import datetime, timedelta, timezone
import pandas as pd
import pytest

from src.process.align import DataAligner
from src.sentiment.scorer import SentimentScorer
from src.features.levels import SupportResistanceExtractor


def test_multilingual_sentiment_scoring():
    """Verifies that native Cantonese, Korean, and English financial slang are accurately scored."""
    scorer = SentimentScorer()

    # Cantonese / HK slang
    hk_bull = "0700 業績超預期，升到核爆，大戶掃貨！"
    hk_bear = "走勢破位下跌，莊家派貨，小心割韭菜！"
    assert scorer.score_text_native(hk_bull) > 0.4
    assert scorer.score_text_native(hk_bear) < -0.4

    # Korean / KRX slang
    kr_bull = "외인 기관 양매수 들어옵니다 전고점 뚫고 떡상 가자 🚀"
    kr_bear = "매도 폭탄 터졌네요 지지선 붕괴되고 떡락장입니다"
    assert scorer.score_text_native(kr_bull) > 0.4
    assert scorer.score_text_native(kr_bear) < -0.4

    # Neutral text
    assert abs(scorer.score_text_native("Today is a regular trading session.")) < 0.15


def test_engagement_weighting():
    """Verifies logarithmic audience scaling."""
    scorer = SentimentScorer()

    low_wt = scorer.calculate_engagement_weight(views=10, likes=0, reposts=0, followers=0)
    high_wt = scorer.calculate_engagement_weight(views=50000, likes=1200, reposts=400, followers=25000)

    assert high_wt > low_wt
    assert high_wt > 4.0 # log10(>10,000) > 4


def test_anti_leakage_utc_alignment():
    """Assures no future post timestamp leaks into an earlier price bar."""
    aligner = DataAligner()

    base_time = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
    bar_times = [base_time + timedelta(hours=i) for i in range(5)]
    price_df = pd.DataFrame(
        {"Close": [100.0, 101.0, 102.0, 101.5, 103.0]},
        index=pd.DatetimeIndex(bar_times, tz="UTC")
    )

    # Post occurred at 10:15 UTC (between bar 10:00 and bar 11:00)
    post_time = base_time + timedelta(hours=1, minutes=15)
    posts = [{
        "post_id": "test_1",
        "timestamp_utc": post_time.isoformat(),
        "text": "Bullish breakout happening!",
    }]

    aligned = aligner.align_social_to_bars(price_df, posts)
    assigned_bar = datetime.fromisoformat(aligned[0]["assigned_bar_utc"])

    # Strict anti-leakage assertion: post cannot be assigned to 09:00 or 10:00 bar
    assert assigned_bar >= post_time


def test_support_resistance_boundaries():
    """Assures that Support <= Current Price <= Resistance under normal conditions."""
    extractor = SupportResistanceExtractor()

    prices = [100.0, 102.0, 99.0, 105.0, 103.0, 97.0, 104.0, 106.0, 102.0, 108.0, 105.0]
    df = pd.DataFrame({
        "High": [p * 1.01 for p in prices],
        "Low": [p * 0.99 for p in prices],
        "Close": prices,
    })

    curr_price = prices[-1]
    sup, res, _, _ = extractor.extract_levels(df)

    assert sup <= curr_price
    assert res >= curr_price
