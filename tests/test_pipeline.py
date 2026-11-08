"""
Unit Tests for Anti-Leakage UTC Alignment, Multilingual Sentiment, and S/R Levels.
"""

from datetime import datetime, timedelta, timezone
import pandas as pd
import pytest

from src.process.align import DataAligner
from src.collect.apify_collector import ApifySocialCollector
from src.sentiment.scorer import SentimentScorer
from src.sentiment.gemini_classifier import GeminiSentimentClassifier, SentimentLabel
from src.features.levels import SupportResistanceExtractor
from src.report.summary_image import SummaryImageBuilder


def test_multilingual_sentiment_scoring():
    """Verifies that native Cantonese, Korean, and English financial slang are accurately scored."""
    scorer = SentimentScorer(provider="lexicon")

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
    scorer = SentimentScorer(provider="lexicon")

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

    after_last_bar = base_time + timedelta(hours=6)
    assert aligner.align_social_to_bars(price_df, [{
        "post_id": "future_post",
        "timestamp_utc": after_last_bar.isoformat(),
        "text": "This post is later than every available price bar.",
    }]) == []


def test_gemini_batch_cache_preserves_current_item_id(tmp_path, monkeypatch):
    """Reuses identical content labels without returning a stale record ID."""
    classifier = GeminiSentimentClassifier(
        api_key="local-test-key",
        cache_path=str(tmp_path / "gemini_cache.json"),
    )
    calls = []

    def fake_request(batch, context):
        calls.append(batch)
        return [
            SentimentLabel(
                item_id=item["item_id"],
                polarity=0.6,
                confidence=0.8,
                relevance=1.0,
                is_spam=False,
                rationale="Positive market outlook.",
            )
            for item in batch
        ]

    monkeypatch.setattr(classifier, "_request_batch", fake_request)
    first = classifier.classify_records(
        [{"item_id": "post-a", "kind": "social post", "text": "same content"}], "HKEX"
    )
    second = classifier.classify_records(
        [{"item_id": "post-b", "kind": "social post", "text": "same content"}], "HKEX"
    )

    assert len(calls) == 1
    assert first["post-a"]["item_id"] == "post-a"
    assert second["post-b"]["item_id"] == "post-b"


def test_naver_public_post_normalization_uses_kst_without_author_data():
    item = {
        "id": "public-post-1",
        "writtenAt": "2026-11-06T15:30:00",
        "title": "실적 호조로 반등 기대",
        "contentSwReplaced": "<p>삼성전자 상승 전망</p>",
        "viewCount": 120,
        "recommendCount": 8,
        "writer": {"nickname": "not-collected"},
    }
    mapped = ApifySocialCollector._map_naver_item(item, "005930.KS")
    post = ApifySocialCollector._normalize_item(
        mapped, "005930.KS", "KRX", "Naver Finance Stock Discussion", "naver_forum"
    )

    assert post is not None
    assert post["timestamp_utc"] == "2026-11-06T06:30:00+00:00"
    assert "삼성전자 상승 전망" in post["text"]
    assert post["author_name"] == ""
    assert post["views"] == 120
    assert post["likes"] == 8


@pytest.mark.parametrize(
    ("source_type", "raw_date", "expected_utc"),
    [
        ("aastocks_commentary", "2026/11/06 16:53", "2026-11-06T08:53:00+00:00"),
        ("etnet_commentary", "06/11/2026 09:05", "2026-11-06T01:05:00+00:00"),
    ],
)
def test_hong_kong_commentary_normalization_uses_hkt(source_type, raw_date, expected_utc):
    mapped = {
        "id": "hk-commentary-1",
        "date": raw_date,
        "title": "Public market commentary",
        "text": "Commentary on the listed company",
        "url": "https://example.test/article",
    }

    item = ApifySocialCollector._normalize_item(
        mapped, "0700.HK", "HKEX", source_type, source_type
    )

    assert item is not None
    assert item["timestamp_utc"] == expected_utc
    assert item["sentiment_kind"] in {"public news", "analyst commentary"}


def test_summary_image_handles_missing_exchange_rows(tmp_path):
    output = tmp_path / "summary.png"
    built = SummaryImageBuilder(str(output)).build_summary_image([], [], {})

    assert built == output
    assert output.exists()
    assert output.stat().st_size > 0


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
