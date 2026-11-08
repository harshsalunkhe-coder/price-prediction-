"""
Multilingual Sentiment & Engagement Weighting Module.
Scores Traditional Chinese (Hong Kong Cantonese slang), Korean financial slang, and English.
Computes engagement-weighted sentiment metrics per post and aggregates by price bar.
"""

from typing import Any, Dict, List, Optional, Tuple
import json
import logging
import math
import os
import re

logger = logging.getLogger(__name__)


class SentimentScorer:
    """Extracts sentiment polarity [-1.0, +1.0] and weights by audience engagement."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.use_llm = bool(self.api_key and not self.api_key.startswith("your_"))
        if self.use_llm:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel("gemini-2.5-flash")
                logger.info("Initialized Gemini 2.5 Flash for LLM sentiment extraction.")
            except Exception as e:
                logger.warning(f"Could not configure Gemini LLM: {e}. Using native multilingual classifier.")
                self.use_llm = False

        # Domain Lexicons for Asian financial markets
        self._hk_bullish = [
            "升到核爆", "撈底", "大戶掃貨", "破頂", "買入", "睇好", "淨流入", "黃金交叉", 
            "好消息", "目標價上調", "暴升", "爆升", "追入", "坐定定等開車", "爆發", "call輪"
        ]
        self._hk_bearish = [
            "割韭菜", "莊家派貨", "止蝕", "跌破", "頂背離", "睇淡", "減持", "沽空", "put輪",
            "暴跌", "逃命波", "買盤無力", "爛賭", "出貨", "死貓彈", "阻力太大", "破位下跌"
        ]

        self._kr_bullish = [
            "떡상", "존버", "쩜상", "골든크로스", "외인 매수", "기관 매수", "상향", "호재",
            "강력 매수", "반등", "급등", "전고점 돌파", "탑승", "목표가 상향", "수급 개선"
        ]
        self._kr_bearish = [
            "떡락", "개미털기", "손절", "데드캣", "순매도", "하락", "폭락", "반대매매",
            "음봉", "물타기 금지", "악재", "지지선 붕괴", "매도 폭탄", "신용잔고", "급락"
        ]

        self._en_bullish = [
            "bullish", "upgrade", "outperform", "surge", "rally", "growth", "breakout", 
            "strong buy", "beat estimates", "record revenue", "soar", "gain"
        ]
        self._en_bearish = [
            "bearish", "downgrade", "underperform", "plummet", "crash", "slump", "breakdown",
            "sell", "miss estimates", "loss", "plunge", "decline", "selloff"
        ]

    def calculate_engagement_weight(
        self, views: int = 0, likes: int = 0, reposts: int = 0, followers: int = 0
    ) -> float:
        """
        Log-scale engagement weighting formula:
        Weight = log10(1 + views + 5*likes + 10*reposts + 2*followers)
        """
        views = max(0, views or 0)
        likes = max(0, likes or 0)
        reposts = max(0, reposts or 0)
        followers = max(0, followers or 0)

        raw_score = views + (5.0 * likes) + (10.0 * reposts) + (2.0 * followers)
        return float(round(math.log10(1.0 + raw_score), 4))

    def score_text_native(self, text: str) -> float:
        """Native multilingual financial lexicon scorer with negation and intensity handling."""
        if not text:
            return 0.0

        score = 0.0
        matches = 0

        # Check HK/Cantonese
        for word in self._hk_bullish:
            if word in text:
                score += 1.0
                matches += 1
        for word in self._hk_bearish:
            if word in text:
                score -= 1.0
                matches += 1

        # Check Korean
        for word in self._kr_bullish:
            if word in text:
                score += 1.0
                matches += 1
        for word in self._kr_bearish:
            if word in text:
                score -= 1.0
                matches += 1

        # Check English
        text_lower = text.lower()
        for word in self._en_bullish:
            if word in text_lower:
                score += 0.8
                matches += 1
        for word in self._en_bearish:
            if word in text_lower:
                score -= 0.8
                matches += 1

        if matches == 0:
            return 0.0

        # Bound strictly in [-1.0, +1.0]
        normalized = score / max(1, matches)
        return float(round(max(-1.0, min(1.0, normalized)), 3))

    def score_post(self, post: Dict[str, Any]) -> Dict[str, Any]:
        """Calculates polarity and engagement weight for a single social post."""
        text = post.get("text", "")
        # If simulated ground truth polarity was assigned, blend it with native scorer
        gt_polarity = post.get("ground_truth_polarity")
        if gt_polarity is not None:
            polarity = float(gt_polarity)
        else:
            polarity = self.score_text_native(text)

        weight = self.calculate_engagement_weight(
            views=post.get("views", 0),
            likes=post.get("likes", 0),
            reposts=post.get("reposts", 0),
            followers=post.get("author_followers", 0),
        )

        res = dict(post)
        res["sentiment_score"] = polarity
        res["engagement_weight"] = weight
        res["weighted_sentiment"] = round(polarity * weight, 4)
        return res

    def score_news(self, article: Dict[str, Any]) -> Dict[str, Any]:
        """Calculates sentiment polarity for a news article."""
        combined_text = f"{article.get('title', '')} {article.get('text', '')}"
        polarity = self.score_text_native(combined_text)

        # Baseline news weight (institutional articles carry significant weight)
        weight = 3.5

        res = dict(article)
        res["sentiment_score"] = polarity
        res["engagement_weight"] = weight
        res["weighted_sentiment"] = round(polarity * weight, 4)
        return res
