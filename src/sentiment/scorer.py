"""
Multilingual Sentiment & Engagement Weighting Module.
Scores Traditional Chinese (Hong Kong Cantonese slang), Korean financial slang, and English.
Computes engagement-weighted sentiment metrics per post and aggregates by price bar.
"""

from typing import Any, Dict, List, Optional, Tuple
import math
import logging
import os

logger = logging.getLogger(__name__)


class SentimentScorer:
    """Extracts sentiment polarity [-1.0, +1.0] and weights by audience engagement."""

    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        self.provider = (provider or os.getenv("SENTIMENT_PROVIDER", "gemini")).strip().lower()
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self.classifier = None
        self.last_status = "ready"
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

        if self.provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if api_key and not api_key.startswith("add-your-") and not api_key.startswith("your_"):
                from src.sentiment.gemini_classifier import GeminiSentimentClassifier

                self.classifier = GeminiSentimentClassifier(api_key=api_key, model=self.model)
            else:
                self.last_status = "missing_credentials"
                logger.warning("SENTIMENT_PROVIDER=gemini but GEMINI_API_KEY is missing")
        elif self.provider != "lexicon":
            raise ValueError("SENTIMENT_PROVIDER must be 'gemini' or 'lexicon'")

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
        """Simple, transparent multilingual keyword baseline."""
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
        """Score one post through the configured structured scorer."""
        return self.score_records([post], [], ticker=post.get("ticker", ""))[0][0]

    def score_news(self, article: Dict[str, Any]) -> Dict[str, Any]:
        """Score one news item through the configured structured scorer."""
        return self.score_records([], [article], ticker=article.get("ticker", ""))[1][0]

    def score_records(
        self,
        social_posts: List[Dict[str, Any]],
        news_articles: List[Dict[str, Any]],
        ticker: str = "",
        asset_name: str = "",
        exchange: str = "",
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Score posts and news together to reduce Gemini requests per ticker."""
        context = f"exchange={exchange}; asset={asset_name}; ticker={ticker}"
        input_records: List[Dict[str, str]] = []
        social_ids: List[str] = []
        news_ids: List[str] = []
        for index, post in enumerate(social_posts):
            item_id = f"social:{index}:{post.get('post_id', '')}"
            social_ids.append(item_id)
            input_records.append({
                "item_id": item_id,
                "kind": str(post.get("sentiment_kind") or "social post"),
                "text": str(post.get("text", "")),
            })
        for index, article in enumerate(news_articles):
            item_id = f"news:{index}:{article.get('article_id', '')}"
            news_ids.append(item_id)
            input_records.append({
                "item_id": item_id,
                "kind": "news article",
                "text": f"{article.get('title', '')}\n{article.get('text', '')}",
            })

        try:
            if self.provider == "gemini":
                if self.classifier is None:
                    raise RuntimeError("GEMINI_API_KEY is required when SENTIMENT_PROVIDER=gemini")
                labels = self.classifier.classify_records(input_records, context)
            else:
                labels = {
                    item["item_id"]: self._local_label(item["item_id"], item["text"])
                    for item in input_records
                }
            for label in labels.values():
                label.setdefault("provider", self.provider)
            self.last_status = "complete"
        except Exception:
            self.last_status = "failed"
            raise

        scored_posts = [
            self._apply_label(post, labels[item_id], base_weight=self.calculate_engagement_weight(
                views=post.get("views", 0),
                likes=post.get("likes", 0),
                reposts=post.get("reposts", 0),
                followers=post.get("author_followers", 0),
            ))
            for post, item_id in zip(social_posts, social_ids)
        ]
        scored_news = [
            self._apply_label(article, labels[item_id], base_weight=3.5)
            for article, item_id in zip(news_articles, news_ids)
        ]
        return scored_posts, scored_news

    def _local_label(self, item_id: str, text: str) -> Dict[str, Any]:
        polarity = self.score_text_native(text)
        return {
            "item_id": item_id,
            "polarity": polarity,
            "confidence": 0.7 if polarity else 0.35,
            "relevance": 1.0,
            "is_spam": False,
            "rationale": "Transparent multilingual keyword baseline.",
        }

    @staticmethod
    def _apply_label(record: Dict[str, Any], label: Dict[str, Any], base_weight: float) -> Dict[str, Any]:
        polarity = max(-1.0, min(1.0, float(label.get("polarity", 0.0))))
        confidence = max(0.0, min(1.0, float(label.get("confidence", 0.0))))
        relevance = max(0.0, min(1.0, float(label.get("relevance", 0.0))))
        is_spam = bool(label.get("is_spam", False))
        if is_spam:
            polarity = 0.0
        effective_weight = base_weight * confidence * relevance * (0.0 if is_spam else 1.0)
        result = dict(record)
        result.update({
            "sentiment_score": polarity,
            "sentiment_confidence": confidence,
            "relevance_score": relevance,
            "is_spam": is_spam,
            "sentiment_rationale": str(label.get("rationale", "")),
            "scoring_provider": str(label.get("provider", "configured")),
            "engagement_weight": base_weight,
            "sentiment_weight": round(effective_weight, 6),
            "weighted_sentiment": round(polarity * effective_weight, 6),
        })
        return result
