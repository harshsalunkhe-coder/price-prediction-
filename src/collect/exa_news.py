"""Fetch recent, source-linked financial news from the Exa Search API."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import logging
import os

logger = logging.getLogger(__name__)


class ExaNewsCollector:
    """Ingests recent news without substituting generated article text."""

    def __init__(self, api_key: Optional[str] = None, cache_dir: str = "data/raw"):
        self.api_key = api_key or os.getenv("EXA_API_KEY")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = None
        self.last_status = "not_run"
        if self.api_key and not self.api_key.startswith("your_"):
            try:
                from exa_py import Exa

                self.client = Exa(api_key=self.api_key)
            except Exception as exc:
                logger.warning("Exa client could not be initialized: %s", exc)

    def fetch_news(
        self,
        ticker: str,
        asset_name: str,
        keywords: List[str],
        lookback_days: int = 10,
        max_results: int = 8,
        force_refresh: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return Exa articles published in the requested UTC lookback window."""
        if self.client is None:
            self.last_status = "missing_credentials"
            logger.warning("EXA_API_KEY is missing; news collection skipped for %s", ticker)
            return []

        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=lookback_days)
        query_terms = " ".join(keywords[:4])
        query = f'"{ticker}" {asset_name} {query_terms} stock financial news'
        cache_file = self.cache_dir / f"news_live_v1_{ticker.replace('.', '_')}.json"

        try:
            response = self.client.search(
                query=query,
                category="news",
                start_published_date=cutoff.date().isoformat(),
                num_results=max_results,
                contents={"text": {"max_characters": 1500}, "highlights": True},
            )
        except Exception as exc:
            self.last_status = "failed"
            error_message = str(exc)
            if self.api_key:
                error_message = error_message.replace(self.api_key, "[redacted]")
            logger.warning("Exa search failed for %s: %s", ticker, error_message[:500])
            return []

        articles: List[Dict[str, Any]] = []
        for idx, result in enumerate(getattr(response, "results", []) or []):
            raw_date = getattr(result, "published_date", None)
            if not raw_date:
                # Exa publish dates are best-effort. Undated items cannot be
                # safely assigned to a historical bar, so they are excluded.
                continue
            try:
                published = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00"))
                if published.tzinfo is None:
                    published = published.replace(tzinfo=timezone.utc)
                published = published.astimezone(timezone.utc)
            except (TypeError, ValueError, OverflowError):
                continue
            if not cutoff <= published <= now:
                continue

            highlights = getattr(result, "highlights", None) or []
            text = getattr(result, "text", None) or (highlights[0] if highlights else "")
            articles.append({
                "article_id": str(getattr(result, "id", None) or f"exa_{ticker}_{idx}"),
                "ticker": ticker,
                "title": getattr(result, "title", None) or "",
                "url": getattr(result, "url", None) or "",
                "published_date_utc": published.isoformat(),
                "text": text,
                "author": getattr(result, "author", None) or "",
                "source": "Exa.com",
            })

        self.last_status = "available" if articles else "empty_window"

        try:
            cache_file.write_text(
                json.dumps({"fetched_at_utc": now.isoformat(), "items": articles}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Could not cache live Exa results for %s: %s", ticker, exc)

        logger.info("Collected %d dated Exa news items for %s", len(articles), ticker)
        return articles
