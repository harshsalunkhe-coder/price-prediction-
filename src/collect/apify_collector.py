"""Collect and normalize social records from Apify and Naver's public feed."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import hashlib
import json
import logging
import os
import re
from urllib.parse import parse_qs, urljoin, urlparse
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class ApifySocialCollector:
    """Runs configured Apify Actors and the bounded public Naver feed."""

    def __init__(self, api_token: Optional[str] = None, cache_dir: str = "data/raw"):
        self.api_token = api_token or os.getenv("APIFY_API_TOKEN")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = None
        self.last_source_statuses: List[Dict[str, Any]] = []
        if self.api_token and not self.api_token.startswith("your_"):
            try:
                from apify_client import ApifyClient

                self.client = ApifyClient(self.api_token)
            except Exception as exc:
                logger.warning("Apify client could not be initialized: %s", exc)

    def fetch_social_posts(
        self,
        ticker: str,
        asset_name: str,
        exchange: str,
        keywords: List[str],
        telegram_tags: Optional[List[str]] = None,
        lookback_days: int = 10,
        max_posts: int = 50,
        force_refresh: bool = False,
        social_sources: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Collect posts from the source definitions in ``config/tickers.yaml``.

        Old ``social_*.json`` files are deliberately ignored: the previous
        pipeline generated synthetic posts under those names. Fresh live results
        use a versioned cache name so those records cannot be mistaken for data.
        """
        self.last_source_statuses = []
        if not social_sources:
            logger.warning("No social sources are configured for %s; collection skipped", ticker)
            return []

        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=lookback_days)
        all_posts: List[Dict[str, Any]] = []

        for source in social_sources:
            source_name = str(source.get("name", source.get("type", "unknown")))
            actor_id = source.get("actor_id")
            source_type = source.get("type")
            source_status: Dict[str, Any] = {
                "source": source_name,
                "actor_id": actor_id,
                "status": "pending",
                "dataset_items": 0,
                "items": 0,
            }
            self.last_source_statuses.append(source_status)

            # Naver's legacy board URL now redirects to its public Npay
            # Securities discussion feed. Fetch only its read-only public
            # endpoint; generic Apify browser actors currently request broad
            # account permissions. The collector does not send account data,
            # cookies, or user identifiers to Naver.
            if source_type == "naver_forum":
                try:
                    raw_items = self._fetch_naver_items(source, ticker, max_posts)
                    source_status["dataset_items"] = len(raw_items)
                    for item in raw_items:
                        mapped = self._map_naver_item(item, ticker)
                        post = self._normalize_item(mapped, ticker, exchange, source_name, source_type)
                        if post is None:
                            continue
                        post_time = datetime.fromisoformat(post["timestamp_utc"].replace("Z", "+00:00"))
                        if cutoff <= post_time <= now:
                            all_posts.append(post)
                            source_status["items"] += 1
                    source_status["status"] = "available" if source_status["items"] else "empty_window"
                except requests.HTTPError as exc:
                    code = exc.response.status_code if exc.response is not None else "unknown"
                    source_status["status"] = f"failed_http_{code}"
                    logger.warning("Naver public feed returned HTTP %s for %s", code, ticker)
                except (requests.RequestException, ValueError, TypeError) as exc:
                    source_status["status"] = "failed"
                    source_status["error"] = type(exc).__name__
                    logger.warning("Naver public feed failed for %s (%s)", ticker, type(exc).__name__)
                continue

            if source_type in {"aastocks_commentary", "etnet_commentary"}:
                try:
                    if source_type == "aastocks_commentary":
                        raw_items = self._fetch_aastocks_items(
                            source, ticker, asset_name, keywords, max_posts
                        )
                    else:
                        raw_items = self._fetch_etnet_items(
                            source, ticker, asset_name, keywords, lookback_days, max_posts
                        )
                    source_status["dataset_items"] = len(raw_items)
                    for item in raw_items:
                        post = self._normalize_item(item, ticker, exchange, source_name, source_type)
                        if post is None:
                            continue
                        post_time = datetime.fromisoformat(post["timestamp_utc"].replace("Z", "+00:00"))
                        if cutoff <= post_time <= now:
                            all_posts.append(post)
                            source_status["items"] += 1
                    source_status["status"] = "available" if source_status["items"] else "empty_window"
                except requests.HTTPError as exc:
                    code = exc.response.status_code if exc.response is not None else "unknown"
                    source_status["status"] = f"failed_http_{code}"
                    logger.warning("%s returned HTTP %s for %s", source_name, code, ticker)
                except (requests.RequestException, ValueError, TypeError) as exc:
                    source_status["status"] = "failed"
                    source_status["error"] = type(exc).__name__
                    logger.warning("%s failed for %s (%s)", source_name, ticker, type(exc).__name__)
                continue

            if self.client is None:
                source_status["status"] = "missing_credentials"
                logger.warning("APIFY_API_TOKEN is missing; %s source skipped for %s", source_name, ticker)
                continue
            if not actor_id:
                logger.warning("No Apify Actor ID configured for %s source %s", ticker, source_name)
                source_status["status"] = "missing_actor_id"
                continue

            try:
                run_input = self._build_actor_input(
                    source=source,
                    ticker=ticker,
                    asset_name=asset_name,
                    keywords=keywords,
                    telegram_tags=telegram_tags or [],
                    lookback_days=lookback_days,
                    max_posts=max_posts,
                )
                logger.info("Running Apify source %s for %s", source_name, ticker)
                run = self.client.actor(actor_id).call(
                    run_input=run_input,
                    max_items=max_posts,
                    wait_duration=timedelta(seconds=180),
                    logger=None,
                )
                dataset_id = self._run_field(run, "defaultDatasetId", "default_dataset_id")
                if not run or not dataset_id:
                    logger.warning("Apify source %s returned no dataset for %s", source_name, ticker)
                    source_status["status"] = "failed_no_dataset"
                    continue
                run_status = self._run_field(run, "status", "status")
                run_status = getattr(run_status, "value", run_status)
                if str(run_status).upper() != "SUCCEEDED":
                    logger.warning(
                        "Apify source %s finished with status %s for %s",
                        source_name,
                        run_status,
                        ticker,
                    )
                    source_status["status"] = "failed_run"
                    source_status["run_status"] = str(run_status)
                    continue

                dataset = self.client.dataset(dataset_id)
                for item in dataset.iterate_items():
                    source_status["dataset_items"] += 1
                    post = self._normalize_item(item, ticker, exchange, source_name, source_type)
                    if post is None:
                        continue
                    post_time = datetime.fromisoformat(post["timestamp_utc"].replace("Z", "+00:00"))
                    if cutoff <= post_time <= now:
                        all_posts.append(post)
                        source_status["items"] += 1
                source_status["status"] = "available" if source_status["items"] else "empty_window"
            except Exception as exc:
                error_message = str(exc)
                if self.api_token:
                    error_message = error_message.replace(self.api_token, "[redacted]")
                source_status["status"] = "failed"
                source_status["error"] = error_message[:500]
                logger.warning("Apify source %s failed for %s: %s", source_name, ticker, error_message)

        # Deduplicate copied or cross-listed records while retaining provenance.
        deduped: Dict[str, Dict[str, Any]] = {}
        for post in all_posts:
            deduped.setdefault(post["post_id"], post)
        result = sorted(deduped.values(), key=lambda item: item["timestamp_utc"])

        cache_file = self.cache_dir / f"social_live_v1_{ticker.replace('.', '_')}.json"
        cache_payload = {
            "fetched_at_utc": now.isoformat(),
            "lookback_days": lookback_days,
            "items": result,
        }
        if any(status.get("status") in {"available", "empty_window"} for status in self.last_source_statuses):
            try:
                cache_file.write_text(json.dumps(cache_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            except OSError as exc:
                logger.warning("Could not cache live social data for %s: %s", ticker, exc)

        logger.info("Collected %d live posts from %d configured sources for %s", len(result), len(social_sources), ticker)
        return result

    @staticmethod
    def _build_actor_input(
        source: Dict[str, Any],
        ticker: str,
        asset_name: str,
        keywords: List[str],
        telegram_tags: List[str],
        lookback_days: int,
        max_posts: int,
    ) -> Dict[str, Any]:
        """Build known input schemas for the selected Actors."""
        source_type = source.get("type")
        if source_type == "lihkg":
            search_terms = list(dict.fromkeys([ticker.split(".")[0], asset_name, *keywords]))
            return {
                "mode": "search",
                "keywords": search_terms[:8],
                "order": "desc_reply_time",
                "dateFrom": f"{lookback_days}d",
                "maxItems": max(1, max_posts // len(search_terms)),
                "aiLabels": False,
            }
        if source_type == "telegram":
            channels = source.get("channels", [])
            if not channels:
                raise ValueError(f"Telegram source {source.get('name', '')!r} has no public channels configured")
            search_terms = list(dict.fromkeys([ticker.split(".")[0], asset_name, *keywords, *telegram_tags]))
            return {
                "channels": channels,
                "maxMessagesPerChannel": max(1, max_posts // max(1, len(channels))),
                "newerThan": f"{lookback_days} days",
                "keywords": search_terms[:10],
                "includeChannelInfo": True,
            }
        configured = source.get("input")
        if isinstance(configured, dict):
            # Explicit custom Actor inputs may use these simple string tokens.
            replacements = {
                "{ticker}": ticker,
                "{symbol}": ticker.split(".")[0],
                "{asset_name}": asset_name,
                "{lookback_days}": str(lookback_days),
            }

            def replace(value: Any) -> Any:
                if isinstance(value, str):
                    for token, replacement in replacements.items():
                        value = value.replace(token, replacement)
                    return value
                if isinstance(value, list):
                    return [replace(part) for part in value]
                if isinstance(value, dict):
                    return {key: replace(part) for key, part in value.items()}
                return value

            return replace(configured)
        raise ValueError(f"Unsupported Apify source type: {source_type!r}")

    @staticmethod
    def _fetch_naver_items(source: Dict[str, Any], ticker: str, max_posts: int) -> List[Dict[str, Any]]:
        """Read a small page from Naver's public, unauthenticated discussion feed."""
        item_code = ticker.split(".")[0].zfill(6)
        api_url = str(source.get("api_url") or "https://stock.naver.com/api/community/discussion/posts/by-item")
        response = requests.get(
            api_url,
            params={
                "itemCode": item_code,
                "discussionType": "domesticStock",
                "pageSize": min(max(1, int(max_posts)), 50),
                "isHolderOnly": "false",
                "excludesItemNews": "true",
                "isItemNewsOnly": "false",
            },
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; SentimentResearch/1.0)",
                "Referer": f"https://stock.naver.com/domestic/stock/{item_code}/discussion",
            },
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        posts = payload.get("posts") if isinstance(payload, dict) else None
        if not isinstance(posts, list):
            raise ValueError("Naver feed response did not contain a posts list")
        return [post for post in posts if isinstance(post, dict)]

    @staticmethod
    def _map_naver_item(item: Dict[str, Any], ticker: str) -> Dict[str, Any]:
        """Map only public post text, time, and aggregate engagement fields."""
        title = str(item.get("title") or "").strip()
        content = str(item.get("contentSwReplaced") or item.get("contentSwReplacedButImg") or "").strip()
        content = BeautifulSoup(content, "html.parser").get_text(" ", strip=True)
        text = "\n".join(part for part in (title, content) if part)
        code = ticker.split(".")[0].zfill(6)
        post_id = str(item.get("id") or "")
        return {
            "id": post_id or f"{code}:{item.get('writtenAt', '')}:{title}",
            "date": item.get("writtenAt"),
            "text": text,
            "title": title,
            "url": f"https://stock.naver.com/domestic/stock/{code}/discussion/{post_id}" if post_id else "",
            "views": item.get("viewCount", 0),
            "likes": item.get("recommendCount", 0),
            "reposts": 0,
            "author_followers": 0,
            "author": "",
        }

    @staticmethod
    def _mentions_asset(text: str, ticker: str, asset_name: str, keywords: List[str]) -> bool:
        """Require an explicit ticker or configured asset alias in public commentary."""
        text_folded = str(text or "").casefold()
        code = ticker.split(".")[0]
        code_candidates = {code, code.zfill(5)}
        for candidate in code_candidates:
            if candidate and re.search(rf"(?<!\d){re.escape(candidate)}(?!\d)", text_folded):
                return True
        aliases = [asset_name, *keywords]
        return any(
            alias.strip().casefold() in text_folded
            for alias in aliases
            if len(alias.strip()) >= 2 and not alias.strip().isdigit()
        )

    @classmethod
    def _fetch_aastocks_items(
        cls,
        source: Dict[str, Any],
        ticker: str,
        asset_name: str,
        keywords: List[str],
        max_posts: int,
    ) -> List[Dict[str, Any]]:
        """Read ticker-specific AASTOCKS news cards and their publication times.

        Reader reaction totals are intentionally excluded from model inputs: the
        site does not expose when each vote was cast, so current totals cannot be
        safely replayed as historical engagement.
        """
        code = ticker.split(".")[0].zfill(4)
        template = str(source.get("url_template") or "https://www.aastocks.com/tc/stocks/analysis/stock-aafn/{code}/0/all/1")
        url = template.format(code=code, ticker=ticker)
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; SentimentResearch/1.0)"},
            timeout=25,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        output: List[Dict[str, Any]] = []
        for card in soup.select("[ref]"):
            if not card.select_one(".div_VoteTotal"):
                continue
            title_node = card.select_one(".newshead4 a")
            body_node = card.select_one(".newscontent4")
            if title_node is None:
                continue
            title = title_node.get_text(" ", strip=True)
            body = body_node.get_text(" ", strip=True) if body_node else ""
            text = "\n".join(part for part in (title, body) if part)
            if not cls._mentions_asset(text, ticker, asset_name, keywords):
                continue
            timestamp_match = re.search(r"dt\s*:\s*['\"]([^'\"]+)", str(card))
            if not timestamp_match:
                continue
            reference = str(card.get("ref") or "").strip()
            url_path = title_node.get("href") or ""
            output.append({
                "id": reference or f"{ticker}:{timestamp_match.group(1)}:{title}",
                "date": timestamp_match.group(1),
                "title": title,
                "text": text,
                "url": urljoin(url, url_path),
                "views": 0,
                "likes": 0,
                "reposts": 0,
                "author_followers": 0,
                "author": "",
            })
            if len(output) >= max(1, max_posts):
                break
        return output

    @classmethod
    def _fetch_etnet_items(
        cls,
        source: Dict[str, Any],
        ticker: str,
        asset_name: str,
        keywords: List[str],
        lookback_days: int,
        max_posts: int,
    ) -> List[Dict[str, Any]]:
        """Read public ETNet ticker commentaries, keeping only dated, relevant text."""
        code = str(int(ticker.split(".")[0]))
        template = str(source.get("url_template") or "https://www.etnet.com.hk/www/tc/stocks/realtime/quote_commentary.php?code={code}")
        url = template.format(code=code, ticker=ticker)
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; SentimentResearch/1.0)"},
            timeout=25,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        output: List[Dict[str, Any]] = []
        rows = soup.select("div.DivArticleList")
        for row in rows:
            link = row.select_one('a[href*="quote_commentary_detail.php"]')
            if link is None:
                continue
            date_match = re.search(r"(\d{2}/\d{2}/\d{4})(?:\s+(\d{2}:\d{2}))?", row.get_text(" ", strip=True))
            if date_match is None:
                continue
            local_text = date_match.group(1) + (f" {date_match.group(2)}" if date_match.group(2) else " 00:00")
            local_time = datetime.strptime(local_text, "%d/%m/%Y %H:%M").replace(tzinfo=ZoneInfo("Asia/Hong_Kong"))
            published_utc = local_time.astimezone(timezone.utc)
            if not cutoff <= published_utc <= datetime.now(timezone.utc):
                continue

            title = link.get_text(" ", strip=True)
            article_url = urljoin(url, link.get("href", ""))
            article_response = requests.get(
                article_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; SentimentResearch/1.0)"},
                timeout=25,
            )
            article_response.raise_for_status()
            article_soup = BeautifulSoup(article_response.text, "html.parser")
            body_node = article_soup.select_one(".news-detail.DivArticleContent") or article_soup.select_one(".DivArticleContent")
            body = body_node.get_text(" ", strip=True) if body_node else ""
            text = "\n".join(part for part in (title, body) if part)
            if not cls._mentions_asset(text, ticker, asset_name, keywords):
                continue
            query = parse_qs(urlparse(article_url).query)
            article_id = (query.get("newsid") or [article_url])[0]
            output.append({
                "id": article_id,
                "date": local_text,
                "title": title,
                "text": text,
                "url": article_url,
                "views": 0,
                "likes": 0,
                "reposts": 0,
                "author_followers": 0,
                "author": "",
            })
            if len(output) >= max(1, max_posts):
                break
        return output

    @classmethod
    def _normalize_item(
        cls,
        item: Dict[str, Any],
        ticker: str,
        exchange: str,
        source_name: str,
        source_type: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        raw_date = (
            item.get("timestamp_utc") or item.get("created_at") or item.get("date")
            or item.get("datetime") or item.get("createdAt")
        )
        if not raw_date:
            return None
        try:
            raw_date_text = str(raw_date).strip()
            try:
                timestamp = datetime.fromisoformat(raw_date_text.replace("Z", "+00:00"))
            except ValueError:
                # Naver rows may omit the year; the commentary sites use their
                # local slash-separated date formats. Convert all to UTC below.
                date_formats = [
                    "%Y.%m.%d %H:%M", "%Y.%m.%d", "%m.%d %H:%M", "%m.%d",
                    "%Y/%m/%d %H:%M", "%Y/%m/%d", "%d/%m/%Y %H:%M", "%d/%m/%Y",
                ]
                timestamp = None
                for date_format in date_formats:
                    try:
                        timestamp = datetime.strptime(raw_date_text, date_format)
                        if "%Y" not in date_format:
                            local_zone = ZoneInfo("Asia/Seoul" if source_type == "naver_forum" else "Asia/Hong_Kong")
                            timestamp = timestamp.replace(year=datetime.now(local_zone).year)
                        break
                    except ValueError:
                        continue
                if timestamp is None:
                    return None
            if timestamp.tzinfo is None:
                if source_type == "naver_forum":
                    timestamp = timestamp.replace(tzinfo=ZoneInfo("Asia/Seoul"))
                elif source_type in {"aastocks_commentary", "etnet_commentary"}:
                    timestamp = timestamp.replace(tzinfo=ZoneInfo("Asia/Hong_Kong"))
                else:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
            timestamp = timestamp.astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            return None

        text = item.get("own_text") or item.get("text") or item.get("content") or item.get("message") or item.get("title") or ""
        text = str(text).strip()
        if not text:
            return None

        reactions = item.get("reactions", 0)
        if isinstance(reactions, dict):
            reactions = sum(int(v or 0) for v in reactions.values() if isinstance(v, (int, float, str)) and str(v).isdigit())
        elif isinstance(reactions, list):
            reactions = sum(int(r.get("count", 0) or 0) for r in reactions if isinstance(r, dict))
        likes = item.get("likes", item.get("like_count", item.get("upvotes", reactions or 0)))
        post_id = item.get("post_id") or item.get("id") or item.get("thread_id") or item.get("messageId")
        if not post_id:
            digest = hashlib.sha256(f"{source_name}|{timestamp.isoformat()}|{text}".encode("utf-8")).hexdigest()[:20]
            post_id = digest

        return {
            "post_id": f"{source_type or source_name}:{post_id}",
            "ticker": ticker,
            "exchange": exchange,
            "source": source_name,
            "sentiment_kind": {
                "aastocks_commentary": "public news",
                "etnet_commentary": "analyst commentary",
            }.get(source_type, "social post"),
            "timestamp_utc": timestamp.isoformat(),
            "text": text,
            "url": item.get("thread_url") or item.get("url"),
            "likes": cls._to_int(likes),
            "reposts": cls._to_int(item.get("reposts", item.get("forwards", 0))),
            "views": cls._to_int(item.get("views", item.get("view_count", 0))),
            "author_followers": cls._to_int(item.get("author_followers", item.get("userFollowers", 0))),
            "author_name": str(item.get("author") or item.get("sender") or ""),
        }

    @staticmethod
    def _to_int(value: Any) -> int:
        if isinstance(value, (int, float)):
            return max(0, int(value))
        try:
            digits = "".join(ch for ch in str(value) if ch.isdigit())
            return max(0, int(digits)) if digits else 0
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _run_field(run: Any, camel_name: str, snake_name: str) -> Any:
        """Support mapping-based and current typed-model Apify client responses."""
        if isinstance(run, dict):
            return run.get(camel_name, run.get(snake_name))
        return getattr(run, snake_name, getattr(run, camel_name, None))
