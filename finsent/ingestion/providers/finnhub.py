from __future__ import annotations

import os
import time
from collections.abc import Callable

import pandas as pd
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from finsent.ingestion.providers.base import (
    NewsAPIError,
    NewsRateLimitError,
    collect_news,
    domain_from_url,
    stable_article_id,
    utc_timestamp,
)
from finsent.logging import get_logger

logger = get_logger(__name__)

_FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"
# The free plan allows 60 calls a minute; stay a little under it.
_MIN_REQUEST_INTERVAL = 1.1
_RATE_LIMIT_WAIT = 30.0
_MAX_RATE_LIMIT_RETRIES = 3
# A day that returns this many articles for one ticker may have been cut short by the API.
_BUSY_DAY_ARTICLES = 200


class FinnhubRateLimitError(NewsRateLimitError):
    """Raised when the Finnhub rate limit is still exceeded after waiting."""


class FinnhubAPIError(NewsAPIError):
    """Raised for non-retryable Finnhub API errors."""


class FinnhubClient:
    """Minimal client for the Finnhub company news endpoint."""

    def __init__(
        self,
        api_key: str,
        timeout: float = 20.0,
        min_interval: float = _MIN_REQUEST_INTERVAL,
        rate_limit_wait: float = _RATE_LIMIT_WAIT,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key
        self.timeout = timeout
        self.min_interval = min_interval
        self.rate_limit_wait = rate_limit_wait
        self._sleep = sleep
        self._last_request_at: float | None = None

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        if self._last_request_at is not None:
            wait = self.min_interval - (now - self._last_request_at)
            if wait > 0:
                self._sleep(wait)
        self._last_request_at = time.monotonic()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(
            (requests.ConnectionError, requests.Timeout, requests.HTTPError)
        ),
        reraise=True,
    )
    def _get(self, symbol: str, day: str) -> requests.Response:
        self._throttle()
        response = requests.get(
            _FINNHUB_NEWS_URL,
            params={"symbol": symbol, "from": day, "to": day},
            # The key goes in a header so it does not end up in URLs or logs.
            headers={"X-Finnhub-Token": self.api_key},
            timeout=self.timeout,
        )
        if response.status_code >= 500:
            response.raise_for_status()
        return response

    def company_news(self, symbol: str, day: str) -> list[dict[str, object]]:
        """Return the articles Finnhub lists for ``symbol`` on one calendar day (YYYY-MM-DD)."""
        for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
            response = self._get(symbol, day)
            if response.status_code != 429:
                break
            if attempt == _MAX_RATE_LIMIT_RETRIES:
                raise FinnhubRateLimitError("Finnhub rate limit still exceeded after waiting.")
            logger.warning(
                "Finnhub rate limit reached; waiting %.0f seconds.", self.rate_limit_wait
            )
            self._sleep(self.rate_limit_wait)

        if response.status_code in (401, 403):
            raise FinnhubAPIError(f"Finnhub rejected the API key (status {response.status_code}).")
        if response.status_code >= 400:
            raise FinnhubAPIError(
                f"Finnhub request failed with status {response.status_code}: {response.text[:200]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise FinnhubAPIError("Finnhub returned invalid JSON.") from exc
        if not isinstance(payload, list):
            raise FinnhubAPIError(f"Finnhub returned an error payload: {payload}")
        return [item for item in payload if isinstance(item, dict)]


def _normalize_article(
    article: dict[str, object],
    ticker: str,
    ingested_at: pd.Timestamp,
) -> dict[str, object] | None:
    """Normalize a Finnhub article to the internal news schema."""
    url = article.get("url") or ""
    title = article.get("headline") or ""
    timestamp = article.get("datetime")
    if (not url and not title) or not isinstance(timestamp, int | float) or timestamp <= 0:
        return None

    published = pd.to_datetime(timestamp, unit="s", utc=True)
    source = article.get("source")
    return {
        "article_id": stable_article_id(url, title, published),
        "ticker": ticker,
        "source_name": source.strip()
        if isinstance(source, str) and source.strip()
        else domain_from_url(url),
        "published_utc": published,
        "title": title,
        "description": article.get("summary") or "",
        "content": "",
        "url": url,
        "ingested_at": ingested_at,
    }


def _days(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """Return every UTC calendar day touched by ``[start, end)``."""
    first = start.normalize()
    last = (end - pd.Timedelta(microseconds=1)).normalize()
    return list(pd.date_range(first, last, freq="D"))


def fetch_finnhub(
    tickers: list[str],
    from_date: str | None = None,
    to_date: str | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Fetch and normalize company news from Finnhub.

    The API takes calendar dates and returns only part of the articles when a range spans several
    days, so each ticker is requested one day at a time. Without a date range the last two days
    are fetched. Searches are by ticker symbol: Finnhub tags articles itself, so per-ticker
    keyword queries do not apply.
    """
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        raise ValueError("FINNHUB_API_KEY environment variable not set")

    if from_date is None and to_date is None:
        end = pd.Timestamp.now(tz="UTC")
        start = end - pd.Timedelta(days=2)
    elif from_date is None or to_date is None:
        raise ValueError("Both from_date and to_date are required for a date range.")
    else:
        start, end = utc_timestamp(from_date), utc_timestamp(to_date)
    if end <= start:
        raise ValueError("The news end date must be after the start date.")

    days = _days(start, end)
    client = FinnhubClient(api_key)
    ingested_at = pd.Timestamp.now(tz="UTC")

    def _ticker_fetch(ticker: str) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for day in days:
            articles = client.company_news(ticker, day.date().isoformat())
            if len(articles) >= _BUSY_DAY_ARTICLES:
                logger.warning(
                    "Finnhub returned %d articles for %s on %s; the day may be incomplete.",
                    len(articles),
                    ticker,
                    day.date(),
                )
            for article in articles:
                normalized = _normalize_article(article, ticker, ingested_at)
                if normalized is not None and normalized["published_utc"] >= start:
                    rows.append(normalized)
        return rows

    return collect_news(
        tickers,
        _ticker_fetch,
        provider_label="Finnhub API",
        strict=strict,
        to_date=to_date,
    )
