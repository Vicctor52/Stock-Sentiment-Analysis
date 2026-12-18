from pathlib import Path

import pandas as pd

from finsent.config import load_settings, load_tickers
from finsent.ingestion.news import fetch_news
from finsent.ingestion.prices import fetch_prices
from finsent.logging import get_logger
from finsent.storage.parquet_store import ParquetStore

logger = get_logger(__name__)


def _search_queries(tickers: list[str], settings) -> dict[str, str]:
    """Build the per-ticker search query from the alias whitelist and the exclusions."""
    whitelist = getattr(settings.ingestion, "news_keyword_whitelist", {}) or {}
    exclude = getattr(settings.ingestion, "news_keyword_exclude", {}) or {}

    keywords: dict[str, str] = {}
    for ticker in tickers:
        # The search ignores case, so aliases that differ only in case are one phrase.
        unique: dict[str, str] = {}
        for phrase in whitelist.get(ticker, []):
            unique.setdefault(phrase.casefold(), phrase)
        phrases = list(unique.values())
        if phrases:
            query = " OR ".join(f'"{p}"' for p in phrases)
        else:
            query = ticker
        exc = exclude.get(ticker, [])
        if exc:
            exc_str = " ".join(f"-{e}" for e in exc)
            query = f"{query} {exc_str}"
        keywords[ticker] = query
    return keywords


def _provider_kwargs(provider: str, settings, keywords: dict[str, str]) -> dict[str, object]:
    """Return the ``fetch_news`` arguments that configure one provider."""
    if provider == "gnews":
        return {
            "provider": "gnews",
            "gnews_max_articles": settings.ingestion.gnews_max_articles,
            "gnews_chunk_days": settings.ingestion.gnews_chunk_days,
            "gnews_max_pages": settings.ingestion.gnews_max_pages,
            "gnews_language": settings.ingestion.gnews_language,
            "gnews_country": settings.ingestion.gnews_country,
            "keywords": keywords,
        }
    if provider == "finnhub":
        return {"provider": "finnhub"}
    return {
        "provider": "currents",
        "page_size": settings.ingestion.news_page_size,
        "chunk_days": settings.ingestion.news_chunk_days,
        "max_pages": settings.ingestion.news_max_pages,
        "keywords": keywords,
    }


def _keep_first_provider(news: pd.DataFrame, store: ParquetStore) -> pd.DataFrame:
    """Label articles that are already stored with the provider that stored them first.

    The store keeps the latest copy of an article, so without this a second provider that returns
    the same article would take over its label. Rows stored before the column existed came from
    Currents.
    """
    try:
        stored = store.read("news")
    except FileNotFoundError:
        return news
    stored_provider = dict(
        zip(
            zip(stored["article_id"], stored["ticker"], strict=False),
            stored["provider"].fillna("currents"),
            strict=False,
        )
    )
    news = news.copy()
    news["provider"] = [
        stored_provider.get(key, provider)
        for key, provider in zip(
            zip(news["article_id"], news["ticker"], strict=False),
            news["provider"],
            strict=False,
        )
    ]
    return news


def run_ingestion(
    news_from: str | None = None,
    news_to: str | None = None,
    price_start: str | None = None,
    price_end: str | None = None,
    strict: bool = False,
    providers: list[str] | None = None,
    fetch_price_history: bool = True,
) -> None:
    """Run the ingestion stage for prices and news.

    1. Loads pipeline settings and the ticker list.
    2. Fetches historical prices for the configured tickers.
    3. Persists prices to ``data/processed/prices.parquet``.
    4. Fetches recent news for each ticker.
    5. Persists news to ``data/processed/news.parquet``.

    News ingestion is skipped when the API key for the configured provider is
    not available. Both tables are deduplicated by their primary keys via
    ``ParquetStore``.

    Args:
        news_from: Optional ISO timestamp lower bound for news.
        news_to: Optional exclusive ISO timestamp upper bound for news.
        price_start: Optional first date of the price download.
        price_end: Optional last date of the price download.
        strict: Raise on any failure instead of skipping what cannot be fetched.
        providers: News providers to query instead of the configured ones.
        fetch_price_history: Set to false to collect news only.
    """
    settings = load_settings()
    tickers_config = load_tickers()
    tickers = tickers_config["tickers"]

    if not tickers:
        logger.warning("No tickers configured; skipping ingestion.")
        return

    store = ParquetStore(root=Path(settings.storage.processed_dir))

    if fetch_price_history:
        period: str = settings.ingestion.price_period
        interval: str = settings.ingestion.price_interval

        logger.info(
            "Fetching prices for %d tickers (period=%s, interval=%s)",
            len(tickers),
            period,
            interval,
        )
        if price_start is None:
            if strict:
                prices = fetch_prices(tickers, period=period, interval=interval, strict=True)
            else:
                prices = fetch_prices(tickers, period=period, interval=interval)
        else:
            prices = fetch_prices(
                tickers,
                period=period,
                interval=interval,
                start=price_start,
                end=price_end,
                strict=strict,
            )
        store.write("prices", prices)
        logger.info("Price ingestion complete. %d rows saved.", len(prices))

    providers = providers or settings.ingestion.news_providers or [settings.ingestion.news_provider]
    keywords = _search_queries(tickers, settings)
    frames: list[pd.DataFrame] = []
    for provider in providers:
        news_kwargs = _provider_kwargs(provider, settings, keywords)
        try:
            if strict or news_from is not None:
                frames.append(
                    fetch_news(
                        tickers,
                        from_date=news_from,
                        to_date=news_to,
                        strict=strict,
                        **news_kwargs,
                    )
                )
            else:
                frames.append(fetch_news(tickers, **news_kwargs))
        except ValueError as exc:
            if strict:
                raise
            logger.warning("Skipping %s news ingestion: %s", provider, exc)

    if not frames:
        return

    # Providers listed first win when several return the same article.
    news = pd.concat(frames, ignore_index=True)
    news = news.drop_duplicates(subset=["article_id", "ticker"], keep="first")

    if news.empty:
        logger.warning("No news articles fetched; skipping news write.")
        if strict:
            store.write("news", news)
        return

    news = _keep_first_provider(news, store)
    store.write("news", news)
    logger.info("News ingestion complete. %d rows saved.", len(news))
