from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from finsent.storage.schemas import (
    DAILY_SENTIMENT_COLUMNS,
    GRANGER_COLUMNS,
    LEAD_LAG_COLUMNS,
    RETURNS_COLUMNS,
)


@dataclass(frozen=True)
class DashboardData:
    """Analysis tables loaded for display and the names of missing tables."""

    daily_sentiment: pd.DataFrame
    returns: pd.DataFrame
    lead_lag: pd.DataFrame
    granger: pd.DataFrame
    missing_tables: tuple[str, ...]


_TABLE_COLUMNS = {
    "daily_sentiment": DAILY_SENTIMENT_COLUMNS,
    "returns": RETURNS_COLUMNS,
    "lead_lag": LEAD_LAG_COLUMNS,
    "granger": GRANGER_COLUMNS,
}


def load_parquet(path: Path) -> pd.DataFrame:
    """Load a Parquet file into a DataFrame.

    Args:
        path: Path to the Parquet file.

    Returns:
        The loaded data. Raises ``FileNotFoundError`` when the table is absent.
    """
    return pd.read_parquet(path)


def load_dashboard_data(processed_dir: Path) -> DashboardData:
    """Load available analysis tables, retaining which results are missing."""
    tables: dict[str, pd.DataFrame] = {}
    missing_tables = []

    for table, columns in _TABLE_COLUMNS.items():
        try:
            tables[table] = load_parquet(processed_dir / f"{table}.parquet")
        except FileNotFoundError:
            tables[table] = pd.DataFrame(columns=columns)
            missing_tables.append(table)

    return DashboardData(
        daily_sentiment=tables["daily_sentiment"],
        returns=tables["returns"],
        lead_lag=tables["lead_lag"],
        granger=tables["granger"],
        missing_tables=tuple(missing_tables),
    )


_HEADLINE_COLUMNS = ["published_utc", "source_name", "title", "url", "label", "score"]


def load_recent_headlines(processed_dir: Path, ticker: str, limit: int = 10) -> pd.DataFrame:
    """Load the latest scored articles for one ticker, with title, link and sentiment.

    Only articles that were scored, meaning those that name their company, appear.

    Args:
        processed_dir: Directory holding the processed tables.
        ticker: Ticker whose articles to load.
        limit: Maximum number of articles returned.

    Returns:
        Articles from newest to oldest, or an empty frame when a table is missing.
    """
    try:
        scored = pd.read_parquet(
            processed_dir / "news_sentiment.parquet",
            columns=["doc_id", "ticker", "published_utc", "label", "score"],
            filters=[("ticker", "==", ticker)],
        )
        articles = pd.read_parquet(
            processed_dir / "news.parquet",
            columns=["article_id", "ticker", "source_name", "title", "url"],
            filters=[("ticker", "==", ticker)],
        )
    except FileNotFoundError:
        return pd.DataFrame(columns=_HEADLINE_COLUMNS)

    merged = scored.merge(
        articles,
        left_on=["doc_id", "ticker"],
        right_on=["article_id", "ticker"],
        how="inner",
    )
    merged = merged.sort_values("published_utc", ascending=False).head(limit)
    return merged.reindex(columns=_HEADLINE_COLUMNS).reset_index(drop=True)
