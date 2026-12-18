import pandas as pd

from finsent.dashboard.data import load_dashboard_data, load_recent_headlines


def test_load_dashboard_data_reads_results_and_reports_missing(tmp_path):
    sentiment = pd.DataFrame(
        {
            "ticker": ["NVDA"],
            "session_date": ["2024-01-02"],
            "sentiment_index": [0.5],
        }
    )
    sentiment.to_parquet(tmp_path / "daily_sentiment.parquet", index=False)

    data = load_dashboard_data(tmp_path)

    assert data.daily_sentiment["sentiment_index"].tolist() == [0.5]
    assert data.returns.empty
    assert data.lead_lag.empty
    assert data.granger.empty
    assert data.missing_tables == ("returns", "lead_lag", "granger")


def test_load_dashboard_data_reports_all_missing_tables(tmp_path):
    data = load_dashboard_data(tmp_path)

    assert data.missing_tables == ("daily_sentiment", "returns", "lead_lag", "granger")
    assert data.daily_sentiment.empty


def _write_news(tmp_path) -> None:
    pd.DataFrame(
        {
            "article_id": ["a1", "a2", "a3", "a4"],
            "ticker": ["NVDA", "NVDA", "NVDA", "AAPL"],
            "source_name": ["Wire", "Wire", "Blog", "Wire"],
            "title": ["Old", "Newest", "Unscored", "Other company"],
            "url": ["https://x/1", "https://x/2", "https://x/3", "https://x/4"],
        }
    ).to_parquet(tmp_path / "news.parquet", index=False)
    pd.DataFrame(
        {
            "doc_id": ["a1", "a2", "a4"],
            "ticker": ["NVDA", "NVDA", "AAPL"],
            "published_utc": pd.to_datetime(
                ["2026-11-02T10:00:00Z", "2026-11-03T10:00:00Z", "2026-11-04T10:00:00Z"]
            ),
            "label": ["neutral", "positive", "negative"],
            "score": [0.0, 0.7, -0.5],
        }
    ).to_parquet(tmp_path / "news_sentiment.parquet", index=False)


def test_load_recent_headlines_returns_scored_articles_of_one_ticker_newest_first(tmp_path):
    _write_news(tmp_path)

    headlines = load_recent_headlines(tmp_path, "NVDA")

    assert headlines["title"].tolist() == ["Newest", "Old"]
    assert headlines["label"].tolist() == ["positive", "neutral"]
    assert headlines["url"].tolist() == ["https://x/2", "https://x/1"]


def test_load_recent_headlines_respects_the_limit(tmp_path):
    _write_news(tmp_path)

    assert load_recent_headlines(tmp_path, "NVDA", limit=1)["title"].tolist() == ["Newest"]


def test_load_recent_headlines_is_empty_when_tables_are_missing(tmp_path):
    headlines = load_recent_headlines(tmp_path, "NVDA")

    assert headlines.empty
    assert "title" in headlines.columns
