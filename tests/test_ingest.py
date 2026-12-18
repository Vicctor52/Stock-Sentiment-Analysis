from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from finsent.pipeline import ingest
from finsent.storage.schemas import NEWS_ARTICLES_COLUMNS


class FakeStore:
    """Capture writes instead of touching Parquet files."""

    instances: list[FakeStore] = []

    def __init__(self, root) -> None:
        self.root = root
        self.writes: dict[str, pd.DataFrame] = {}
        FakeStore.instances.append(self)

    def write(self, table: str, frame: pd.DataFrame) -> None:
        self.writes[table] = frame

    def read(self, table: str) -> pd.DataFrame:
        raise FileNotFoundError(table)


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        storage=SimpleNamespace(processed_dir="data/processed"),
        ingestion=SimpleNamespace(
            price_period="12mo",
            price_interval="1d",
            news_provider="currents",
            news_providers=[],
            news_page_size=50,
            news_chunk_days=7,
            news_max_pages=3,
            gnews_max_articles=10,
            gnews_chunk_days=7,
            gnews_max_pages=1,
            gnews_language="en",
            gnews_country=None,
            news_keyword_whitelist={},
            news_keyword_exclude={},
        ),
    )


def _prices() -> pd.DataFrame:
    return pd.DataFrame({"ticker": ["NVDA"], "session_date": ["2024-01-02"]})


def _news() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "article_id": ["a1"],
            "ticker": ["NVDA"],
            "provider": ["currents"],
        }
    )


def test_run_ingestion_writes_prices_and_news(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeStore.instances.clear()
    price_calls = []
    news_calls = []

    def fake_prices(tickers, period, interval):
        price_calls.append((tickers, period, interval))
        return _prices()

    def fake_news(tickers, **kwargs):
        news_calls.append((tickers, kwargs))
        return _news()

    monkeypatch.setattr(ingest, "load_settings", _settings)
    monkeypatch.setattr(ingest, "load_tickers", lambda: {"tickers": ["NVDA", "AAPL"]})
    monkeypatch.setattr(ingest, "ParquetStore", FakeStore)
    monkeypatch.setattr(ingest, "fetch_prices", fake_prices)
    monkeypatch.setattr(ingest, "fetch_news", fake_news)

    ingest.run_ingestion()

    assert price_calls == [(["NVDA", "AAPL"], "12mo", "1d")]
    assert news_calls[0][0] == ["NVDA", "AAPL"]
    assert news_calls[0][1]["provider"] == "currents"
    assert news_calls[0][1]["page_size"] == 50
    assert news_calls[0][1]["chunk_days"] == 7
    assert news_calls[0][1]["max_pages"] == 3
    store = FakeStore.instances[0]
    assert set(store.writes) == {"prices", "news"}


def test_run_ingestion_passes_gnews_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeStore.instances.clear()
    news_calls = []
    settings = _settings()
    settings.ingestion.news_provider = "gnews"
    settings.ingestion.gnews_max_articles = 10
    settings.ingestion.gnews_chunk_days = 7
    settings.ingestion.gnews_max_pages = 2
    settings.ingestion.gnews_language = "en"
    settings.ingestion.gnews_country = "us"

    def fake_news(tickers, **kwargs):
        news_calls.append((tickers, kwargs))
        return _news()

    monkeypatch.setattr(ingest, "load_settings", lambda: settings)
    monkeypatch.setattr(ingest, "load_tickers", lambda: {"tickers": ["NVDA"]})
    monkeypatch.setattr(ingest, "ParquetStore", FakeStore)
    monkeypatch.setattr(ingest, "fetch_prices", lambda *args, **kwargs: _prices())
    monkeypatch.setattr(ingest, "fetch_news", fake_news)

    ingest.run_ingestion()

    assert news_calls[0][1] == {
        "provider": "gnews",
        "gnews_max_articles": 10,
        "gnews_chunk_days": 7,
        "gnews_max_pages": 2,
        "gnews_language": "en",
        "gnews_country": "us",
        "keywords": {"NVDA": "NVDA"},
    }


def test_run_ingestion_builds_whitelist_and_exclude_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeStore.instances.clear()
    news_calls = []
    settings = _settings()
    settings.ingestion.news_keyword_whitelist = {
        "META": ["Meta Platforms", "Meta stock", "Meta earnings", "Facebook", "FACEBOOK"],
    }
    settings.ingestion.news_keyword_exclude = {
        "META": ["metadata"],
    }

    def fake_news(tickers, **kwargs):
        news_calls.append((tickers, kwargs))
        return _news()

    monkeypatch.setattr(ingest, "load_settings", lambda: settings)
    monkeypatch.setattr(ingest, "load_tickers", lambda: {"tickers": ["META", "AAPL"]})
    monkeypatch.setattr(ingest, "ParquetStore", FakeStore)
    monkeypatch.setattr(ingest, "fetch_prices", lambda *args, **kwargs: _prices())
    monkeypatch.setattr(ingest, "fetch_news", fake_news)

    ingest.run_ingestion()

    expected_meta = '"Meta Platforms" OR "Meta stock" OR "Meta earnings" OR "Facebook" -metadata'
    assert news_calls[0][1]["keywords"] == {
        "META": expected_meta,
        "AAPL": "AAPL",
    }


def test_run_ingestion_skips_news_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeStore.instances.clear()

    def fake_news(tickers, **kwargs):
        raise ValueError("CURRENTS_API_KEY environment variable not set")

    monkeypatch.setattr(ingest, "load_settings", _settings)
    monkeypatch.setattr(ingest, "load_tickers", lambda: {"tickers": ["NVDA"]})
    monkeypatch.setattr(ingest, "ParquetStore", FakeStore)
    monkeypatch.setattr(ingest, "fetch_prices", lambda *args, **kwargs: _prices())
    monkeypatch.setattr(ingest, "fetch_news", fake_news)

    ingest.run_ingestion()

    store = FakeStore.instances[0]
    assert set(store.writes) == {"prices"}


def test_run_ingestion_skips_empty_news(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeStore.instances.clear()

    monkeypatch.setattr(ingest, "load_settings", _settings)
    monkeypatch.setattr(ingest, "load_tickers", lambda: {"tickers": ["NVDA"]})
    monkeypatch.setattr(ingest, "ParquetStore", FakeStore)
    monkeypatch.setattr(ingest, "fetch_prices", lambda *args, **kwargs: _prices())
    monkeypatch.setattr(
        ingest,
        "fetch_news",
        lambda *args, **kwargs: pd.DataFrame(columns=NEWS_ARTICLES_COLUMNS),
    )
    ingest.run_ingestion()

    store = FakeStore.instances[0]
    assert set(store.writes) == {"prices"}


def _provider_news(provider: str, ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"article_id": ids, "ticker": ["NVDA"] * len(ids), "provider": [provider] * len(ids)}
    )


def _run_with_providers(monkeypatch: pytest.MonkeyPatch, settings, fake_news, **kwargs) -> None:
    FakeStore.instances.clear()
    monkeypatch.setattr(ingest, "load_settings", lambda: settings)
    monkeypatch.setattr(ingest, "load_tickers", lambda: {"tickers": ["NVDA"]})
    monkeypatch.setattr(ingest, "ParquetStore", FakeStore)
    monkeypatch.setattr(ingest, "fetch_prices", lambda *args, **kwargs: _prices())
    monkeypatch.setattr(ingest, "fetch_news", fake_news)
    ingest.run_ingestion(**kwargs)


def test_run_ingestion_queries_every_configured_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    settings.ingestion.news_providers = ["currents", "finnhub"]
    calls = []

    def fake_news(tickers, **kwargs):
        calls.append(kwargs["provider"])
        # Both providers return article "a2"; the one listed first keeps it.
        return _provider_news(
            kwargs["provider"], ["a1", "a2"] if calls[-1] == "currents" else ["a2", "a3"]
        )

    _run_with_providers(monkeypatch, settings, fake_news)

    assert calls == ["currents", "finnhub"]
    written = FakeStore.instances[0].writes["news"]
    assert dict(zip(written["article_id"], written["provider"], strict=True)) == {
        "a1": "currents",
        "a2": "currents",
        "a3": "finnhub",
    }


def test_run_ingestion_skips_a_provider_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    settings.ingestion.news_providers = ["currents", "finnhub"]

    def fake_news(tickers, **kwargs):
        if kwargs["provider"] == "finnhub":
            raise ValueError("FINNHUB_API_KEY environment variable not set")
        return _provider_news("currents", ["a1"])

    _run_with_providers(monkeypatch, settings, fake_news)

    assert FakeStore.instances[0].writes["news"]["article_id"].tolist() == ["a1"]


def test_run_ingestion_strict_stops_when_a_provider_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    settings.ingestion.news_providers = ["currents", "finnhub"]

    def fake_news(tickers, **kwargs):
        if kwargs["provider"] == "finnhub":
            raise ValueError("FINNHUB_API_KEY environment variable not set")
        return _provider_news("currents", ["a1"])

    with pytest.raises(ValueError, match="FINNHUB_API_KEY"):
        _run_with_providers(monkeypatch, settings, fake_news, strict=True)
