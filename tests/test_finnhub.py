from __future__ import annotations

import pandas as pd
import pytest
import requests

from finsent.ingestion import news
from finsent.ingestion.providers import finnhub
from finsent.pipeline.ingest import _keep_first_provider
from finsent.storage.parquet_store import ParquetStore
from finsent.storage.schemas import NEWS_ARTICLES_COLUMNS

# 2024-01-02 15:00:00 UTC
_JAN_2_NOON_ET = 1704207600


def _article(
    headline: str = "Nvidia beats",
    url: str = "https://example.com/a",
    timestamp: int = _JAN_2_NOON_ET,
    **extra: object,
) -> dict[str, object]:
    article: dict[str, object] = {
        "category": "company",
        "datetime": timestamp,
        "headline": headline,
        "id": 1,
        "image": "",
        "related": "NVDA",
        "source": "Example News",
        "summary": "Strong demand",
        "url": url,
    }
    article.update(extra)
    return article


class FakeResponse:
    def __init__(self, status_code: int, payload: object = None, text: str = "") -> None:
        self.status_code = status_code
        self.payload = [] if payload is None else payload
        self.text = text
        self.headers: dict[str, str] = {}

    def json(self) -> object:
        return self.payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


def _install_fake_client(monkeypatch: pytest.MonkeyPatch, handler) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    class FakeFinnhubClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def company_news(self, symbol: str, day: str) -> list[dict[str, object]]:
            calls.append((symbol, day))
            return handler(symbol, day)

    monkeypatch.setattr(finnhub, "FinnhubClient", FakeFinnhubClient)
    return calls


def _client(**kwargs: object) -> finnhub.FinnhubClient:
    sleeps: list[float] = []
    client = finnhub.FinnhubClient("secret", min_interval=0, sleep=sleeps.append, **kwargs)
    client.sleeps = sleeps  # type: ignore[attr-defined]
    return client


def test_fetch_news_uses_finnhub_one_day_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    calls = _install_fake_client(monkeypatch, lambda symbol, day: [_article()])

    result = news.fetch_news(
        ["NVDA", "AAPL"],
        provider="finnhub",
        from_date="2024-01-02T00:00:00Z",
        to_date="2024-01-04T00:00:00Z",
    )

    assert calls == [
        ("NVDA", "2024-01-02"),
        ("NVDA", "2024-01-03"),
        ("AAPL", "2024-01-02"),
        ("AAPL", "2024-01-03"),
    ]
    assert list(result.columns) == NEWS_ARTICLES_COLUMNS
    assert set(result["provider"]) == {"finnhub"}
    row = result.iloc[0]
    assert row["title"] == "Nvidia beats"
    assert row["description"] == "Strong demand"
    assert row["content"] == ""
    assert row["source_name"] == "Example News"
    assert row["url"] == "https://example.com/a"
    assert row["published_utc"] == pd.Timestamp("2024-01-02T15:00:00Z")


def test_fetch_news_finnhub_keeps_only_articles_inside_the_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    _install_fake_client(
        monkeypatch,
        lambda symbol, day: [
            _article("Before", "https://example.com/before", _JAN_2_NOON_ET - 7200),
            _article("Inside", "https://example.com/inside", _JAN_2_NOON_ET),
            _article("At the end", "https://example.com/end", _JAN_2_NOON_ET + 3600),
        ],
    )

    result = news.fetch_news(
        ["NVDA"],
        provider="finnhub",
        from_date="2024-01-02T14:00:00Z",
        to_date="2024-01-02T16:00:00Z",
    )

    assert result["title"].tolist() == ["Inside"]


def test_fetch_news_finnhub_deduplicates_and_skips_unusable_articles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    _install_fake_client(
        monkeypatch,
        lambda symbol, day: [
            _article(),
            _article(),
            _article("No time", "https://example.com/x", timestamp=0),
            _article("", ""),
        ],
    )

    result = news.fetch_news(
        ["NVDA"],
        provider="finnhub",
        from_date="2024-01-02T00:00:00Z",
        to_date="2024-01-03T00:00:00Z",
    )

    assert len(result) == 1


def test_fetch_news_finnhub_article_id_matches_other_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    _install_fake_client(monkeypatch, lambda symbol, day: [_article()])

    result = news.fetch_news(
        ["NVDA"],
        provider="finnhub",
        from_date="2024-01-02T00:00:00Z",
        to_date="2024-01-03T00:00:00Z",
    )

    from finsent.ingestion.providers.base import stable_article_id

    assert result["article_id"].iloc[0] == stable_article_id("https://example.com/a", "", "")


def test_fetch_news_finnhub_without_range_fetches_the_last_two_days(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    calls = _install_fake_client(monkeypatch, lambda symbol, day: [])

    result = news.fetch_news(["NVDA"], provider="finnhub")

    assert result.empty
    assert 2 <= len(calls) <= 3


def test_fetch_news_finnhub_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)

    with pytest.raises(ValueError, match="FINNHUB_API_KEY"):
        news.fetch_news(["NVDA"], provider="finnhub")


def test_fetch_news_finnhub_rejects_half_a_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")

    with pytest.raises(ValueError, match="Both from_date and to_date"):
        news.fetch_news(["NVDA"], provider="finnhub", from_date="2024-01-02T00:00:00Z")


def test_fetch_news_finnhub_continues_after_ticker_error_unless_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")

    def handler(symbol: str, day: str) -> list[dict[str, object]]:
        if symbol == "BAD":
            raise finnhub.FinnhubAPIError("boom")
        return [_article()]

    _install_fake_client(monkeypatch, handler)
    kwargs = {
        "provider": "finnhub",
        "from_date": "2024-01-02T00:00:00Z",
        "to_date": "2024-01-03T00:00:00Z",
    }

    result = news.fetch_news(["BAD", "NVDA"], **kwargs)
    assert result["ticker"].tolist() == ["NVDA"]
    with pytest.raises(RuntimeError, match="BAD"):
        news.fetch_news(["BAD", "NVDA"], strict=True, **kwargs)


def test_fetch_news_finnhub_rate_limit_always_aborts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")

    def handler(symbol: str, day: str) -> list[dict[str, object]]:
        raise finnhub.FinnhubRateLimitError("limit")

    _install_fake_client(monkeypatch, handler)

    with pytest.raises(finnhub.FinnhubRateLimitError):
        news.fetch_news(
            ["NVDA"],
            provider="finnhub",
            from_date="2024-01-02T00:00:00Z",
            to_date="2024-01-03T00:00:00Z",
        )


def test_client_sends_the_key_in_a_header_and_not_in_the_url(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_get(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse(200, [_article()])

    monkeypatch.setattr(finnhub.requests, "get", fake_get)

    articles = _client().company_news("NVDA", "2024-01-02")

    assert len(articles) == 1
    assert captured["url"] == finnhub._FINNHUB_NEWS_URL
    assert captured["params"] == {"symbol": "NVDA", "from": "2024-01-02", "to": "2024-01-02"}
    assert captured["headers"] == {"X-Finnhub-Token": "secret"}


def test_client_waits_and_retries_when_the_rate_limit_is_hit(monkeypatch) -> None:
    responses = iter([FakeResponse(429), FakeResponse(200, [_article()])])
    monkeypatch.setattr(finnhub.requests, "get", lambda url, **kwargs: next(responses))
    client = _client()

    articles = client.company_news("NVDA", "2024-01-02")

    assert len(articles) == 1
    assert client.sleeps == [finnhub._RATE_LIMIT_WAIT]  # type: ignore[attr-defined]


def test_client_gives_up_when_the_rate_limit_persists(monkeypatch) -> None:
    monkeypatch.setattr(finnhub.requests, "get", lambda url, **kwargs: FakeResponse(429))
    client = _client()

    with pytest.raises(finnhub.FinnhubRateLimitError):
        client.company_news("NVDA", "2024-01-02")
    assert len(client.sleeps) == finnhub._MAX_RATE_LIMIT_RETRIES  # type: ignore[attr-defined]


@pytest.mark.parametrize("status", [401, 403])
def test_client_reports_a_rejected_key(monkeypatch, status: int) -> None:
    monkeypatch.setattr(finnhub.requests, "get", lambda url, **kwargs: FakeResponse(status))

    with pytest.raises(finnhub.FinnhubAPIError, match="API key"):
        _client().company_news("NVDA", "2024-01-02")


def test_client_reports_bad_request_and_error_payloads(monkeypatch) -> None:
    monkeypatch.setattr(
        finnhub.requests, "get", lambda url, **kwargs: FakeResponse(400, text="bad symbol")
    )
    with pytest.raises(finnhub.FinnhubAPIError, match="bad symbol"):
        _client().company_news("NVDA", "2024-01-02")

    monkeypatch.setattr(
        finnhub.requests, "get", lambda url, **kwargs: FakeResponse(200, {"error": "x"})
    )
    with pytest.raises(finnhub.FinnhubAPIError, match="error payload"):
        _client().company_news("NVDA", "2024-01-02")


def test_keep_first_provider_labels_stored_articles_with_their_first_provider(tmp_path) -> None:
    store = ParquetStore(root=tmp_path)
    stored = pd.DataFrame(
        {
            "article_id": ["a", "b"],
            "ticker": ["NVDA", "NVDA"],
            "provider": ["finnhub", None],
        }
    )
    store.write("news", stored, overwrite=True)
    incoming = pd.DataFrame(
        {
            "article_id": ["a", "b", "c"],
            "ticker": ["NVDA", "NVDA", "NVDA"],
            "provider": ["currents", "finnhub", "finnhub"],
        }
    )

    result = _keep_first_provider(incoming, store)

    # "b" was stored before the column existed, so it came from Currents.
    assert result["provider"].tolist() == ["finnhub", "currents", "finnhub"]


def test_keep_first_provider_leaves_news_alone_without_a_stored_table(tmp_path) -> None:
    incoming = pd.DataFrame({"article_id": ["a"], "ticker": ["NVDA"], "provider": ["finnhub"]})

    result = _keep_first_provider(incoming, ParquetStore(root=tmp_path))

    assert result["provider"].tolist() == ["finnhub"]
