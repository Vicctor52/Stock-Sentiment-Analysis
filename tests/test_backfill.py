from types import SimpleNamespace

import pandas as pd
import pytest

from finsent.pipeline import backfill


def _patch(monkeypatch, calls: list[object]) -> None:
    monkeypatch.setattr(
        backfill,
        "load_settings",
        lambda: SimpleNamespace(market_calendar="NYSE", ingestion=SimpleNamespace()),
    )
    monkeypatch.setattr(backfill, "run_ingestion", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(backfill, "run_scoring", lambda: calls.append("score"))
    monkeypatch.setattr(backfill, "run_analysis", lambda: calls.append("analyze"))


def test_slices_are_contiguous_and_cover_the_range() -> None:
    start = pd.Timestamp("2024-01-01T21:00:00Z")
    end = pd.Timestamp("2024-03-10T21:00:00Z")

    windows = backfill._slices(start, end, 30)

    assert windows[0][0] == start.isoformat()
    assert windows[-1][1] == end.isoformat()
    assert [window[1] for window in windows[:-1]] == [window[0] for window in windows[1:]]
    assert len(windows) == 3


def test_slices_of_an_empty_range_are_empty() -> None:
    moment = pd.Timestamp("2024-01-01T21:00:00Z")

    assert backfill._slices(moment, moment, 30) == []


def test_backfill_fetches_newest_window_first_scoring_each_one(monkeypatch) -> None:
    calls: list[object] = []
    _patch(monkeypatch, calls)

    backfill.run_backfill(3, now=pd.Timestamp("2024-04-03T22:00:00Z"))

    ingests = [call for call in calls if isinstance(call, dict)]
    # About 92 days: three windows of 30 days and a short one at the oldest end.
    assert len(ingests) == 4
    # Newest first, and each window starts where the next newer one ends.
    assert [call["news_to"] for call in ingests[1:]] == [call["news_from"] for call in ingests[:-1]]
    assert ingests[0]["news_to"] == "2024-04-03T20:00:00+00:00"
    assert ingests[-1]["news_from"].startswith("2024-01-02")
    assert all(call["strict"] is True and call["providers"] == ["finnhub"] for call in ingests)
    # Prices cover the whole span once; the other windows collect news only.
    assert [call["fetch_price_history"] for call in ingests] == [True, False, False, False]
    assert {call["price_start"] for call in ingests} == {ingests[0]["price_start"]}
    # Each window is scored before the next is fetched, and the analysis comes last.
    assert [("score" if call == "score" else "ingest") for call in calls[:-1]] == [
        "ingest",
        "score",
    ] * 4
    assert calls[-1] == "analyze"


def test_backfill_uses_the_provider_it_is_given(monkeypatch) -> None:
    calls: list[object] = []
    _patch(monkeypatch, calls)

    backfill.run_backfill(1, provider="gnews", now=pd.Timestamp("2024-04-03T22:00:00Z"))

    assert all(call["providers"] == ["gnews"] for call in calls if isinstance(call, dict))


@pytest.mark.parametrize("months", [0, -1, backfill.MAX_BACKFILL_MONTHS + 1])
def test_backfill_rejects_a_range_the_provider_cannot_serve(monkeypatch, months: int) -> None:
    calls: list[object] = []
    _patch(monkeypatch, calls)

    with pytest.raises(ValueError, match="months"):
        backfill.run_backfill(months)
    assert calls == []
