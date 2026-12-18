from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from finsent.pipeline import analyze
from finsent.storage.parquet_store import ParquetStore
from finsent.storage.schemas import GRANGER_COLUMNS, LEAD_LAG_COLUMNS, RETURNS_COLUMNS


def _settings(tmp_path):
    return SimpleNamespace(
        storage=SimpleNamespace(processed_dir=tmp_path),
        analysis=SimpleNamespace(
            lags=[0, 1],
            min_observations=5,
            max_granger_lag=2,
            fdr_alpha=0.05,
        ),
    )


def _prices() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for ticker in ("NVDA", "AAPL"):
        returns = rng.normal(scale=0.01, size=30)
        prices = 100.0 * np.exp(np.cumsum(returns))
        for date, price in zip(
            pd.date_range("2024-01-02", periods=30, freq="B"), prices, strict=False
        ):
            rows.append({"ticker": ticker, "session_date": date, "adj_close": float(price)})
    return pd.DataFrame(rows)


def _sentiment() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    rows = []
    for ticker in ("NVDA", "AAPL"):
        for date, value in zip(
            pd.date_range("2024-01-02", periods=30, freq="B"),
            rng.normal(size=30),
            strict=False,
        ):
            rows.append(
                {
                    "ticker": ticker,
                    "source": "news",
                    "session_date": date,
                    "sentiment_index": float(value),
                }
            )
    return pd.DataFrame(rows)


def test_run_analysis_writes_all_tables(monkeypatch, tmp_path):
    store = ParquetStore(root=tmp_path)
    store.write("prices", _prices(), overwrite=True)
    store.write("daily_sentiment", _sentiment(), overwrite=True)

    monkeypatch.setattr(analyze, "load_settings", lambda: _settings(tmp_path))

    analyze.run_analysis()

    store = ParquetStore(root=tmp_path)
    returns = store.read("returns")
    lead_lag = store.read("lead_lag")
    granger = store.read("granger")

    assert list(returns.columns) == RETURNS_COLUMNS
    assert len(returns) == 60
    assert list(lead_lag.columns) == LEAD_LAG_COLUMNS
    assert not lead_lag.empty
    assert list(granger.columns) == GRANGER_COLUMNS
    assert not granger.empty


def test_run_analysis_lags_follow_sessions_when_a_session_has_no_news(monkeypatch, tmp_path):
    rng = np.random.default_rng(5)
    log_returns = rng.normal(scale=0.01, size=30)
    dates = pd.date_range("2024-01-02", periods=30, freq="B")
    prices = pd.DataFrame(
        {
            "ticker": "NVDA",
            "session_date": dates,
            "adj_close": 100.0 * np.exp(np.cumsum(log_returns)),
        }
    )
    # Sentiment on a session equals the next session's return, so the lag-1 correlation is 1.
    sentiment = pd.DataFrame(
        {
            "ticker": "NVDA",
            "source": "news",
            "session_date": dates[:-1],
            "sentiment_index": log_returns[1:],
        }
    )
    sentiment = sentiment[sentiment["session_date"] != dates[10]]
    store = ParquetStore(root=tmp_path)
    store.write("prices", prices, overwrite=True)
    store.write("daily_sentiment", sentiment, overwrite=True)
    monkeypatch.setattr(analyze, "load_settings", lambda: _settings(tmp_path))

    analyze.run_analysis()

    lead_lag = ParquetStore(root=tmp_path).read("lead_lag")
    lag_one = lead_lag[(lead_lag["lag"] == 1) & (lead_lag["method"] == "pearson")].iloc[0]
    assert lag_one["r"] == pytest.approx(1.0)
    assert lag_one["n_obs"] == 28


def test_run_analysis_requires_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(analyze, "load_settings", lambda: _settings(tmp_path))

    with pytest.raises(FileNotFoundError):
        analyze.run_analysis()


def _news_with_providers() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Six tickers with one scored article per session, alternating between two providers."""
    rng = np.random.default_rng(5)
    sessions = pd.date_range("2024-01-02", periods=30, freq="B")
    scored, news = [], []
    for ticker in ("A", "B", "C", "D", "E", "F"):
        for index, date in enumerate(sessions):
            article_id = f"{ticker}{index}"
            provider = "currents" if index % 2 == 0 else "finnhub"
            scored.append(
                {
                    "doc_id": article_id,
                    "ticker": ticker,
                    "session_date": date,
                    "label": rng.choice(["positive", "negative", "neutral"]),
                    "score": float(rng.normal()),
                }
            )
            news.append({"article_id": article_id, "ticker": ticker, "provider": provider})
    return pd.DataFrame(scored), pd.DataFrame(news)


def _prices_for(tickers) -> pd.DataFrame:
    rng = np.random.default_rng(6)
    rows = []
    for ticker in tickers:
        prices = 100.0 * np.exp(np.cumsum(rng.normal(scale=0.01, size=30)))
        for date, price in zip(
            pd.date_range("2024-01-02", periods=30, freq="B"), prices, strict=False
        ):
            rows.append({"ticker": ticker, "session_date": date, "adj_close": float(price)})
    return pd.DataFrame(rows)


def _store_with_providers(tmp_path, news: pd.DataFrame, scored: pd.DataFrame) -> None:
    store = ParquetStore(root=tmp_path)
    store.write("prices", _prices_for(sorted(set(scored["ticker"]))), overwrite=True)
    store.write("news_sentiment", scored, overwrite=True)
    store.write("news", news, overwrite=True)
    from finsent.nlp.aggregate import aggregate_daily

    store.write("daily_sentiment", aggregate_daily(scored), overwrite=True)


def test_run_analysis_repeats_the_joint_result_for_each_news_provider(monkeypatch, tmp_path):
    scored, news = _news_with_providers()
    _store_with_providers(tmp_path, news, scored)
    monkeypatch.setattr(analyze, "load_settings", lambda: _settings(tmp_path))

    analyze.run_analysis()

    lead_lag = ParquetStore(root=tmp_path).read("lead_lag")
    joint = lead_lag[lead_lag["ticker"] == "ALL"]
    assert set(joint["source"]) == {"news", "news:currents", "news:finnhub"}
    # The per-provider rows come from fewer articles, so the all-articles row is a different one.
    assert not lead_lag.duplicated(["ticker", "source", "method", "lag"]).any()
    assert joint[joint["source"] != "news"]["n_obs"].between(5, 30).all()


def test_run_analysis_skips_the_provider_split_with_one_provider(monkeypatch, tmp_path):
    scored, news = _news_with_providers()
    news["provider"] = None  # stored before the column existed: all Currents
    _store_with_providers(tmp_path, news, scored)
    monkeypatch.setattr(analyze, "load_settings", lambda: _settings(tmp_path))

    analyze.run_analysis()

    lead_lag = ParquetStore(root=tmp_path).read("lead_lag")
    assert set(lead_lag["source"]) == {"news"}
