from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from finsent.dashboard import app
from finsent.storage.schemas import GRANGER_COLUMNS, LEAD_LAG_COLUMNS

_APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def _write_tables(directory, by_provider: bool = False) -> None:
    sessions = pd.bdate_range("2026-11-02", periods=12)
    tickers = ["AAPL", "NVDA"]
    rng = np.random.default_rng(1)
    sentiment = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "session_date": session,
                "source": "news",
                "n_pos": 2,
                "n_neg": 1,
                "n_neu": 1,
                "n_docs": 4,
                "sentiment_index": float(rng.uniform(-1, 1)),
                "sentiment_expected": 0.1,
            }
            for ticker in tickers
            for session in sessions
        ]
    )
    returns = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "session_date": session,
                "log_return": float(rng.normal(scale=0.01)),
                "fwd_return_1": 0.0,
                "fwd_return_2": 0.0,
            }
            for ticker in tickers
            for session in sessions
        ]
    )
    lead_lag = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "source": "news",
                "method": "spearman",
                "lag": lag,
                "r": 0.1,
                "p_value": 0.3,
                "adjusted_p": 0.4,
                "n_obs": 11,
                "ci_low": -0.2,
                "ci_high": 0.4,
            }
            for ticker in [*tickers, "ALL"]
            for lag in (0, 1)
        ],
        columns=LEAD_LAG_COLUMNS,
    )
    if by_provider:
        split = lead_lag[lead_lag["ticker"] == "ALL"].copy()
        lead_lag = pd.concat(
            [
                lead_lag,
                split.assign(source="news:finnhub"),
                split.assign(source="news:currents"),
            ],
            ignore_index=True,
        )
    granger = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "source": "news",
                "maxlag": 2,
                "lag": 1,
                "test": "ssr_ftest",
                "statistic": 1.0,
                "p_value": 0.3,
                "adjusted_p": 0.4,
                "n_obs": 10,
            }
        ],
        columns=GRANGER_COLUMNS,
    )
    news = pd.DataFrame(
        {
            "article_id": ["a1"],
            "ticker": ["AAPL"],
            "source_name": ["Wire"],
            "title": ["Apple headline"],
            "url": ["https://example.com/a1"],
        }
    )
    scored = pd.DataFrame(
        {
            "doc_id": ["a1"],
            "ticker": ["AAPL"],
            "published_utc": pd.to_datetime(["2026-11-03T15:00:00Z"]),
            "label": ["positive"],
            "score": [0.6],
        }
    )
    for name, frame in {
        "daily_sentiment": sentiment,
        "returns": returns,
        "lead_lag": lead_lag,
        "granger": granger,
        "news": news,
        "news_sentiment": scored,
    }.items():
        frame.to_parquet(directory / f"{name}.parquet", index=False)


def _run(tmp_path, monkeypatch) -> AppTest:
    settings = SimpleNamespace(
        storage=SimpleNamespace(processed_dir=tmp_path),
        analysis=SimpleNamespace(fdr_alpha=0.05),
    )
    monkeypatch.setattr(app, "load_settings", lambda: settings)
    return AppTest.from_file(str(_APP), default_timeout=30).run()


def test_dashboard_renders_every_tab_with_data(monkeypatch, tmp_path) -> None:
    _write_tables(tmp_path)

    at = _run(tmp_path, monkeypatch)

    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["Overview", "Company", "Lead-lag", "Granger"]
    assert [metric.label for metric in at.metric][:4] == [
        "Articles analyzed",
        "Tickers",
        "Sessions with news",
        "Latest session",
    ]


def test_dashboard_shows_the_result_by_news_source_only_when_there_is_one(
    monkeypatch, tmp_path
) -> None:
    _write_tables(tmp_path, by_provider=True)
    with_split = _run(tmp_path, monkeypatch)

    other = tmp_path / "without"
    other.mkdir()
    _write_tables(other)
    without_split = _run(other, monkeypatch)

    assert not with_split.exception and not without_split.exception
    assert "Same result by news source" in [header.value for header in with_split.subheader]
    assert "Same result by news source" not in [header.value for header in without_split.subheader]


def test_dashboard_runs_without_any_table(monkeypatch, tmp_path) -> None:
    at = _run(tmp_path, monkeypatch)

    assert not at.exception
    assert len(at.warning) == 1
