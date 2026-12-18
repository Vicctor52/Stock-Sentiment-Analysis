import numpy as np
import pandas as pd
import pytest

from finsent.analysis.lead_lag import cross_sectional_correlation, lead_lag_correlation
from finsent.storage.schemas import LEAD_LAG_COLUMNS


def _features() -> pd.DataFrame:
    sentiment = np.arange(12, dtype=float)
    returns = np.full(12, np.nan)
    returns[1:] = sentiment[:-1]
    return pd.DataFrame(
        {
            "ticker": ["NVDA"] * 12,
            "source": ["news"] * 12,
            "session_date": pd.date_range("2024-01-02", periods=12, freq="B"),
            "sentiment_index": sentiment,
            "log_return": returns,
        }
    )


def test_lead_lag_detects_one_day_lead() -> None:
    results = lead_lag_correlation(
        _features(),
        lags=(0, 1),
        methods=("pearson", "spearman"),
        min_observations=3,
    )

    assert list(results.columns) == LEAD_LAG_COLUMNS
    lag_one = results[results["lag"] == 1]
    assert len(lag_one) == 2
    assert set(lag_one["method"]) == {"pearson", "spearman"}
    assert lag_one["r"].tolist() == pytest.approx([1.0, 1.0])
    assert lag_one["n_obs"].tolist() == [11, 11]
    assert lag_one["adjusted_p"].between(0.0, 1.0).all()
    assert lag_one["ci_low"].gt(0.9).all()


def test_lead_lag_respects_min_observations() -> None:
    results = lead_lag_correlation(_features(), min_observations=20)

    assert list(results.columns) == LEAD_LAG_COLUMNS
    assert results.empty


def test_lead_lag_empty_input() -> None:
    results = lead_lag_correlation(pd.DataFrame())

    assert list(results.columns) == LEAD_LAG_COLUMNS
    assert results.empty


def test_lead_lag_rejects_unknown_method() -> None:
    with pytest.raises(ValueError):
        lead_lag_correlation(_features(), methods=("kendall",))


def _cross_section(later_return_from_sentiment: bool, tickers: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    sessions = 30
    sentiment = rng.normal(size=(sessions, tickers))
    market = rng.normal(scale=0.5, size=(sessions, 1))
    noise = rng.normal(scale=0.1, size=(sessions, tickers))
    returns = np.full((sessions, tickers), np.nan)
    if later_return_from_sentiment:
        returns[1:] = sentiment[:-1] + noise[1:] + market[1:]
    else:
        returns[1:] = rng.normal(size=(sessions - 1, tickers)) + market[1:]
    dates = pd.date_range("2024-01-02", periods=sessions, freq="B")
    return pd.DataFrame(
        {
            "ticker": np.tile([f"T{i}" for i in range(tickers)], sessions),
            "source": "news",
            "session_date": np.repeat(dates, tickers),
            "sentiment_index": sentiment.ravel(),
            "log_return": returns.ravel(),
        }
    )


def test_cross_sectional_correlation_finds_a_one_day_lead() -> None:
    results = cross_sectional_correlation(_cross_section(True), lags=(0, 1))

    assert list(results.columns) == LEAD_LAG_COLUMNS
    assert results["ticker"].unique().tolist() == ["ALL"]
    lag_one = results[results["lag"] == 1].iloc[0]
    assert lag_one["r"] > 0.9
    assert lag_one["p_value"] < 0.001
    assert lag_one["n_obs"] == 29
    assert lag_one["ci_low"] < lag_one["r"] < lag_one["ci_high"]
    assert abs(results[results["lag"] == 0].iloc[0]["r"]) < 0.3


def test_cross_sectional_correlation_ignores_moves_shared_by_all_tickers() -> None:
    # Every ticker moves with a large common shock each day, but sentiment is unrelated.
    results = cross_sectional_correlation(_cross_section(False), lags=(1,))

    assert results.iloc[0]["p_value"] > 0.05
    assert abs(results.iloc[0]["r"]) < 0.3


def test_cross_sectional_correlation_needs_enough_tickers_and_sessions() -> None:
    assert cross_sectional_correlation(_cross_section(True, tickers=4)).empty
    assert cross_sectional_correlation(_cross_section(True), min_sessions=40).empty
    assert cross_sectional_correlation(pd.DataFrame()).empty
